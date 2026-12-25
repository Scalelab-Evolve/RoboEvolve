"""PluginManager-facing cuRobo planner adapter.

The planner service returns JSON-compatible trajectories.  This module is the
only place that turns those trajectories into an Evolve ``ActionCommand``
at its call boundary; the service never imports Isaac or core action types.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch

from roboevolve.utils.pose import Pose
from roboevolve.plugin.plugin_manager import BaseTool, ToolSpec
from plugin.common.batch import selected_env_ids
from plugin.tool.planner.common.results import BatchPlanResult, JointPlanResult, PlanningFailure
from plugin.tool.planner.common.frames import tcp2ee_matrix, tcp_to_ee
from plugin.tool.planner.curobo_planner.config import groups_from_robot
from plugin.tool.planner.curobo_planner.manager import CuroboPlannerManager
from plugin.tool.planner.curobo_planner.protocol import PlanRequest, PlanResponse, TargetFrame, Trajectory


def _robot_value(robot_cfg: Any, name: str, default: Any = None) -> Any:
    if isinstance(robot_cfg, Mapping):
        return robot_cfg.get(name, default)
    return getattr(robot_cfg, name, default)


def _as_qpos(value: Any) -> torch.Tensor:
    if (not isinstance(value, torch.Tensor) or value.ndim != 2
            or not torch.is_floating_point(value) or not torch.isfinite(value).all()):
        raise ValueError("qpos must be a finite floating batch Tensor [rows,J]")
    return value


class CuroboPlannerTool(BaseTool):
    """Plan robot-owned control groups, including joint groups with multiple tool frames."""

    manager_type = CuroboPlannerManager
    tool_name = "curobo_planner"

    def __init__(self, robot_cfg: Any, *, planner_manager: CuroboPlannerManager | None = None,
                 owns_planner_manager: bool | None = None, collision_reader=None, **manager_kwargs: Any) -> None:
        from plugin.tool.planner.common.collision import CollisionReader
        self.collision_reader = collision_reader or CollisionReader()
        self._collision_wire = {}
        self._bounded_chains = {}
        self.robot_cfg = robot_cfg
        self.groups = groups_from_robot(robot_cfg)
        self._group_by_name = {group.name: group for group in self.groups}
        self.planner_manager = planner_manager or self.manager_type(control_groups=self.groups, **manager_kwargs)
        self._owns_planner_manager = planner_manager is None if owns_planner_manager is None else bool(owns_planner_manager)
        super().__init__(ToolSpec(
            name=self.tool_name,
            description="Plan independent robot control-group trajectories to target tool frames.",
            parameters={
                "qpos": {"type": "array", "description": "Current full robot joint positions."},
                "target_frame": {"type": "object", "description": "Env-space TCP Pose or group-to-TCP-pose mapping; quaternion is xyzw."},
                "target_joints": {"description": "Joint goals [rows, group width], exclusive with target_frame."},
                "groups": {"type": "array", "items": {"type": "string"}},
                "dt": {"type": "number", "exclusiveMinimum": 0},
                "env_ids": {"description": "Selected env tuple; all inputs and results are batched."},
                "envs": {"description": "Optional candidate row addresses within env_ids; may repeat."},
            },
        ))

    @property
    def robot_name(self) -> str:
        return str(_robot_value(self.robot_cfg, "name", "robot"))

    def __call__(self, observation, args):
        from plugin.tool.planner.common.results import convert_result
        selected = selected_env_ids(args)
        args = dict(args)
        args.pop("env_ids")
        if not args.pop("batch", True):
            raise ValueError("Planner tools always require batch inputs")
        envs = args.pop("envs", selected)
        if not isinstance(envs, tuple) or not envs or any(type(env) is not int or env not in selected for env in envs):
            raise ValueError("Planner candidate envs must be a tuple within the selected batch")
        if set(envs) != set(selected):
            raise ValueError("Planner rows must cover the complete selected batch")
        qpos = args.get("qpos")
        if not isinstance(qpos, torch.Tensor) or qpos.ndim != 2 or qpos.shape[0] != len(envs):
            raise ValueError("Planner qpos requires an explicit batch Tensor [rows,joints]")
        if args.get("target_joints") is not None:
            return convert_result(self.run(observation, **args, envs=envs, batch=True))
        target = args.get("target_frame")
        if isinstance(target, Pose):
            target = target[:]
        if isinstance(target, torch.Tensor):
            if target.shape != (len(envs), 7):
                raise ValueError("Planner target_frame requires batch shape [rows,7]")
            target = tuple(Pose(row) for row in target)
        if not isinstance(target, Sequence) or len(target) != len(envs):
            raise ValueError("Planner target_frame requires one target per batch row")
        for row in target:
            values = row.values() if isinstance(row, Mapping) else (row,)
            if any(not isinstance(value, (Pose, torch.Tensor)) for value in values):
                raise TypeError("Planner batch targets must be env-space Pose or Tensor values")
        args["target_frame"] = target
        return convert_result(self.run(observation, **args, envs=envs, batch=True))

    def _targets(self, target_frame: Any, groups: tuple[str, ...], tensor) -> dict[str, Pose]:
        """Public tool inputs always describe env-space TCP poses with xyzw rotation."""
        def pose(value):
            if isinstance(value, TargetFrame):
                raise TypeError("TargetFrame is a backend wire type; tool targets use env-space Pose/xyzw")
            if isinstance(value, Mapping):
                value = (*value["position"], *value["quaternion"])
            if not isinstance(value, Pose):
                value = Pose(value if isinstance(value, torch.Tensor) else
                             torch.as_tensor(value, device=tensor.device, dtype=tensor.dtype))
            if value[:].shape != (1, 7) or not torch.isfinite(value[:]).all():
                raise ValueError("Each planner target must be one finite env-space pose")
            if value.p.device != tensor.device or value.p.dtype != tensor.dtype:
                raise ValueError("target and qpos dtype/device must match")
            return value
        if len(groups) == 1 and (len(self._group_by_name[groups[0]].tool_frames) > 1 or
                isinstance(target_frame, Mapping) and
                set(target_frame) == set(self._group_by_name[groups[0]].tool_frames)):
            frames = self._group_by_name[groups[0]].tool_frames
            if not isinstance(target_frame, Mapping) or set(target_frame) != set(frames):
                raise ValueError("joint planning requires every tool-frame target")
            return {groups[0]: {frame: pose(target_frame[frame]) for frame in frames}}
        if isinstance(target_frame, Mapping) and "position" not in target_frame:
            return {group: pose(target_frame[group]) for group in groups}
        target = pose(target_frame)
        return {group: target for group in groups}

    def _frame_calibration(self, frame):
        arms = _robot_value(self.robot_cfg, "arms")
        if arms is None:
            arms = _robot_value(self.robot_cfg, "metadata", {}).get("manipulation", {})
        calibration = _robot_value(self.robot_cfg, "tcp2ee", {})
        matches = [arm for arm in arms.values() if arm["ee_link"] == frame]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous TCP calibration for tool frame {frame!r}")
        arm = dict(matches[0]) if matches else {}
        if frame in calibration:
            arm['tcp2ee'] = calibration[frame]
        if 'tcp2ee' not in arm:
            raise ValueError(f"Tool frame {frame!r} requires explicit tcp2ee calibration")
        return arm

    def _backend_target(self, target, group, observation, env_id):
        """TCP → EE → robot base → backend quaternion convention, exactly once."""
        binding = self._group_by_name[group]

        def convert(pose, frame, base_link=None):
            arm = self._frame_calibration(frame)
            base_name = base_link or binding.base_link or arm.get('base_link')
            if not base_name:
                raise ValueError(f"Planning group {group!r} requires a base_link")
            ee = tcp_to_ee(pose, arm)
            base = Pose(observation.read(
                f"robot/{self.robot_name}/link/{base_name}/pose", env_ids=(env_id,)))
            if base.p.device != pose.p.device or base.p.dtype != pose.p.dtype:
                raise ValueError("base observation and target dtype/device must match")
            return TargetFrame.from_value(ee.rebase(to_coord=base))

        if isinstance(target, Mapping):
            if not binding.base_link:
                raise ValueError("joint control groups must declare options.base_link")
            return {frame: convert(pose, frame, binding.base_link) for frame, pose in target.items()}
        return convert(target, binding.tool_frame, binding.base_link)

    def _bounded_ik(self, group, requests, max_joint_delta, tolerance):
        import numpy as np
        from scipy.spatial.transform import Rotation

        from plugin.tool.planner.curobo_planner.backend import _load_yaml
        from plugin.tool.planner.curobo_planner.waypoint import KinematicChain

        binding = self._group_by_name[group]
        frame = binding.tool_frames[0]
        if group not in self._bounded_chains:
            arm = self._frame_calibration(frame)
            config = _load_yaml(binding.planner_config)
            kinematics = config.get("robot_cfg", config)["kinematics"]
            base_link = binding.base_link or arm['base_link']
            chain = KinematicChain.from_urdf(kinematics["urdf_path"], base_link, frame, binding.joint_names)
            reference = torch.empty(0, dtype=torch.float64, device="cpu")
            ee_to_tcp = np.linalg.inv(tcp2ee_matrix(arm, reference).numpy())
            self._bounded_chains[group] = chain, ee_to_tcp
        chain, ee_to_tcp = self._bounded_chains[group]
        responses = []
        for request in requests:
            by_name = dict(zip(request.qpos_joint_names, request.qpos))
            if not set(binding.joint_names).issubset(by_name):
                responses.append(PlanResponse(False, 'invalid_qpos', error='qpos does not cover bounded IK joints'))
                continue
            seed = tuple(by_name[name] for name in chain.joint_names)
            target = np.eye(4)
            target[:3, :3] = Rotation.from_quat(request.target_frame.quaternion, scalar_first=True).as_matrix()
            target[:3, 3] = request.target_frame.position
            try:
                goal = chain.solve_bounded(target, seed, ee_to_tcp, max_joint_delta=max_joint_delta,
                                           tolerance=tolerance)
            except ValueError as error:
                responses.append(PlanResponse(False, 'ik_failed', error=str(error)))
            else:
                trajectory = Trajectory(binding.joint_names, (seed, tuple(goal.tolist())), dt=request.dt)
                responses.append(PlanResponse(True, 'success', trajectory))
        return responses

    def _collision_worlds(self, observation, envs, group):
        if getattr(self.planner_manager, "backend_options", {}).get("options", {}).get("disable_collision_world", False):
            return (None,) * len(envs)
        from plugin.tool.planner.curobo_planner.protocol import CollisionWorld
        value = self.collision_reader.read(observation, envs)
        if value is None:
            return (None,) * len(envs)
        key, cloud = value
        if key not in self._collision_wire:
            self._collision_wire = {key: CollisionWorld.from_value(dict(id=key[0], timestamp=key[1],
                points=cloud.points.detach().cpu().tolist(), resolution=cloud.resolution,
                pose=[0., 0., 0., 1., 0., 0., 0.]))}
        if cloud.points.numel() == 0:
            # Empty geometry is invariant under base motion. Preserve its
            # publication identity (to clear an older world), but allow all
            # environments to share one native planning batch.
            return (self._collision_wire[key],) * len(envs)
        binding = self._group_by_name[group]
        arms = _robot_value(self.robot_cfg, 'arms')
        if arms is None:
            arms = _robot_value(self.robot_cfg, 'metadata', {}).get('manipulation', {})
        base_link = binding.base_link
        if not base_link:
            matches = [arm for arm in arms.values() if arm['ee_link'] == binding.tool_frame]
            if len(matches) != 1:
                raise ValueError('Collision planning requires an unambiguous robot base_link')
            base_link = matches[0]['base_link']
        # Multiple grasp candidates can reference the same environment.
        ids = tuple(dict.fromkeys(envs))
        base = Pose(observation.read(f'robot/{self.robot_name}/link/{base_link}/pose', env_ids=ids))
        inverse = Pose.from_matrix(torch.linalg.inv(base.to_transformation_matrix()))
        poses = inverse[:, [0, 1, 2, 6, 3, 4, 5]].detach().cpu().tolist()
        worlds = {env: self._collision_wire[key].with_pose(pose) for env, pose in zip(ids, poses)}
        return tuple(worlds[env] for env in envs)

    def run(
        self,
        observation: Any = None,
        *,
        qpos: Any | None = None,
        target_frame: Any | None = None,
        target_joints: torch.Tensor | None = None,
        targets: Any | None = None,
        groups: Sequence[str] | str | None = None,
        world: str = "world",
        envs: Sequence[int] | None = None,
        robot_name: str | None = None,
        dt: float = 0.01,
        max_attempts: int = 10,
        qpos_joint_names: Sequence[str] | None = None,
        collision_world: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
        batch: bool = True,
        target_path=None,
        max_velocity=None,
        max_acceleration=None,
        hold=0.,
        ik_only=False,
        ik_max_joint_delta=None,
        ik_tolerance=None,
        path_tolerance=(.002, .035),
        final_tolerance=(.002, .035),
        max_skipped_waypoints=0,
        max_joint_excursion=None,
        max_joint_travel=None,
    ) -> BatchPlanResult:
        if qpos is None and isinstance(observation, Mapping):
            qpos = observation.get("qpos")
        if target_frame is None:
            target_frame = targets
        if qpos is None or (target_frame is None) == (target_joints is None):
            raise ValueError("Provide qpos and exactly one of target_frame and target_joints")
        tensor = _as_qpos(qpos)
        if not batch:
            raise ValueError("Planner tools always require batch inputs")
        if collision_world is not None and getattr(self.planner_manager, "backend_options", {}).get(
                "options", {}).get("disable_collision_world", False) and (metadata or {}).get("require_collision_world"):
            raise ValueError("Planner configuration disables required static collision checks")
        selected_envs = envs
        if (not isinstance(selected_envs, tuple) or not selected_envs
                or len(selected_envs) != tensor.shape[0]
                or any(type(env) is not int or env < 0 for env in selected_envs)):
            raise ValueError("batch qpos rows and envs must align (envs may repeat for candidates)")
        if groups is None:
            selected_groups = tuple(group.name for group in self.groups)
        elif isinstance(groups, str):
            selected_groups = (groups,)
        else:
            selected_groups = tuple(str(group) for group in groups)
        if not selected_groups or len(set(selected_groups)) != len(selected_groups):
            raise ValueError("groups must contain at least one unique control group")
        for group in selected_groups:
            if group not in self._group_by_name:
                raise ValueError(f"unknown control group {group!r}; expected {tuple(self._group_by_name)}")
        if target_joints is not None:
            if len(selected_groups) != 1 or ik_only or target_path is not None:
                raise ValueError("Joint goals require one group and cannot be combined with IK or waypoints")
            width = len(self._group_by_name[selected_groups[0]].joint_names)
            if _as_qpos(target_joints).shape != (len(selected_envs), width):
                raise ValueError("target_joints must match batch and control group width")
            goals = target_joints.detach().cpu().tolist()
        else:
            if not isinstance(target_frame, Sequence) or len(target_frame) != len(selected_envs):
                raise ValueError("batch target_frame must contain one target per qpos row")
            target_maps = [self._targets(target, selected_groups, tensor) for target in target_frame]
        selected_qpos = tensor
        all_joint_names = tuple(qpos_joint_names or _robot_value(self.robot_cfg, "control_joint_names", _robot_value(self.robot_cfg, "joint_names", ())))
        if len(all_joint_names) != tensor.shape[1] or len(set(all_joint_names)) != len(all_joint_names):
            raise ValueError("qpos_joint_names must align with the robot qpos width")
        rows = selected_qpos.detach().cpu().tolist()
        if type(ik_only) is not bool:
            raise TypeError("ik_only must be bool")
        if ik_only and target_path is not None:
            raise ValueError("IK-only calls cannot contain a Cartesian path")
        if ik_tolerance is not None:
            if ik_max_joint_delta is None or len(ik_tolerance) != 2 or any(
                    not math.isfinite(v) or v <= 0 for v in ik_tolerance):
                raise ValueError("Bounded IK tolerances require a joint displacement limit and positive (metres, radians) limits")
        if ik_max_joint_delta is not None:
            if not ik_only or collision_world is not None:
                raise ValueError("Bounded IK requires IK-only mode without a collision world override")
            if not math.isfinite(ik_max_joint_delta) or ik_max_joint_delta <= 0:
                raise ValueError("Bounded IK requires a positive joint displacement limit")
            if any(len(self._group_by_name[group].tool_frames) != 1 or not self._group_by_name[group].planner_config
                   for group in selected_groups):
                raise ValueError("Bounded IK requires a URDF planner configuration for each single-tool group")
        row_metadata = [{**dict(metadata or {}), "ik_only": ik_only} for _ in rows]
        if target_path is not None:
            if len(selected_groups) != 1:
                raise ValueError("Cartesian paths require one joint control group")
            frames = self._group_by_name[selected_groups[0]].tool_frames
            paths = target_path if isinstance(target_path, Mapping) else {frames[0]: target_path}
            if set(paths) != set(frames):
                raise ValueError("target_path must cover the group's tool frames")
            first_path = next(iter(paths.values()))
            if not isinstance(first_path, torch.Tensor) or first_path.ndim != 3:
                raise ValueError("target_path requires [N,1..256,7] tensors")
            count = first_path.shape[1]
            for path in paths.values():
                if (not isinstance(path, torch.Tensor) or path.shape != (len(rows), count, 7)
                        or not 1 <= count <= 256 or path.dtype != tensor.dtype
                        or path.device != tensor.device or not torch.isfinite(path).all()):
                    raise ValueError("target_path requires aligned finite [N,1..256,7] matching qpos dtype/device")
            width = len(self._group_by_name[selected_groups[0]].joint_names)
            def limits(value):
                if value is None:
                    return None
                data = torch.as_tensor(value)
                if data.ndim > 1 or data.numel() not in (1, width) or not torch.isfinite(data).all() or (data <= 0).any():
                    raise ValueError('Path limits require a positive scalar or one value per joint')
                return data.item() if data.ndim == 0 else data.detach().cpu().tolist()
            max_velocity, max_acceleration = limits(max_velocity), limits(max_acceleration)
            if not math.isfinite(hold) or hold < 0:
                raise ValueError("Path hold must be finite and nonnegative")
            if type(max_skipped_waypoints) is not int or max_skipped_waypoints < -1:
                raise ValueError('max_skipped_waypoints must be -1 or a nonnegative integer')
            for tolerance in (path_tolerance, final_tolerance):
                if len(tolerance) != 2 or any(not math.isfinite(v) or v <= 0 for v in tolerance):
                    raise ValueError('Path tolerances require positive (metres, radians) pairs')
            if (max_joint_excursion is None) != (max_joint_travel is None):
                raise ValueError('Local path limits require both excursion and travel')
            if max_joint_excursion is not None and any(not math.isfinite(v) or v <= 0
                    for v in (max_joint_excursion, max_joint_travel)):
                raise ValueError('Local path limits must be finite and positive')
            for index, env in enumerate(selected_envs):
                converted = [self._backend_target(
                    {frame: Pose(paths[frame][index, step]) for frame in frames} if len(frames) > 1
                    else Pose(paths[frames[0]][index, step]), selected_groups[0], observation, env)
                    for step in range(count)]
                row_metadata[index]['cartesian_path'] = [
                    {frame: pose.to_dict() for frame, pose in value.items()} if isinstance(value, Mapping)
                    else value.to_dict() for value in converted]
                row_metadata[index].update(max_velocity=max_velocity, max_acceleration=max_acceleration, hold=hold,
                    path_tolerance=path_tolerance, final_tolerance=final_tolerance,
                    max_skipped_waypoints=max_skipped_waypoints, max_joint_excursion=max_joint_excursion,
                    max_joint_travel=max_joint_travel)
        per_row = [dict() for _ in rows]
        path_metadata = [dict() for _ in rows]
        failures = [[] for _ in rows]
        for group in selected_groups:
            if ik_max_joint_delta is None and collision_world is None:
                worlds = self._collision_worlds(observation, selected_envs, group)
            else:
                worlds = (collision_world,) * len(rows)
            requests = []
            for index, (row, env_id) in enumerate(zip(rows, selected_envs)):
                requests.append(PlanRequest(
                    group, row, None if target_joints is not None else
                    self._backend_target(target_maps[index][group], group, observation, env_id),
                    target_joints=goals[index] if target_joints is not None else None,
                    qpos_joint_names=all_joint_names, dt=dt, max_attempts=max_attempts,
                    world=worlds[index], metadata=row_metadata[index],
                ))
            if ik_max_joint_delta is None:
                responses = self.planner_manager.plan_batch(tuple(requests))
            else:
                responses = self._bounded_ik(group, requests, ik_max_joint_delta,
                                             ik_tolerance or (.005, .035))
            for index, response in enumerate(responses):
                env_id = selected_envs[index]
                if not response.success:
                    failures[index].append({"env_id": env_id, "batch_index": index, "group": group, "status": response.status,
                                            "error": response.error, "diagnostics": dict(response.diagnostics),
                                            **({"path_stage": response.diagnostics['path_stage']}
                                               if 'path_stage' in response.diagnostics else {})})
                else:
                    per_row[index][(env_id, group)] = response.trajectory.to_dict()
                    if target_path is not None:
                        path_metadata[index] = {'path_skipped_waypoints': {
                            str(env_id): list(response.diagnostics['skipped_waypoints'])}}
        group_joints = {group: tuple(self._group_by_name[group].joint_names) for group in selected_groups}
        def result(index):
            if failures[index]:
                return PlanningFailure(tuple(failures[index]))
            return JointPlanResult(world, (selected_envs[index],), robot_name or self.robot_name,
                                   all_joint_names, selected_qpos[index:index + 1], float(dt), per_row[index], group_joints,
                                   {"planner": self.tool_name, **path_metadata[index]})
        return BatchPlanResult(tuple(result(index) for index in range(len(rows))))

    def close(self) -> None:
        if self._owns_planner_manager:
            self.planner_manager.close()


__all__ = ["CuroboPlannerTool"]
