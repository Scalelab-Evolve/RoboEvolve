"""Planner backend implementations.

Imports of torch/cuRobo are intentionally delayed until ``CuroboV2Backend`` is
constructed, allowing protocol and fake-backend tests in a plain Python env.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from collections.abc import Mapping
from typing import Any, Protocol
import math
import json

from plugin.tool.planner.curobo_planner.protocol import PlanRequest, PlanResponse, TargetFrame, Trajectory
from plugin.tool.planner.curobo_planner.config import DEFAULT_MOTION_BATCH_SIZE


class PlannerBackend(Protocol):
    def plan(self, request: PlanRequest) -> PlanResponse: ...
    def plan_batch(self, requests: tuple[PlanRequest, ...]) -> tuple[PlanResponse, ...]: ...
    def close(self) -> None: ...


def _fail(status: str, error: str, **diagnostics: Any) -> PlanResponse:
    return PlanResponse(False, status, error=error, diagnostics=diagnostics)


class FakeCuroboBackend:
    """Deterministic backend for transport/manager tests without CUDA.

    A fake request may include ``metadata.fake_target_qpos``; a pose-only target
    returns ``unsupported_target`` so tests never accidentally claim to exercise
    inverse kinematics.
    """
    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config)
        self.config["options"] = dict(self.config.get("options") or {})
        self.config["options"].update({k: v for k, v in self.config.items() if k in {"horizon"}})
        self.joint_names = tuple(str(v) for v in self.config.get("joint_names", ()))
        if not self.joint_names:
            raise ValueError("fake planner requires joint_names")
        self.horizon = int(self.config["options"].get("horizon", 8))
        if self.horizon < 2:
            raise ValueError("fake planner horizon must be at least 2")
        self.closed = False
        self.plan_calls = 0

    def plan(self, request: PlanRequest) -> PlanResponse:
        if self.closed:
            return _fail("closed", "planner backend is closed")
        self.plan_calls += 1
        if len(request.qpos) != len(self.joint_names):
            if request.qpos_joint_names is None:
                return _fail("invalid_qpos", f"expected {len(self.joint_names)} qpos values, got {len(request.qpos)}")
            by_name = dict(zip(request.qpos_joint_names, request.qpos))
            if any(name not in by_name for name in self.joint_names):
                return _fail("invalid_qpos", "qpos_joint_names do not cover planner joints")
            start = tuple(by_name[name] for name in self.joint_names)
        else:
            start = request.qpos
        values = request.target_joints or request.metadata.get("fake_target_qpos")
        if values is None:
            return _fail("unsupported_target", "fake backend requires metadata.fake_target_qpos")
        try:
            goal = tuple(float(v) for v in values)
        except (TypeError, ValueError):
            return _fail("invalid_target", "target joint_positions must be numeric")
        if len(goal) != len(self.joint_names) or any(not math.isfinite(v) for v in goal):
            return _fail("invalid_target", f"target joint_positions must contain {len(self.joint_names)} finite values")
        rows = []
        for i in range(self.horizon):
            alpha = i / (self.horizon - 1)
            rows.append(tuple(a + alpha * (b - a) for a, b in zip(start, goal)))
        velocities = [tuple((b - a) / ((self.horizon - 1) * request.dt) for a, b in zip(start, goal)) for _ in rows]
        velocities[0] = tuple(0.0 for _ in goal)
        velocities[-1] = tuple(0.0 for _ in goal)
        return PlanResponse(True, "success", Trajectory(self.joint_names, tuple(rows), tuple(velocities), request.dt), diagnostics={"backend": "fake", "plan_calls": self.plan_calls})

    def plan_batch(self, requests: tuple[PlanRequest, ...]) -> tuple[PlanResponse, ...]:
        return tuple(self.plan(request) for request in requests)

    def close(self) -> None:
        self.closed = True


def _resolve_paths(value: Any, root: Path) -> Any:
    if isinstance(value, Mapping):
        return {key: _resolve_paths(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(item, root) for item in value]
    if isinstance(value, str) and Path(value).suffix.lower() in {".urdf", ".yml", ".yaml", ".usd", ".usda", ".obj", ".stl", ".dae"}:
        path = Path(value).expanduser()
        if not path.is_absolute():
            candidate = (root / path).resolve()
            if candidate.exists():
                return str(candidate)
    return value


def _load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("CuroboV2Backend requires PyYAML to load planner_config") from exc
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"planner config {path} must contain a mapping")
    return _resolve_paths(value, path.parent)


def _v2_robot_config(config: Mapping[str, Any]) -> dict[str, Any]:
    robot = deepcopy(config.get("robot_cfg", config))
    robot.pop("planner", None)
    kin = robot.get("kinematics")
    if not isinstance(kin, dict):
        raise ValueError("cuRobo V2 config requires robot_cfg.kinematics")
    if kin.get("use_usd_kinematics"):
        raise ValueError("cuRobo V2 backend requires URDF kinematics")
    for key in ("use_usd_kinematics", "usd_path", "usd_robot_root", "isaac_usd_path", "usd_flip_joints", "usd_flip_joint_limits"):
        kin.pop(key, None)
    if "ee_link" in kin:
        tip = kin.pop("ee_link")
        kin.setdefault("tool_frames", [tip])
    if "tool_frames" not in kin:
        raise ValueError("cuRobo V2 config requires kinematics.tool_frames")
    if kin.get("asset_root_path") is None:
        kin["asset_root_path"] = ""
    cspace = kin.get("cspace")
    if not isinstance(cspace, dict) or not cspace.get("joint_names"):
        raise ValueError("cuRobo V2 config requires kinematics.cspace.joint_names")
    if "retract_config" in cspace:
        if "default_joint_position" in cspace:
            raise ValueError("cspace cannot define both retract_config and default_joint_position")
        cspace["default_joint_position"] = cspace.pop("retract_config")
    clip = cspace.get("position_limit_clip")
    if isinstance(clip, list) and len(clip) == len(cspace["joint_names"]) and len(set(clip)) == 1:
        # A scalar keeps the same margin when cuRobo drops locked joints from the active tree.
        cspace["position_limit_clip"] = clip[0]
    kin["format_version"] = 2.0
    return robot


def _restrict_cspace(robot: dict[str, Any], joint_names: tuple[str, ...]) -> None:
    """Remove locked/non-controlled joints from one arm's V2 cspace."""
    kin = robot["kinematics"]
    cspace = kin["cspace"]
    source_names = tuple(cspace["joint_names"])
    missing = [name for name in joint_names if name not in source_names]
    if missing:
        raise ValueError(f"planner joints are missing from cspace: {missing}")
    indices = [source_names.index(name) for name in joint_names]
    cspace["joint_names"] = list(joint_names)
    for key in ("default_joint_position", "null_space_weight", "cspace_distance_weight", "position_limit_clip"):
        if key not in cspace:
            continue
        value = cspace[key]
        if isinstance(value, list) and len(value) == len(source_names):
            cspace[key] = [value[index] for index in indices]
    locks = kin.get("lock_joints")
    if isinstance(locks, Mapping):
        kin["lock_joints"] = {name: value for name, value in locks.items() if name in joint_names}


class CuroboV2Backend:
    """cuRobo V2 BatchMotionPlanner adapter for one robot control group."""
    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config)
        self.joint_names = tuple(str(v) for v in self.config.get("joint_names", ()))
        if not self.joint_names:
            raise ValueError("curobo planner requires joint_names")
        try:
            import torch
            import curobo
            version = curobo.__version__
            if version.split(".")[:2] != ["0", "9"]:
                raise RuntimeError(f"CuroboV2Backend requires cuRobo 0.9.x, found {version}")
            from curobo.batch_motion_planner import BatchMotionPlanner as MotionPlanner, MotionPlannerCfg
            from curobo.types import GoalToolPose, JointState, Pose
            for name, value in (("MotionPlannerCfg.create", getattr(MotionPlannerCfg, "create", None)), ("MotionPlanner", MotionPlanner), ("GoalToolPose.from_poses", getattr(GoalToolPose, "from_poses", None)), ("JointState.from_position", getattr(JointState, "from_position", None))):
                if not callable(value):
                    raise RuntimeError(f"cuRobo V2 API missing {name}")
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError("CuroboV2Backend requires an installed cuRobo V2 package; use FakeCuroboBackend for tests") from exc
        self._torch = torch
        self._GoalToolPose, self._JointState, self._Pose = GoalToolPose, JointState, Pose
        planner_config = self.config.get("planner_config")
        raw = _load_yaml(planner_config) if isinstance(planner_config, (str, Path)) else dict(planner_config or {})
        # The ALOHA YAML uses paths relative to its own asset directory.
        if isinstance(planner_config, (str, Path)):
            root = Path(planner_config).expanduser().resolve().parent
            kin = raw.get("robot_cfg", raw).get("kinematics", {})
            for key in ("urdf_path", "collision_spheres"):
                if isinstance(kin.get(key), str) and not Path(kin[key]).is_absolute():
                    kin[key] = str(root / kin[key])
            if kin.get("asset_root_path") is None:
                kin["asset_root_path"] = str(root)
            # V2 accepts an inline sphere mapping reliably across releases;
            # absolute paths are otherwise interpreted relative to cuRobo's
            # asset root by older 0.8 loaders.
            sphere_file = kin.get("collision_spheres")
            if isinstance(sphere_file, str) and Path(sphere_file).is_file():
                with Path(sphere_file).open("r", encoding="utf-8") as stream:
                    sphere_data = __import__("yaml").safe_load(stream)
                if isinstance(sphere_data, dict) and "collision_spheres" in sphere_data:
                    kin["collision_spheres"] = sphere_data["collision_spheres"]
        options = dict(self.config.get("options") or {})
        robot = _v2_robot_config(raw)
        self.tool_frames = tuple(self.config.get("tool_frames") or options.get("tool_frames") or
                                 (self.config.get("tool_frame") or robot["kinematics"]["tool_frames"][0],))
        self.tool_frame = self.tool_frames[0]
        if not set(self.tool_frames).issubset(robot["kinematics"]["tool_frames"]):
            raise ValueError("configured tool frames are absent from robot kinematics")
        kwargs = {k: options[k] for k in ("num_trajopt_seeds", "use_cuda_graph", "num_ik_seeds",
            "interpolation_buffer_size", "num_knots", "graph_planner_algorithm", "enable_timeopt") if k in options}
        # Keep the embodiment's collision policy explicit.  cuRobo 0.9
        # exposes this on MotionPlannerCfg.create; silently dropping the
        # option makes planner migrations impossible to diagnose.
        if "self_collision_check" in options:
            kwargs["self_collision_check"] = bool(options["self_collision_check"])
        if 'posture_cost' in raw.get('planner', {}):
            from plugin.tool.planner.curobo_planner.posture import posture_options
            kwargs.update(posture_options(raw['planner']['posture_cost']))
        if 'path_limits' in self.config:
            # A path service owns these limits; never raise the embodiment limits.
            velocity, acceleration = self.config['path_limits']
            cspace = robot['kinematics']['cspace']
            if velocity is not None:
                import xml.etree.ElementTree as ET
                joints = ET.parse(robot['kinematics']['urdf_path']).getroot().findall('joint')
                limits = {joint.get('name'): float(joint.find('limit').get('velocity'))
                          for joint in joints if joint.get('name') in cspace['joint_names']}
                native = torch.tensor([limits[name] for name in cspace['joint_names']])
                scale = torch.as_tensor(cspace.get('velocity_scale', 1.))
                cspace['velocity_scale'] = torch.minimum(scale, torch.as_tensor(velocity)/native).tolist()
            if acceleration is not None:
                native = (torch.as_tensor(cspace.get('max_acceleration', 10.)) *
                          torch.as_tensor(cspace.get('acceleration_scale', 1.)))
                cspace['max_acceleration'] = torch.minimum(native, torch.as_tensor(acceleration)).tolist()
                cspace['acceleration_scale'] = 1.
            kwargs['enable_timeopt'] = False
            kwargs.setdefault('num_knots', 64)
        # Native plan_pose shares one capacity across IK, graph seeds and TrajOpt.
        # Retain ik_batch_size as a legacy alias only when batch_size is absent.
        self.batch_size = int(options.get("batch_size", options.get("ik_batch_size", DEFAULT_MOTION_BATCH_SIZE)))
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._dt = float(self.config.get("interpolation_dt", options.get("dt", 0.01)))
        # The factory sizes the dense trajectory buffer using this control period.
        native_cfg = MotionPlannerCfg.create(robot=robot, max_batch_size=self.batch_size,
            collision_cache={"mesh": 1}, interpolation_dt=self._dt, **kwargs)
        self._native = MotionPlanner(native_cfg)
        self._device_cfg = getattr(native_cfg, "device_cfg", None)
        # Warmup is useful for interactive latency, but it is prohibitively
        # expensive when every short-lived collection worker constructs a
        # fresh planner service.  cuRobo also performs the required lazy
        # compilation on the first plan call, so collection can opt out and
        # pay the cost only for a planner that is actually used.
        if options.get("warmup", True):
            self._warmup(options.get("graph_planner_algorithm", "prm"))
        from plugin.tool.planner.curobo_planner.collision import PointCloudScene
        self._collision_scene = PointCloudScene(self._native,
            workspace_radius=raw.get('planner', {}).get('collision_workspace_radius'))
        self.closed = False

    def _warmup(self, algorithm):
        graph = getattr(self._native, "graph_planner", None)
        sampler = getattr(graph, "sampling_strategy", None)
        if algorithm != "prm" or sampler is None:
            self._native.warmup()
            return

        # cuRobo's PRM warmup slices starts and goals at different offsets.
        # Collision rejection can leave too few samples for the second slice.
        self._native.warmup(enable_graph=False)
        size = self.batch_size * self._native.trajopt_solver.config.num_seeds
        rounds = 5
        samples = sampler.generate_feasible_action_samples(2 * rounds * size)
        if not len(samples):
            raise RuntimeError("cuRobo PRM warmup found no feasible joint configurations")
        for iteration in range(rounds):
            offsets = self._torch.arange(2 * size, device=samples.device) + iteration * size
            start, goal = samples[offsets % len(samples)].chunk(2)
            graph.find_path(x_start=start.contiguous(), x_goal=goal.contiguous())
            graph.reset_buffer()
        graph.reset_seed()

    def plan(self, request: PlanRequest) -> PlanResponse:
        return self.plan_batch((request,))[0]

    def plan_batch(self, requests: tuple[PlanRequest, ...]) -> tuple[PlanResponse, ...]:
        """Adapt requests to native planning; cuRobo owns IK/Graph/TrajOpt retries."""
        if not requests:
            raise ValueError("planning batch cannot be empty")
        first = requests[0]
        if any((r.group, r.dt, r.max_attempts, r.world) !=
               (first.group, first.dt, first.max_attempts, first.world) for r in requests):
            raise ValueError("batch must share group, dt, attempts and collision world")
        if any((r.target_joints is None) != (first.target_joints is None) for r in requests):
            raise ValueError("Cannot mix joint and pose goals in a native batch")
        if self.closed:
            return tuple(_fail("closed", "planner backend is closed") for _ in requests)
        if not math.isclose(first.dt, self._dt, rel_tol=1e-7, abs_tol=1e-9):
            return tuple(_fail("dt_mismatch", "request dt differs from planner dt") for _ in requests)
        backend_options = getattr(self, "config", {}).get("options", {})
        if (first.world is not None or hasattr(self, '_collision_scene')) and not backend_options.get("disable_collision_world", False):
            self._collision_scene.update(first.world)
        responses = [None] * len(requests)
        valid = []
        for index, request in enumerate(requests):
            try:
                qpos = request.qpos
                if request.qpos_joint_names is not None:
                    by_name = dict(zip(request.qpos_joint_names, qpos))
                    qpos = tuple(by_name[name] for name in self.joint_names)
                if len(qpos) != len(self.joint_names):
                    raise ValueError("qpos does not cover planner joints")
                valid.append((index, request, qpos))
            except (KeyError, ValueError) as exc:
                responses[index] = _fail("invalid_qpos", str(exc))
        if any(bool(request.metadata.get("ik_only")) != bool(first.metadata.get("ik_only")) for request in requests):
            raise ValueError("Do not mix IK-only and motion planning requests")
        if any('cartesian_path' in request.metadata for request in requests):
            if not all('cartesian_path' in request.metadata and not request.metadata.get('ik_only') for request in requests):
                raise ValueError('Do not mix Cartesian paths and endpoint/IK-only requests')
            self._plan_waypoints(valid, responses)
            return tuple(responses)
        if first.metadata.get("ik_only"):
            for index, request, qpos, seeds in self._solve_ik(valid, responses):
                start = seeds.new_tensor(qpos)
                # Choose the valid solution nearest the measured joints; no Graph/TrajOpt.
                nearest = (seeds - start).square().sum(dim=-1).argmin()
                goal = tuple(seeds[nearest].detach().cpu().tolist())
                responses[index] = PlanResponse(True, "success",
                    Trajectory(self.joint_names, (tuple(qpos), goal), None, request.dt),
                    diagnostics={"planning_stage": "ik_only"})
            return tuple(responses)
        self._plan_motion(valid, responses, max_attempts=first.max_attempts)
        return tuple(responses)

    def _plan_motion(self, rows, responses, *, max_attempts):
        for offset in range(0, len(rows), self.batch_size):
            chunk = rows[offset:offset + self.batch_size]
            padded = chunk + [chunk[-1]] * (self.batch_size - len(chunk))
            joint_goal = chunk[0][1].target_joints is not None
            diagnostics = {"planning_stage": "native_cspace" if joint_goal else "native_pose", "attempt_limit": max_attempts}
            try:
                start, target = self._inputs(padded)
                backend_options = getattr(self, "config", {}).get("options", {})
                attempt_limit = int(backend_options.get("max_attempts", max_attempts))
                if attempt_limit < 1:
                    raise ValueError("planner option max_attempts must be positive")
                plan_options = {"max_attempts": attempt_limit,
                    "enable_graph_attempt": int(backend_options.get(
                        "enable_graph_attempt", 1 if max_attempts > 1 else 0))}
                for name in ("use_implicit_goal", "success_ratio", "finetune_attempts",
                             "outer_iterations", "time_optimal_iters", "finetune_iters",
                             "finetune_dt_scale"):
                    if name in backend_options:
                        plan_options[name] = (bool(backend_options[name])
                                              if name == "use_implicit_goal" else backend_options[name])
                if joint_goal:
                    result = self._native.plan_cspace(target, start, **{
                        k: plan_options[k] for k in ("max_attempts", "enable_graph_attempt", "finetune_attempts")
                        if k in plan_options})
                    if result is None:
                        for index, *_ in chunk:
                            responses[index] = _fail("no_solution", "No valid joint path", **diagnostics)
                        continue
                else:
                    result = self._native.plan_pose(target, start, **plan_options)
                if result is None:
                    for index, *_ in chunk:
                        responses[index] = _fail("ik_failed", "cuRobo found no IK solution within the attempt budget",
                                                 phase="ik", **diagnostics)
                    continue
                # Public plan_pose returns the single top-ranked seed per problem.
                success = result.success.reshape(self.batch_size)
                if not bool(success.any()):
                    # Preserve the native target/start values in diagnostics;
                    # a no_solution without these values is not actionable
                    # when validating a cuRobo version migration.
                    try:
                        diagnostics.update({
                            "start_qpos": start.position[0].detach().cpu().tolist(),
                            "target_position": target.position[0, 0, 0].detach().cpu().tolist(),
                            "target_quaternion": target.quaternion[0, 0, 0].detach().cpu().tolist(),
                        })
                    except (AttributeError, IndexError, TypeError):
                        pass
                    for index, *_ in chunk:
                        responses[index] = _fail("no_solution", "cuRobo did not find a valid path", **diagnostics)
                    continue
                traj = result.interpolated_trajectory.reorder(list(self.joint_names))
                positions = traj.position.reshape(self.batch_size, -1, len(self.joint_names))
                velocities = self._torch.zeros_like(positions) if traj.velocity is None else traj.velocity.reshape_as(positions)
                lengths = result.interpolated_last_tstep.reshape(self.batch_size)
                for row, (index, request, _) in enumerate(chunk):
                    if not bool(success[row]):
                        responses[index] = _fail("no_solution", "cuRobo did not find a valid path", **diagnostics)
                        continue
                    length = int(lengths[row].item())
                    pos = positions[row, :length].detach().cpu().tolist()
                    vel = velocities[row, :length].detach().cpu().tolist()
                    responses[index] = PlanResponse(True, "success", Trajectory(
                        self.joint_names, tuple(map(tuple, pos)), tuple(map(tuple, vel)), request.dt),
                        diagnostics={"backend": "curobo_v2", "tool_frames": list(getattr(self, 'tool_frames', (self.tool_frame,))),
                                     "batch_size": len(chunk), "native_batch_size": self.batch_size,
                                     "trajectory_length": length, **diagnostics})
            except Exception as exc:
                for index, *_ in chunk:
                    responses[index] = _fail("backend_error", str(exc), phase="motion",
                                             exception=type(exc).__name__, **diagnostics)

    def _plan_waypoints(self, rows, responses):
        """Native whole-path solves; a skipped target triggers a fresh whole-path solve."""
        paths = {index: list(enumerate(request.metadata['cartesian_path'])) for index, request, _ in rows}
        skipped = {index: [] for index, *_ in rows}
        pending = list(rows)
        while pending:
            batches = {}
            for row in pending:
                index, request, _ = row
                options = {key: value for key, value in request.metadata.items() if key != 'cartesian_path'}
                batches.setdefault((len(paths[index]), json.dumps(options, sort_keys=True)), []).append(row)
            pending = []
            for batch in batches.values():
                for offset in range(0, len(batch), self.batch_size):
                    chunk = batch[offset:offset+self.batch_size]
                    padded = chunk + [chunk[-1]]*(self.batch_size-len(chunk))
                    try:
                        if self._native.config.trajopt_solver_config.enable_timeopt:
                            raise ValueError('Cartesian paths require the dedicated path service with enable_timeopt=False')
                        start, _ = self._inputs(padded)
                        frames = self.tool_frames
                        targets = [[[TargetFrame.from_value(pose[frame] if len(frames) > 1 else pose)
                                     for frame in frames] for _, pose in paths[index]] for index, *_ in padded]
                        position = start.position.new_tensor([[[p.position for p in step] for step in row] for row in targets])
                        quaternion = start.position.new_tensor([[[p.quaternion for p in step] for step in row] for row in targets])
                        target = self._GoalToolPose(list(frames), position[:, :, :, None], quaternion[:, :, :, None])
                        options = chunk[0][1].metadata
                        backend_options = getattr(self, "config", {}).get("options", {})
                        waypoint_options = {
                            "path_tolerance": tuple(options.get('path_tolerance', (.002, .035))),
                            "final_tolerance": tuple(options.get('final_tolerance', (.002, .035))),
                            "max_attempts": int(backend_options.get("max_attempts", chunk[0][1].max_attempts)),
                        }
                        for name in ("finetune_attempts", "outer_iterations", "finetune_iters"):
                            if name in backend_options:
                                waypoint_options[name] = backend_options[name]
                        result = self._native.plan_pose_waypoints(target, start, **waypoint_options)
                        for row, (index, request, _) in enumerate(chunk):
                            response = self._waypoint_response(result, row, request, len(paths[index]))
                            stage = response.diagnostics.get('path_stage')
                            budget = request.metadata.get('max_skipped_waypoints', 0)
                            can_skip = (not response.success and stage is not None and stage < len(paths[index])-1
                                and response.status in ('no_solution', 'nonlocal_contact_motion')
                                and (budget == -1 or len(skipped[index]) < budget))
                            if can_skip:
                                skipped[index].append(paths[index].pop(stage)[0])
                                pending.append(chunk[row])
                                continue
                            diagnostics = {**response.diagnostics, 'planning_stage': 'native_pose_waypoints',
                                'path_waypoints': len(request.metadata['cartesian_path']),
                                'skipped_waypoints': skipped[index]}
                            if stage is not None:
                                diagnostics['path_stage'] = paths[index][stage][0]
                            responses[index] = PlanResponse(response.success, response.status, response.trajectory,
                                                            response.error, diagnostics)
                    except Exception as exc:
                        for index, *_ in chunk:
                            responses[index] = _fail('backend_error', str(exc), planning_stage='native_pose_waypoints',
                                exception=type(exc).__name__, skipped_waypoints=skipped[index])

    def _waypoint_response(self, result, row, request, count):
        """Check native tracking and every executed sample's local joint limits."""
        if result is None:
            return _fail('ik_failed', 'cuRobo found no terminal IK solution', path_stage=count-1)
        if not bool(result.success.reshape(self.batch_size)[row]):
            # Only attribute failure to a waypoint when native reference errors
            # identify its interval. Collision/dynamics-only failures do not skip.
            tolerance = request.metadata.get('path_tolerance', (.002, .035))
            score = self._torch.maximum(result.path_position_error[row, 0]/tolerance[0],
                                        result.path_rotation_error[row, 0]/tolerance[1]).amax(dim=-1)
            details = {}
            if bool((score > 1).any()):
                stage = int(self._torch.searchsorted(result.waypoint_indices, score.argmax()))
                details['path_stage'] = min(stage, count-1)
            return _fail('no_solution', 'cuRobo did not find a valid Cartesian path', **details)
        trajectory = result.interpolated_trajectory.reorder(list(self.joint_names))
        length = int(result.interpolated_last_tstep.reshape(self.batch_size)[row])
        positions = trajectory.position.reshape(self.batch_size, -1, len(self.joint_names))[row, :length]
        velocities = (self._torch.zeros_like(positions) if trajectory.velocity is None else
                      trajectory.velocity.reshape(self.batch_size, -1, len(self.joint_names))[row, :length])
        excursion = request.metadata.get('max_joint_excursion')
        if excursion is not None:
            travel = request.metadata['max_joint_travel']
            native_dt = float(result.js_solution.dt.reshape(self.batch_size, -1)[row, 0])
            boundaries = [0., *(result.waypoint_indices*native_dt/request.dt).detach().cpu().tolist()]
            boundaries[-1] = length-1
            for stage, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
                span = positions[max(0, math.floor(begin)):min(length, math.ceil(end)+1)]
                maximum = float((span-span[0]).abs().amax())
                distance = float(span.diff(dim=0).abs().sum(dim=0).amax())
                if maximum > excursion or distance > travel:
                    return _fail('nonlocal_contact_motion', 'Native path exceeds local joint limits', path_stage=stage,
                        max_joint_excursion=maximum, max_joint_travel=distance,
                        excursion_limit=excursion, travel_limit=travel)
        hold = math.ceil(request.metadata.get('hold', 0.)/request.dt)
        if hold:
            positions = self._torch.cat((positions, positions[-1:].expand(hold, -1)))
            velocities = self._torch.cat((velocities, self._torch.zeros_like(velocities[:1]).expand(hold, -1)))
        return PlanResponse(True, 'success', Trajectory(self.joint_names,
            tuple(map(tuple, positions.detach().cpu().tolist())),
            tuple(map(tuple, velocities.detach().cpu().tolist())), request.dt),
            diagnostics={'backend': 'curobo_v2', 'collision_checking': True,
                         'trajectory_length': len(positions), 'attempt_limit': request.max_attempts})

    def _inputs(self, rows):
        device = getattr(self._device_cfg, "device", None)
        tensor = lambda values: self._torch.tensor(values, dtype=self._torch.float32, device=device)
        start = self._JointState.from_position(tensor([v[2] for v in rows]),
            joint_names=list(self.joint_names))
        native_names = getattr(self._native, "joint_names", self.joint_names)
        reorder = getattr(start, "reorder", None)
        if callable(reorder):
            start = reorder(native_names)
        frames = getattr(self, 'tool_frames', (self.tool_frame,))
        if rows[0][1].target_joints is not None:
            goal = self._JointState.from_position(tensor([v[1].target_joints for v in rows]),
                                                  joint_names=list(self.joint_names))
            return start, goal.reorder(native_names)
        targets = [v[1].targets(frames) for v in rows]
        goals = {frame: self._Pose(position=tensor([row[frame].position for row in targets]),
                                  quaternion=tensor([row[frame].quaternion for row in targets]))
                 for frame in frames}
        return start, self._GoalToolPose.from_poses(goals)

    def _solve_ik(self, rows, responses):
        """Solve IK-only requests with the same native solver and fixed capacity."""
        reachable = []
        for offset in range(0, len(rows), self.batch_size):
            chunk = rows[offset:offset + self.batch_size]
            try:
                # Keep the native CUDA shape fixed, including the tail. Slice
                # results here rather than using cuRobo's partial-batch path.
                padded = chunk + [chunk[-1]] * (self.batch_size - len(chunk))
                start, target = self._inputs(padded)
                result = self._native.ik_solver.solve_pose(
                    target, current_state=start,
                    return_seeds=self._native.trajopt_solver.config.num_seeds)
                success = result.success.reshape(self.batch_size, -1)[:len(chunk)]
                order = [self._native.joint_names.index(name) for name in self.joint_names]
                seeds = result.solution.reshape(self.batch_size, success.shape[1], -1)[:len(chunk), :, order]
                # Nearest-seed selection must only consider successful IK seeds.
                first = success.to(dtype=self._torch.int64).argmax(dim=1)
                primary = seeds[self._torch.arange(len(chunk), device=seeds.device), first]
                seeds = self._torch.where(success[..., None], seeds, primary[:, None, :])
                accepted = success.any(dim=-1).detach().cpu().tolist()
                survivors = []
                for row, (index, request, qpos) in enumerate(chunk):
                    if accepted[row]:
                        # Clone before the next IK call reuses its CUDA buffers.
                        survivors.append((index, request, qpos, seeds[row].clone()))
                    else:
                        responses[index] = _fail("ik_failed", "No valid IK solution", phase="ik")
                reachable.extend(survivors)
            except Exception as exc:
                for index, *_ in chunk:
                    responses[index] = _fail("backend_error", str(exc), phase="ik", exception=type(exc).__name__)
        return reachable

    def close(self) -> None:
        if not self.closed:
            close = getattr(self._native, "destroy", None) or getattr(self._native, "close", None)
            if close is not None:
                close()
            self.closed = True


def create_backend(config: Mapping[str, Any]) -> PlannerBackend:
    """Select a backend explicitly; defaults to real cuRobo for safety."""
    kind = str(config.get("backend", "curobo_v2")).lower()
    if kind in {"fake", "test"}:
        return FakeCuroboBackend(config)
    if kind == "pink":
        from plugin.tool.planner.pink_planner import PinkBackend
        return PinkBackend(config)
    if kind in {"curobo", "curobo_v2"}:
        return CuroboV2Backend(config)
    raise ValueError(f"unknown planner backend {kind!r}")
