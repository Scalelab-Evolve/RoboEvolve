"""Process-local manager for one :class:`BaseScene` robot batch."""
from __future__ import annotations

from dataclasses import dataclass


from typing import Any, Iterator

import torch

from roboevolve.interface.action import ActionCommand, ActionType, ControlGroup
from roboevolve.observation.utils.values import encode_label
from roboevolve.utils.routing import PathRouter
from roboevolve.utils.indexing import find_scene_component, resolve_prim_paths, select_env_ids

from roboevolve.scene.robot.base_robot import BaseRobot, BaseRobotCfg


@dataclass
class RobotManagerCfg:
    """Robot registry behavior; robot instances are declared by EnvBuilder."""


class RobotManager:
    """Manage all batched robots belonging to one World.

    The native articulation is owned by ``InteractiveScene``.  This manager
    only binds a ``BaseRobot`` view, routes actions and exports state.  It has
    no world-id registry because one Runtime owns one BaseScene.
    """

    def __init__(self, cfg: RobotManagerCfg | None = None, *, world: Any | None = None,
                 runtime: Any | None = None) -> None:
        self.cfg = cfg if cfg is not None else RobotManagerCfg()
        self.world = world
        self.runtime = runtime
        self._robots: dict[str, BaseRobot] = {}
        self._configs: dict[str, BaseRobotCfg] = {}
        self._env_nums: int | None = None
        self._initialized = False
        self._closed = False
        self._description_signature = None
        self._descriptions = {}
        self._origin_poses = {}
        self.register_observation()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("RobotManager is closed.")

    def register_observation(self) -> None:
        """Register only the canonical, explicitly named robot fields."""
        self._observations = PathRouter()
        self._observations.register("<name>/embodiment", self._read_embodiment)
        self._observations.register("<name>/origin/env", self._read_env_origin)
        self._observations.register("<name>/link/<link>/pose", self._read_link_pose)
        self._observations.register("<name>/qpos", lambda name, env_ids: self._robots[name].get_qpos(env_ids))
        self._observations.register("<name>/qvel", lambda name, env_ids: self._robots[name].get_qvel(env_ids))
        self._observations.register("<name>/target_qpos", self._read_target_qpos)
        self._observations.register("<name>/target_qvel", self._read_target_qvel)
        self._observations.register("<name>/effort", lambda name, env_ids: self._robots[name].get_qeffort(env_ids))
        self._observations.register("<name>/qlimits", lambda name, env_ids: self._robots[name].get_joint_limits(env_ids))
        self._observations.register("<name>/chassis/pose", self._read_chassis_pose)
        self._observations.register("<name>/chassis/velocity", self._read_chassis_velocity)
        self._observations.register("<name>/chassis/command", self._read_chassis_command)
        self._observations.register("<name>/chassis/target_pose", self._read_chassis_target_pose)

    def add(self, robot: BaseRobot, name: str | None = None) -> BaseRobot:
        """Register one robot wrapper using the canonical argument order."""
        self._check_open()
        robot_name = robot.name if name is None else str(name).strip()
        if not robot_name or robot_name != robot.name:
            raise ValueError("Robot name must match the robot configuration.")
        if robot_name in self._robots:
            raise ValueError(f"Robot already exists: {robot_name!r}.")
        owner = robot._owner
        if owner is not None and owner is not self:
            raise ValueError(f"Robot {robot_name!r} is already owned by another RobotManager.")
        robot._owner = self
        self._robots[robot_name] = robot
        if self._initialized:
            try:
                robot.initialize(self.world.sim, self.world.scene)
                self._record_origins(robot_name, robot)
                self._publish_instance_paths()
            except BaseException:
                self._robots.pop(robot_name, None)
                robot._owner = None
                raise
        return robot

    def create(self, cfg: BaseRobotCfg, **kwargs: Any) -> BaseRobot:
        self._check_open()
        if cfg.name in self._configs:
            raise ValueError(f"Robot already exists: {cfg.name!r}.")
        robot_cls = self._asset_robot_class(cfg.robot_type)
        self._configs[cfg.name] = cfg
        try:
            return self.add(robot_cls(cfg, **kwargs))
        except BaseException:
            self._configs.pop(cfg.name, None)
            raise

    def _declarations(self) -> tuple[Any, ...]:
        return tuple(self._configs.values())

    def configs(self) -> tuple[BaseRobotCfg, ...]:
        return tuple(self._configs.values())

    def get(self, name: str) -> BaseRobot:
        try:
            return self._robots[name]
        except KeyError as exc:
            raise KeyError(f"Unknown Robot: {name!r}") from exc

    def _publish_instance_paths(self):
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            from roboevolve.scene.layout import InstanceBinding
            resources.publish_instance_bindings("robot", {
                robot.name: InstanceBinding(robot.prim_paths, tuple(range(robot.num_envs))) for robot in self._robots.values()
            })

    def remove(self, name: str, *, destroy: bool = True) -> BaseRobot:
        robot = self._robots.pop(name)
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            resources.forget_instance_binding("robot", name)
        self._origin_poses = {key: value for key, value in self._origin_poses.items()
                              if not key.startswith(name + '/')}
        try:
            if destroy:
                robot.close()
        finally:
            robot._owner = None
        return robot

    def names(self) -> tuple[str, ...]:
        return tuple(self._robots)

    def descriptions(self):
        """Reuse static descriptions until robot declarations change."""
        signature = tuple((name, id(robot.cfg)) for name, robot in self._robots.items())
        if signature != self._description_signature:
            self._descriptions = {name: robot.cfg.describe() for name, robot in self._robots.items()}
            self._description_signature = signature
        return self._descriptions

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        """Robot state is refreshed by the native scene update."""

    def available_keys(self) -> tuple[str, ...]:
        fields = ("embodiment", "qpos", "qvel", "effort", "qlimits", "origin/env", "target_qpos", "target_qvel")
        keys = [f"{name}/{field}" for name in self._robots for field in fields]
        for name, robot in self._robots.items():
            if robot.cfg.metadata.get('mobile_base'):
                keys.extend(f'{name}/chassis/{field}' for field in ('pose','velocity','command','target_pose'))
            for arm in robot.cfg.metadata.get("manipulation", {}).values():
                keys.extend(f"{name}/link/{arm[field]}/pose" for field in ("base_link", "ee_link"))
            for group in robot.cfg.control_groups:
                options = {} if group.planner is None else group.planner.options
                if options.get("base_link"):
                    keys.append(f"{name}/link/{options['base_link']}/pose")
        keys.extend(self._origin_poses)
        return tuple(dict.fromkeys(keys))

    def values(self) -> tuple[BaseRobot, ...]:
        return tuple(self._robots.values())

    def items(self) -> tuple[tuple[str, BaseRobot], ...]:
        return tuple(self._robots.items())

    def __contains__(self, name: str) -> bool:
        return name in self._robots

    def __getitem__(self, name: str) -> BaseRobot:
        return self.get(name)

    def __iter__(self) -> Iterator[BaseRobot]:
        return iter(self._robots.values())

    def __len__(self) -> int:
        return len(self._robots)

    @staticmethod
    def _native_for(scene: Any, name: str) -> Any | None:
        return find_scene_component(scene, name, ("articulations", "_articulations"))

    @staticmethod
    def _asset_robot_class(robot_type: Any) -> type[BaseRobot]:
        if isinstance(robot_type, type) and issubclass(robot_type, BaseRobot):
            return robot_type
        raise TypeError(f"Robot type {robot_type!r} must be a BaseRobot subclass from an embodiment.")

    def initialize(self, *, env_nums: int | None = None,
                   sim: Any = None, scene: Any = None) -> None:
        self._check_open()
        if self.world is None:
            raise RuntimeError("RobotManager requires an owning BaseScene.")
        if self._initialized:
            return
        scene = scene if scene is not None else self.world.scene
        sim = sim if sim is not None else self.world.sim
        env_nums = int(env_nums if env_nums is not None else self.world.cfg.scene.num_envs)
        created: list[BaseRobot] = []
        try:
            for cfg in self._declarations():
                name = cfg.name
                metadata = dict(cfg.metadata)
                native = self._native_for(scene, name)
                if native is None:
                    native = metadata.get("prim")
                if native is None:
                    raise KeyError(f"Scene has no robot articulation component {name!r}.")
                robot_type = cfg.robot_type
                robot_cls = self._asset_robot_class(robot_type)
                expression = cfg.prim_path or native.cfg.prim_path
                resources = getattr(self.world, "layout_manager", None)
                if resources is not None:
                    prim_paths = resources.instance_paths(expression, num_envs=env_nums,
                                                         prim_paths=metadata.get("prim_paths"))
                else:
                    prim_paths = resolve_prim_paths(metadata.get("prim_paths"), expression, env_nums,
                                                    stage=getattr(scene, "stage", None))
                robot = self._robots.get(name)
                if robot is None:
                    robot = robot_cls(cfg, prim=native, prim_paths=prim_paths)
                    self.add(robot)
                    created.append(robot)
                else:
                    robot.bind_articulation(native, prim_paths=prim_paths, num_envs=env_nums)
            for robot in self._robots.values():
                if robot.get_status() != "ready":
                    robot.initialize(sim, scene, num_envs=env_nums)
                if positions := robot.cfg.metadata.get("initial_joint_positions"):
                    qpos = robot.get_qpos().clone()
                    indices = [robot.joint_names.index(name) for name in positions]
                    qpos[:, indices] = qpos.new_tensor(list(positions.values()))
                    # Root placement restores the native defaults after warm-up.
                    robot._joint_field("default_joint_pos")[:, robot.storage.joint_ids[indices]] = qpos[:, indices]
                    mask = torch.zeros_like(qpos, dtype=torch.bool)
                    mask[:, indices] = True
                    robot.set_qpos(qpos, mask=mask)
        except BaseException:
            for robot in created:
                self._robots.pop(robot.name, None)
                robot._owner = None
                robot.close()
            raise
        self._env_nums = env_nums
        # Explicit initialization snapshot; later observations retain live references.
        self.refresh_origins(self._robots)
        self._publish_instance_paths()
        self._initialized = True

    def refresh_origins(self, names, env_ids=None):
        """Capture home poses on initialization and after layout root placement."""
        for name in names:
            self._record_origins(name, self._robots[name], env_ids)

    def _record_origins(self, name, robot, env_ids=None):
        for arm in robot.cfg.metadata.get("manipulation", {}).values():
            link = f"{name}/link/{arm['ee_link']}"
            key = f"{link}/origin_pose"
            if env_ids is None:
                self._origin_poses[key] = self.read_observation(f"{link}/pose").clone()
            else:
                self._origin_poses[key][list(env_ids)] = self.read_observation(f"{link}/pose", env_ids=env_ids)

    def reset(self, env_ids: Any = None) -> None:
        for robot in self._robots.values():
            robot.reset(env_ids)

    def pre_physics_step(self, dt):
        for robot in self._robots.values():
            robot.pre_physics_step(dt)

    def update(self, dt: float = 0.0) -> None:
        for robot in self._robots.values():
            robot.update(dt)

    @staticmethod
    def _at_substep(value: Any, substep: int) -> Any:
        if value is None:
            return None
        shape, ndim = value.shape, value.ndim
        if ndim >= 3:
            if int(shape[1]) < 1:
                raise ValueError("Action qpos horizon must not be empty.")
            return value[:, min(max(int(substep), 0), int(shape[1]) - 1)]
        return value

    def apply_action(self, command: ActionCommand, substep: int = 0) -> None:
        robot = self.get(command.robot_name)
        if substep < 0 or substep >= command.duration:
            return
        selected = select_env_ids(command.envs, self._env_nums or robot.num_envs)
        selected_index = torch.as_tensor(selected, device=robot.get_qpos().device, dtype=torch.long)
        for group_name, stream in command.at(substep).items():
            target, mask = self._materialize_group(stream, selected, selected_index, robot)
            if command.set_state:
                active = mask.any(dim=-1).nonzero(as_tuple=True)[0]
                if not len(active):
                    continue
                values, valid = target[active], mask[active]
                if values.shape[1] != len(robot.joint_names):
                    raise ValueError('State-setting joint width must match the robot')
                if stream.action_type is ActionType.QPOS:
                    limits = robot.get_joint_limits(active)
                    if bool((valid & ((values < limits[..., 0]) | (values > limits[..., 1]))).any()):
                        raise ValueError('State-setting joint positions exceed limits')
                    robot.set_qpos(values, active, mask=valid)
                else:
                    robot.set_qvel(values, active, mask=valid)
            elif stream.action_type is ActionType.TWIST:
                # Legacy embodiments override joint/pose dispatch. The World delivers chassis velocities directly to the controller.
                if group_name != "chassis" or robot.chassis_controller is None:
                    raise ValueError("Planar twist requires a mobile chassis")
                robot.chassis_controller.set_twist(target, mask)
            else:
                robot.apply_group_target(group_name, target, mask, action_type=stream.action_type)
                if group_name == "chassis" and stream.action_type is ActionType.POSE:
                    rows = command.metadata.get("single_step_chassis_envs", ())
                    if rows:
                        controller = robot.chassis_controller
                        indices = torch.as_tensor(rows, device=controller.target.device, dtype=torch.long)
                        controller.single_step_pose[indices] |= mask[:, 0].to(indices.device)[indices]

    @staticmethod
    def _materialize_group(
        stream: ControlGroup,
        selected: tuple[int, ...],
        selected_index: torch.Tensor,
        robot: BaseRobot,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = stream.values
        if values.ndim == 1:
            values = values.unsqueeze(0).expand(len(selected), -1)
        elif values.ndim != 2 or values.shape[0] != len(selected):
            raise ValueError(
                "Action group at one duration step must have shape [D] or [len(envs), D]."
            )
        full = torch.zeros(
            (robot.num_envs, values.shape[-1]), device=values.device, dtype=values.dtype
        )
        full.index_copy_(0, selected_index.to(values.device), values)
        mask = torch.zeros(full.shape, device=values.device, dtype=torch.bool)
        if stream.mask is None:
            selected_mask = torch.ones(values.shape, device=values.device, dtype=torch.bool)
        else:
            selected_mask = stream.mask
            if selected_mask.ndim == 1:
                selected_mask = selected_mask.unsqueeze(0).expand(len(selected), -1)
            if tuple(selected_mask.shape) != tuple(values.shape):
                raise ValueError("Action group mask must match its selected values shape")
        mask.index_copy_(0, selected_index.to(values.device), selected_mask)
        return full, mask

    def apply_interaction(self, interaction: Any) -> bool:
        """Joint targets are dispatched through ActionCommand, not interactions."""
        return False

    def apply_mutations(self, mutations: Any) -> None:
        if tuple(mutations):
            raise NotImplementedError("Robot topology mutations require a Scene rebuild/rebind transaction.")

    def collect(self, env_ids: Any = None) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, robot in self._robots.items():
            result[name] = robot.collect(env_ids)
        return result

    def read_observation(self, key: str, *, env_ids: Any = None) -> Any:
        if key in self._origin_poses:
            values = self._origin_poses[key]
            return values if env_ids is None else values.index_select(0, torch.tensor(env_ids, device=values.device, dtype=torch.long))
        return self._observations.read(key, env_ids=env_ids)

    def _read_embodiment(self, name, env_ids):
        robot = self.get(name)
        count = robot.num_envs if env_ids is None else len(env_ids)
        return encode_label(robot.cfg.embodiment or "unknown", count)

    def _read_env_origin(self, name, env_ids):
        values = self._robots[name]._as_tensor(self.world.scene.env_origins)
        return values if env_ids is None else values[list(env_ids)]

    def _read_link_pose(self, name, link, env_ids):
        robot = self._robots[name]
        native = robot.native
        index = tuple(native.body_names).index(link)
        positions = robot._as_tensor(native.data.body_pos_w)[:, index]
        rotations = robot._as_tensor(native.data.body_quat_w)[:, index]
        origins = robot._as_tensor(self.world.scene.env_origins)
        values = torch.cat((positions - origins, rotations), dim=-1)
        return values if env_ids is None else values[list(env_ids)]

    def _select_robot_values(self, values, env_ids):
        return values if env_ids is None else values.index_select(
            0, torch.as_tensor(env_ids, device=values.device, dtype=torch.long))

    def _read_target_qpos(self, name, env_ids):
        return self._select_robot_values(self._robots[name].storage.target_qpos, env_ids)

    def _read_target_qvel(self, name, env_ids):
        return self._select_robot_values(self._robots[name].storage.target_qvel, env_ids)

    def _read_chassis(self, name, env_ids, value):
        controller = self._robots[name].chassis_controller
        if controller is None:
            raise KeyError(f"Robot {name!r} has no chassis controller")
        return self._select_robot_values(value(controller), env_ids)

    def _read_chassis_pose(self, name, env_ids):
        return self._read_chassis(name, env_ids, lambda controller: controller.pose())

    def _read_chassis_velocity(self, name, env_ids):
        return self._read_chassis(name, env_ids, lambda controller: controller.velocity())

    def _read_chassis_command(self, name, env_ids):
        return self._read_chassis(name, env_ids, lambda controller: controller.command)

    def _read_chassis_target_pose(self, name, env_ids):
        return self._read_chassis(name, env_ids, lambda controller: controller.target)

    def close(self) -> None:
        if self._closed:
            return
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            resources.forget_instance_binding("robot")
        errors: list[BaseException] = []
        for robot in tuple(self._robots.values()):
            try:
                robot.close()
            except BaseException as exc:
                errors.append(exc)
            robot._owner = None
        self._robots.clear()
        self._configs.clear()
        self._origin_poses.clear()
        self._initialized = False
        self.world = None
        self._closed = True
        if errors:
            raise BaseExceptionGroup("RobotManager close failed", errors)


__all__ = ["RobotManager"]
