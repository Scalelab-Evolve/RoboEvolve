"""Robot configuration and runtime Articulation facade."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import torch

from roboevolve.interface.action import ActionType
from roboevolve.utils.indexing import as_tensor, resolve_prim_paths


@dataclass
class PlannerCfg:
    """Planner metadata.  PluginManager owns the live planner instance."""

    name: str
    options: Mapping[str, Any] = field(default_factory=dict)

    @property
    def tool_frame(self) -> str | None:
        """Optional planner frame without extending subclass constructor fields."""
        return None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("PlannerCfg.name must be non-empty")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "options", dict(self.options))

    def backend_config(self) -> dict[str, Any]:
        return {"options": dict(self.options)}


@dataclass
class ControlGroupCfg:
    name: str
    joint_names: tuple[str, ...]
    planner: PlannerCfg | None = None
    tool_frame: str | None = None
    action_group: str = "joint"
    action_type: ActionType = ActionType.QPOS

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("control group name must be non-empty")
        names = tuple(str(value) for value in self.joint_names)
        if (not names and self.action_type not in (ActionType.POSE, ActionType.TWIST)) or any(not value.strip() for value in names) or len(set(names)) != len(names):
            raise ValueError("control group joint_names must be non-empty and unique")
        if self.planner is not None and not isinstance(self.planner, PlannerCfg):
            raise TypeError("planner must be a PlannerCfg or None")
        planner_frame = None if self.planner is None else self.planner.tool_frame
        if planner_frame is not None and self.tool_frame is not None and str(planner_frame) != str(self.tool_frame):
            raise ValueError("control-group tool_frame must match planner cfg tool_frame")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "tool_frame", None if self.tool_frame is None else str(self.tool_frame).strip())
        object.__setattr__(self, "action_group", str(self.action_group).strip())
        try:
            object.__setattr__(self, "action_type", ActionType(self.action_type))
        except (TypeError, ValueError) as exc:
            raise ValueError("control-group action_type must be qpos, qvel, pose, or twist") from exc
        if self.action_type is ActionType.TWIST and self.action_group != "chassis":
            raise ValueError("TWIST requires the chassis action group")


@dataclass
class BaseRobotCfg:
    """Static robot declaration; batch size is supplied at bind time."""

    name: str
    joint_names: tuple[str, ...]
    asset_path: Path | None = None
    source_prim_path: str | None = None
    ref_or_path: Any = None
    prim_path: str | None = None
    articulation_root_prim_path: str | None = None
    # Scene integration fields; they describe construction, not a live handle.
    robot_type: Any = None
    native_cfg: Any = None
    pose: Any = None
    configure_prim: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    control_groups: tuple[ControlGroupCfg, ...] = ()
    actuator_cfg: Mapping[str, Any] = field(default_factory=dict)
    # Values are native Isaac Lab SensorBaseCfg objects, keyed by sensor name.
    sensor_cfgs: Mapping[str, Any] = field(default_factory=dict)
    # EE link -> T_tcp_ee, independent of planner/IK configuration.
    tcp2ee: Mapping[str, Any] = field(default_factory=dict)

    @property
    def embodiment(self) -> str | None:
        """Stable model ID, independent of the instance name and asset location."""
        model = self.metadata.get("embodiment")
        if model is None and self.asset_path:
            # Resolve after dataclasses.replace(), e.g. a mobile variant of a fixed arm.
            parents = Path(self.asset_path).parents
            model = next((p.name for p in parents if p.parent.name == "embodiments"), None)
        return model if isinstance(model, str) and re.fullmatch(r"[\w-][\w.+-]*", model) else None

    def describe(self) -> dict[str, Any]:
        """Export static control metadata without native configs or runtime handles."""
        groups = []
        for group in self.control_groups:
            planner = group.planner
            if planner is None:
                continue
            settings = planner.backend_config()
            groups.append({**deepcopy(settings), "name": group.name,
                           "joint_names": group.joint_names, "planner": planner.name,
                           "tool_frame": group.tool_frame})
        arms = deepcopy(dict(self.metadata.get("manipulation", {})))
        for arm in arms.values():
            if arm["ee_link"] in self.tcp2ee:
                arm["tcp2ee"] = deepcopy(self.tcp2ee[arm["ee_link"]])
        return {"name": self.name, "embodiment": self.embodiment, "joint_names": self.joint_names,
                "tcp2ee": deepcopy(dict(self.tcp2ee)), "arms": arms,
                "control_groups": tuple(groups), "mobile_base": deepcopy(self.metadata.get("mobile_base"))}

    @property
    def sensors(self) -> Mapping[str, Any]:
        return self.sensor_cfgs

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Robot name must be non-empty")
        names = tuple(str(value) for value in self.joint_names)
        if not names or any(not value.strip() for value in names) or len(set(names)) != len(names):
            raise ValueError("joint_names must contain distinct non-empty names")
        groups = tuple(self.control_groups)
        if any(not isinstance(group, ControlGroupCfg) for group in groups):
            raise TypeError("control_groups must contain ControlGroupCfg values")
        if len({group.name for group in groups}) != len(groups):
            raise ValueError("control group names must be unique")
        known = set(names)
        for group in groups:
            missing = [name for name in group.joint_names if name not in known]
            if missing:
                raise ValueError(f"control group {group.name!r} contains unknown joints: {missing}")
        transforms = {}
        for link, value in self.tcp2ee.items():
            matrix = torch.as_tensor(value, dtype=torch.float64)
            if (not isinstance(link, str) or not link or matrix.shape != (4, 4)
                    or not torch.isfinite(matrix).all()
                    or not torch.allclose(matrix[3], torch.tensor([0., 0., 0., 1.], dtype=matrix.dtype), atol=1e-6, rtol=0)
                    or not torch.allclose(matrix[:3, :3].T @ matrix[:3, :3], torch.eye(3, dtype=matrix.dtype), atol=1e-5, rtol=0)
                    or not torch.isclose(torch.linalg.det(matrix[:3, :3]), matrix.new_tensor(1.), atol=1e-5, rtol=0)):
                raise ValueError("tcp2ee must map EE link names to rigid homogeneous [4,4] transforms")
            transforms[link] = tuple(tuple(row) for row in matrix.tolist())
        object.__setattr__(self, "tcp2ee", transforms)
        sensors = dict(self.sensor_cfgs)
        if any(not isinstance(key, str) or not key.strip() for key in sensors):
            raise ValueError("sensor_cfgs keys must be non-empty strings")
        for sensor_name, sensor_cfg in sensors.items():
            path = sensor_cfg.prim_path
            if path is not None and (str(path).startswith("/") or "{ENV_REGEX_NS}" in str(path)):
                raise ValueError(
                    f"sensor {sensor_name!r} prim_path must be relative to the robot prim_path"
                )
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "control_groups", groups)
        object.__setattr__(self, "actuator_cfg", dict(self.actuator_cfg))
        object.__setattr__(self, "sensor_cfgs", sensors)
        object.__setattr__(self, "metadata", dict(self.metadata))
@dataclass
class RobotStorage:
    joint_ids: torch.Tensor
    group_ids: dict[str, torch.Tensor]
    target_all: torch.Tensor
    target_qpos: torch.Tensor
    target_valid: torch.Tensor
    target_all_qvel: torch.Tensor
    target_qvel: torch.Tensor
    target_qvel_valid: torch.Tensor
    last_control: torch.Tensor | None = None


class BaseRobot(ABC):
    """World-local read/write facade over a batched native Articulation."""

    CFG_CLASS = BaseRobotCfg

    def __init__(self, cfg: BaseRobotCfg, prim: Any = None, *, prim_paths: Any = None) -> None:
        self.cfg = cfg
        self._prim = prim
        self._prim_paths = self._normalize_paths(prim_paths)
        self._storage: RobotStorage | None = None
        self._owner = None
        self.chassis_controller = None
        self._state = "created"

    @staticmethod
    def _normalize_paths(value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, (str, Path)):
            return (str(value),)
        return tuple(str(item) for item in value)

    @property
    def name(self) -> str:
        return self.cfg.name

    @property
    def num_envs(self) -> int:
        if self._storage is None:
            raise RuntimeError("Robot buffers are not initialized")
        return int(self._storage.target_all.shape[0])

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self.cfg.joint_names

    @property
    def prim(self) -> Any:
        return self._prim

    @property
    def native(self) -> Any:
        return self._prim

    @property
    def prim_paths(self) -> tuple[str, ...]:
        return self._prim_paths

    @property
    def prim_path(self) -> str:
        return self.cfg.prim_path or f"{{ENV_REGEX_NS}}/{self.name}"

    @property
    def storage(self) -> RobotStorage:
        if self._storage is None:
            raise RuntimeError(f"Robot {self.name!r} is not initialized")
        return self._storage

    @property
    def joint_ids(self) -> torch.Tensor:
        """Native articulation indices for the configured robot joints."""
        return self.storage.joint_ids

    @property
    def group_joint_ids(self) -> Mapping[str, torch.Tensor]:
        """Native articulation indices keyed by configured control group."""
        return self.storage.group_ids

    @property
    def data(self) -> Any:
        self._require_ready()
        return self._prim.data

    @staticmethod
    def add_reference_to_stage(usd_path: str | Path, prim_path: str, *, stage: Any = None) -> Any:
        """Author one USD reference using Isaac Lab 3's stage API."""
        from isaaclab.sim.utils.prims import add_usd_reference

        return add_usd_reference(
            usd_path=str(usd_path), prim_path=str(prim_path), stage=stage
        )

    def spawn(
        self,
        prim_path: str,
        *,
        translation: tuple[float, float, float] | None = None,
        orientation: tuple[float, float, float, float] | None = None,
        stage: Any = None,
    ) -> Any:
        """Create env-0 and return its root prim only."""
        if self.cfg.asset_path is None:
            raise ValueError(f"Robot {self.name!r} has no asset_path")
        prim = self.add_reference_to_stage(usd_path=self.cfg.asset_path, prim_path=prim_path, stage=stage)
        if translation is not None or orientation is not None:
            from isaaclab import sim as sim_utils
            sim_utils.standardize_xform_ops(prim, translation=translation, orientation=orientation)
        return prim

    _as_tensor = staticmethod(as_tensor)

    def _require_ready(self) -> None:
        if self._state != "ready" or self._prim is None or self._storage is None:
            raise RuntimeError(f"Robot {self.name!r} is not initialized")

    def _native_names(self) -> tuple[str, ...]:
        return tuple(self._prim.joint_names)

    def _resolve_ids(self, names: Sequence[str]) -> tuple[int, ...]:
        positions = {name: index for index, name in enumerate(self._native_names())}
        missing = [name for name in names if name not in positions]
        if missing:
            raise KeyError(f"Native articulation is missing joints: {missing}")
        return tuple(positions[name] for name in names)

    def _allocate_storage(self, num_envs: int | None = None) -> None:
        if self._prim is None:
            raise RuntimeError("Cannot allocate RobotStorage without native articulation")
        value = self._as_tensor(self._prim.data.joint_pos)
        if value.ndim != 2:
            raise ValueError("Native joint_pos must have shape [env, joint]")
        if num_envs is not None and int(num_envs) != int(value.shape[0]):
            raise ValueError("num_envs does not match native articulation batch")
        names = self._native_names()
        if value.shape[1] != len(names):
            raise ValueError("Native joint_pos does not match joint_names")
        joint_ids = torch.as_tensor(self._resolve_ids(self.joint_names), device=value.device, dtype=torch.long)
        group_ids = {
            group.name: torch.as_tensor(self._resolve_ids(group.joint_names), device=value.device, dtype=torch.long)
            for group in self.cfg.control_groups
        }
        target_all = value.clone()
        target_qpos = target_all.index_select(1, joint_ids).clone()
        velocity = self._as_tensor(self._prim.data.joint_vel)
        if velocity.shape != value.shape or velocity.device != value.device:
            raise ValueError("Native joint_vel must match joint_pos shape and device")
        target_all_qvel = velocity.clone()
        target_qvel = target_all_qvel.index_select(1, joint_ids).clone()
        self._storage = RobotStorage(
            joint_ids=joint_ids,
            group_ids=group_ids,
            target_all=target_all,
            target_qpos=target_qpos,
            target_valid=torch.ones_like(target_qpos, dtype=torch.bool),
            target_all_qvel=target_all_qvel,
            target_qvel=target_qvel,
            target_qvel_valid=torch.ones_like(target_qvel, dtype=torch.bool),
        )

    def initialize(self, sim: Any, scene: Any, *, num_envs: int | None = None) -> None:
        del sim
        if self._prim is None and scene is not None:
            from roboevolve.utils.indexing import find_scene_component
            self._prim = find_scene_component(scene, self.name, ("articulations", "_articulations"))
        if self._prim is None:
            raise RuntimeError(f"Robot {self.name!r} requires a Scene articulation")
        self._allocate_storage(num_envs)
        if not self._prim_paths:
            self._prim_paths = resolve_prim_paths(
                None, self.cfg.prim_path or self._prim.cfg.prim_path, self.num_envs)
        self._state = "ready"

    def bind_articulation(self, articulation: Any, *, prim_paths: Any = None, num_envs: int | None = None) -> None:
        self._prim = articulation
        if prim_paths is not None:
            self._prim_paths = self._normalize_paths(prim_paths)
        self._allocate_storage(num_envs)
        self._state = "ready"

    @staticmethod
    def _env_ids(env_ids: Any, count: int, device: torch.device) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(count, device=device, dtype=torch.long)
        ids = env_ids.to(device=device, dtype=torch.long) if isinstance(env_ids, torch.Tensor) else torch.as_tensor(tuple(env_ids), device=device, dtype=torch.long)
        if ids.ndim != 1 or ids.numel() == 0 or bool((ids < 0).any()) or bool((ids >= count).any()):
            raise ValueError("env_ids must be a non-empty one-dimensional batch selection")
        return ids

    def _joint_field(self, name: str) -> torch.Tensor:
        self._require_ready()
        value = getattr(self._prim.data, name)
        tensor = self._as_tensor(value)
        return tensor

    @staticmethod
    def _mask(mask: torch.Tensor | None, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
        if mask is None:
            return torch.ones(shape, device=device, dtype=torch.bool)
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise TypeError("mask must be a torch.bool Tensor")
        value = mask.to(device=device)
        if value.ndim == 0:
            return value.expand(shape)
        if tuple(value.shape) == shape:
            return value
        if value.ndim == 1 and value.shape[0] == shape[0]:
            return value[:, None].expand(shape)
        raise ValueError("mask must be scalar, [env], or [env, joint]")

    def get_qpos(self, env_ids: Any = None) -> torch.Tensor:
        value = self._joint_field("joint_pos")
        ids = self._env_ids(env_ids, value.shape[0], value.device)
        return value.index_select(0, ids).index_select(1, self.storage.joint_ids)

    def get_qvel(self, env_ids: Any = None) -> torch.Tensor:
        value = self._joint_field("joint_vel")
        ids = self._env_ids(env_ids, value.shape[0], value.device)
        return value.index_select(0, ids).index_select(1, self.storage.joint_ids)

    def _state_values(self, value: Any, ids: torch.Tensor, *, label: str) -> torch.Tensor:
        current = self._joint_field("joint_pos")
        result = torch.as_tensor(value, device=current.device, dtype=current.dtype)
        width = int(self.storage.joint_ids.numel())
        if result.shape == (width,):
            result = result.expand(ids.numel(), -1)
        if tuple(result.shape) != (ids.numel(), width) or not torch.isfinite(result).all():
            raise ValueError(f"{label} requires finite [joint] or [selected_env, joint] values")
        return result

    def set_qvel(self, qvel: Any, env_ids: Any = None, *, mask: torch.Tensor | None = None) -> None:
        """Write controlled-joint velocity state and synchronize its target."""
        current = self._joint_field("joint_vel")
        ids = self._env_ids(env_ids, current.shape[0], current.device)
        velocity = self._state_values(qvel, ids, label="qvel")
        valid = self._mask(mask, tuple(velocity.shape), current.device)
        velocity = torch.where(valid, velocity, self.get_qvel(ids))
        self._prim.write_joint_velocity_to_sim_index(
            velocity=velocity, joint_ids=self.storage.joint_ids, env_ids=ids)
        self._write_target("qvel", ids, self.storage.joint_ids, velocity, valid)

    def set_qpos(self, qpos: Any, env_ids: Any = None, *, velocity: Any = None,
                 mask: torch.Tensor | None = None) -> None:
        """Write controlled-joint position state, preserving velocity by default."""
        current = self._joint_field("joint_pos")
        ids = self._env_ids(env_ids, current.shape[0], current.device)
        position = self._state_values(qpos, ids, label="qpos")
        velocity_value = None if velocity is None else self._state_values(velocity, ids, label="qvel")
        valid = self._mask(mask, tuple(position.shape), current.device)
        position = torch.where(valid, position, self.get_qpos(ids))
        if velocity_value is not None:
            velocity_value = torch.where(valid, velocity_value, self.get_qvel(ids))
        self._prim.write_joint_position_to_sim_index(
            position=position, joint_ids=self.storage.joint_ids, env_ids=ids)
        if velocity_value is not None:
            self._prim.write_joint_velocity_to_sim_index(
                velocity=velocity_value, joint_ids=self.storage.joint_ids, env_ids=ids)
        # Synchronize the position command so the next scene write cannot pull
        # the robot back toward a stale pre-teleport target.
        self._write_target("qpos", ids, self.storage.joint_ids, position, valid)
        if velocity_value is not None:
            self._write_target("qvel", ids, self.storage.joint_ids, velocity_value, valid)

    def _write_target(self, kind: str, ids: torch.Tensor, joint_ids: torch.Tensor,
                      target: torch.Tensor, mask: torch.Tensor | None) -> None:
        if kind == "qpos":
            field, all_name, control_name, valid_name = (
                "joint_pos", "target_all", "target_qpos", "target_valid")
            setter_name = "set_position_index"
        elif kind == "qvel":
            field, all_name, control_name, valid_name = (
                "joint_vel", "target_all_qvel", "target_qvel", "target_qvel_valid")
            setter_name = "set_velocity_index"
        else:
            raise ValueError(f"Unsupported joint target kind: {kind!r}")
        current = self._joint_field(field)
        single_target = target.ndim == 1
        if target.ndim == 1:
            target = target.unsqueeze(0).expand(ids.numel(), -1)
        target = target.to(device=current.device, dtype=current.dtype)
        width = int(joint_ids.numel())
        if tuple(target.shape) != (ids.numel(), width):
            raise ValueError(f"target must have shape [{ids.numel()}, {width}]")
        if not torch.isfinite(target).all():
            raise ValueError("target must contain finite values")
        if single_target and isinstance(mask, torch.Tensor) and mask.ndim == 1 and mask.shape[0] == width:
            mask = mask.unsqueeze(0).expand(ids.numel(), -1)
        valid = self._mask(mask, tuple(target.shape), current.device)
        storage = self.storage
        all_storage = getattr(storage, all_name)
        previous = all_storage.index_select(0, ids).index_select(1, joint_ids)
        merged = torch.where(valid, target, previous)
        setter = getattr(self._prim.actuators.target_command, setter_name)
        setter(value=merged, joint_ids=joint_ids, env_ids=ids)
        all_targets = all_storage.index_select(0, ids)
        all_targets.index_copy_(1, joint_ids, merged)
        all_storage.index_copy_(0, ids, all_targets)

        # Some embodiment groups (for example chassis wheels) are native joints
        # outside cfg.joint_names.  Cache only the intersection in the public
        # robot control order while retaining every native target in target_all.
        controlled = {name: index for index, name in enumerate(self.joint_names)}
        pairs = [(source, controlled[name]) for source, name in enumerate(self._names_for_ids(joint_ids))
                 if name in controlled]
        if pairs:
            source_ids = torch.tensor(
                [pair[0] for pair in pairs], device=current.device, dtype=torch.long)
            control_ids = torch.tensor(
                [pair[1] for pair in pairs], device=current.device, dtype=torch.long)
            control_storage = getattr(storage, control_name)
            control = control_storage.index_select(0, ids)
            control.index_copy_(1, control_ids, merged.index_select(1, source_ids))
            control_storage.index_copy_(0, ids, control)
            valid_storage = getattr(storage, valid_name)
            valid_control = valid_storage.index_select(0, ids)
            valid_control.index_copy_(1, control_ids, valid.index_select(1, source_ids))
            valid_storage.index_copy_(0, ids, valid_control)
        if kind == "qpos":
            storage.last_control = storage.target_qpos

    def _names_for_ids(self, joint_ids: torch.Tensor) -> tuple[str, ...]:
        native = self._native_names()
        return tuple(native[int(index)] for index in joint_ids.tolist())

    def set_joint_targets(self, qpos: torch.Tensor, valid_mask: torch.Tensor | None = None, *, env_ids: Any = None) -> None:
        """Compatibility entry point for controlled-joint position targets."""
        self._require_ready()
        current = self._joint_field("joint_pos")
        ids = self._env_ids(env_ids, current.shape[0], current.device)
        self._write_target("qpos", ids, self.storage.joint_ids, qpos, valid_mask)

    def set_target_qpos(self, qpos: torch.Tensor, env_ids: Any = None, *,
                        group: str | None = None, valid_mask: torch.Tensor | None = None) -> None:
        """Set actuator position targets without changing measured joint state."""
        self.apply_group_target(group or "joint", qpos, valid_mask,
                                action_type=ActionType.QPOS, env_ids=env_ids)

    def set_target_qvel(self, qvel: torch.Tensor, env_ids: Any = None, *,
                        group: str | None = None, valid_mask: torch.Tensor | None = None) -> None:
        """Set actuator velocity targets without changing measured joint state."""
        self.apply_group_target(group or "joint", qvel, valid_mask,
                                action_type=ActionType.QVEL, env_ids=env_ids)

    def apply_group_target(
        self,
        group_name: str,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        action_type: ActionType | str = ActionType.QPOS,
        env_ids: Any = None,
    ) -> None:
        kind = ActionType(action_type)
        if kind is ActionType.POSE:
            self.apply_pose_target(group_name, target, mask, env_ids=env_ids)
            return
        if group_name == "joint":
            joint_ids = self.storage.joint_ids
        else:
            try:
                joint_ids = self.storage.group_ids[group_name]
            except KeyError as exc:
                raise KeyError(f"Unknown robot control group {group_name!r}") from exc
        if kind is ActionType.QPOS:
            field, target_kind = "joint_pos", "qpos"
        elif kind is ActionType.QVEL:
            field, target_kind = "joint_vel", "qvel"
        else:
            raise ValueError(f"unsupported action type {kind.value!r}")
        current = self._joint_field(field)
        ids = self._env_ids(env_ids, current.shape[0], current.device)
        self._write_target(target_kind, ids, joint_ids, target, mask)

    def apply_pose_target(self, group_name: str, target: torch.Tensor, mask: torch.Tensor | None = None, *, env_ids: Any = None) -> None:
        raise NotImplementedError(f"Robot {self.name!r} does not implement pose group {group_name!r}")

    def pre_physics_step(self, dt: float) -> None:
        """Optional embodiment control update before the native physics step."""

    def update(self, dt: float = 0.0) -> None:
        """Optional embodiment update after the native scene refresh."""

    def collect(self, env_ids: Any = None) -> dict[str, torch.Tensor]:
        return {"qpos": self.get_qpos(env_ids)}

    def get_control(self) -> torch.Tensor | None:
        return None if self._storage is None else self._storage.last_control

    def get_status(self) -> str:
        return self._state

    @abstractmethod
    def get_joint_limits(self, env_ids: Any = None) -> Any: ...

    @abstractmethod
    def reset(self, env_ids: Any = None) -> None: ...

    def close(self) -> None:
        self._storage = None
        self._prim = None
        self._prim_paths = ()
        self._state = "closed"


@dataclass
class EmbodimentCfg:
    robot_type: type[BaseRobot]
    robot: BaseRobotCfg
    sensors: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.robot_type, type) or not issubclass(self.robot_type, BaseRobot):
            raise TypeError("robot_type must derive from BaseRobot")
        if not isinstance(self.robot, BaseRobotCfg):
            raise TypeError("robot must be a BaseRobotCfg")
        sensors = dict(self.sensors) or dict(self.robot.sensor_cfgs)
        object.__setattr__(self, "sensors", sensors)


__all__ = [
    "BaseRobot", "BaseRobotCfg", "ControlGroupCfg", "EmbodimentCfg", "PlannerCfg",
    "RobotStorage",
]
