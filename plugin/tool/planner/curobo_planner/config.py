"""Robot-owned planner/control-group configuration adapters."""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from roboevolve.scene.robot.base_robot import PlannerCfg


DEFAULT_MOTION_BATCH_SIZE = 4


def _value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass(frozen=True)
class ControlGroupConfig:
    """A planner binding supplied by an embodiment's ``robot.py``.

    The group name is only a routing key.  ActionCommand continues to use the
    core ``joint`` group; PluginManager owns that final conversion.
    """
    name: str
    joint_names: tuple[str, ...]
    planner: str = "curobo_planner"
    tool_frame: str | None = None
    planner_config: str | None = None
    planner_cfg: PlannerCfg | None = None
    options: Mapping[str, Any] | None = None

    @classmethod
    def from_value(cls, value: "ControlGroupConfig | Mapping[str, Any] | Any") -> "ControlGroupConfig":
        from roboevolve.scene.robot.base_robot import PlannerCfg

        if isinstance(value, cls):
            return value
        name = _value(value, "name")
        joints = _value(value, "joint_names")
        if name is None or joints is None:
            raise ValueError("control group requires name and joint_names")
        planner_value = _value(value, "planner", "curobo_planner")
        planner_cfg = _value(value, "planner_cfg")
        if isinstance(planner_value, PlannerCfg):
            planner_cfg = planner_value
            planner_value = planner_value.name
        config = _value(value, "planner_config", _value(value, "config_path"))
        if config is None and planner_cfg is not None:
            config = _value(planner_cfg, "config_path", _value(planner_cfg, "planner_config"))
        options = {**(_value(planner_cfg, "options", {}) or {}), **(_value(value, "options", {}) or {})}
        tool_frame = _value(value, "tool_frame")
        if tool_frame is None and planner_cfg is not None:
            tool_frame = planner_cfg.tool_frame
        return cls(
            str(name), tuple(str(j) for j in joints), str(planner_value),
            None if tool_frame is None else str(tool_frame),
            None if config is None else str(config), planner_cfg, dict(options),
        )

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("control group name must be non-empty")
        if not self.joint_names or any(not j for j in self.joint_names) or len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("control group joint_names must be non-empty and unique")
        if not self.planner.strip():
            raise ValueError("control group planner must be non-empty")
        if self.tool_frame is not None and not self.tool_frame.strip():
            raise ValueError("tool_frame must be non-empty when specified")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "planner", self.planner.strip())
        object.__setattr__(self, "options", dict(self.options or {}))

    @property
    def tool_frames(self):
        return tuple((self.options or {}).get("tool_frames", (self.tool_frame,) if self.tool_frame else ()))

    @property
    def base_link(self):
        return (self.options or {}).get("base_link")

    def backend_config(self) -> dict[str, Any]:
        config = {"options": dict(self.options or {})}
        config.update({"group": self.name, "joint_names": list(self.joint_names), "planner": self.planner})
        if self.planner_cfg is not None:
            native = self.planner_cfg.backend_config()
            config.update(native)
            config["planner"] = self.planner
            config["joint_names"] = list(self.joint_names)
            config["group"] = self.name
        if self.tool_frame is not None:
            config["tool_frame"] = self.tool_frame
        if self.planner_config is not None:
            config["planner_config"] = self.planner_config
        if self.tool_frames:
            config["tool_frames"] = list(self.tool_frames)
        return config

    def fingerprint(self) -> str:
        # Hash serialized backend values, not repr/object identity.
        config_digest = None
        if self.planner_config is not None:
            path = Path(self.planner_config).expanduser()
            try:
                config_digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                config_digest = "missing:" + str(path)
        config = deepcopy(self.backend_config())
        config.pop("group", None)
        value = {"config": config, "planner_config_digest": config_digest}
        return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def groups_from_robot(robot_cfg: Any) -> tuple[ControlGroupConfig, ...]:
    groups = _value(robot_cfg, "control_groups")
    if groups is None:
        raise ValueError("robot configuration must expose control_groups")
    result = tuple(ControlGroupConfig.from_value(group) for group in groups)
    if not result:
        raise ValueError("robot configuration must define at least one control group")
    names = [g.name for g in result]
    if len(names) != len(set(names)):
        raise ValueError("control group names must be unique")
    return result
