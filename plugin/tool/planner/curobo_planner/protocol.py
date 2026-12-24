"""Versioned JSON protocol for cuRobo planning requests and responses."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class CollisionGeometry:
    id: str
    timestamp: int
    resolution: float
    points: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class CollisionWorld(Mapping):
    """Immutable publication shared by candidate rows; only its pose varies."""
    geometry: CollisionGeometry
    pose: tuple[float, ...]

    @classmethod
    def from_value(cls, value):
        if isinstance(value, cls):
            return value
        if set(value) != {'id', 'timestamp', 'resolution', 'points', 'pose'}:
            raise ValueError('collision world requires id, timestamp, points, resolution, pose')
        geometry = CollisionGeometry(str(value['id']), int(value['timestamp']),
            _number(value['resolution'], 'resolution'),
            tuple(_vector(row, 3, 'collision points') for row in value['points']))
        if geometry.resolution <= 0:
            raise ValueError('collision resolution must be positive')
        return cls(geometry, _vector(value['pose'], 7, 'collision pose'))

    def with_pose(self, pose):
        return type(self)(self.geometry, _vector(pose, 7, 'collision pose'))

    @property
    def signature(self):
        return (self.geometry.id, self.geometry.timestamp, self.geometry.resolution, self.pose)

    def __getitem__(self, key):
        if key == 'pose':
            return self.pose
        if key not in ('id', 'timestamp', 'resolution', 'points'):
            raise KeyError(key)
        return getattr(self.geometry, key)

    def __iter__(self):
        return iter(('id', 'timestamp', 'resolution', 'points', 'pose'))

    def __len__(self):
        return 5


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must contain finite numbers")
    return float(value)


def _vector(value: Any, size: int | None, name: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a numeric sequence")
    result = tuple(_number(item, name) for item in value)
    if size is not None and len(result) != size:
        raise ValueError(f"{name} must contain {size} values")
    if not result:
        raise ValueError(f"{name} cannot be empty")
    return result


def _json(value: Any) -> Any:
    """Return a JSON-compatible copy and reject tensors/native objects."""
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("metadata cannot contain non-finite floats")
        return value
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    raise TypeError(f"value of type {type(value).__name__} is not JSON serializable")


@dataclass(frozen=True)
class TargetFrame:
    """One end-frame pose in the planner's configured base frame.

    A joint control group supplies a frame-to-TargetFrame mapping; all
    targets use the same configured base frame.
    """
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    frame: str | None = None

    @classmethod
    def from_value(cls, value: "TargetFrame | Mapping[str, Any] | Sequence[float]") -> "TargetFrame":
        if isinstance(value, cls):
            return value
        # Evolve's core Pose uses [x,y,z,qx,qy,qz,qw].  Convert that typed
        # object explicitly at this boundary; wire arrays remain cuRobo's
        # documented [x,y,z,qw,qx,qy,qz] order.
        if hasattr(value, "p") and hasattr(value, "q"):
            position = value.p
            quaternion_xyzw = value.q
            try:
                position = position.reshape(-1).detach().cpu().tolist()
                quaternion_xyzw = quaternion_xyzw.reshape(-1).detach().cpu().tolist()
            except AttributeError:
                position = list(position)
                quaternion_xyzw = list(quaternion_xyzw)
            if len(position) != 3 or len(quaternion_xyzw) != 4:
                raise ValueError("typed Pose target must contain one pose")
            return cls(tuple(position), (quaternion_xyzw[3], quaternion_xyzw[0], quaternion_xyzw[1], quaternion_xyzw[2]), None)
        if isinstance(value, Mapping):
            position = value.get("position", value.get("translation"))
            quaternion = value.get("quaternion", value.get("orientation"))
            if position is None or quaternion is None:
                raise ValueError("target frame requires position and quaternion")
            frame = value.get("frame", value.get("name"))
            if frame is not None and (not isinstance(frame, str) or not frame.strip()):
                raise ValueError("target frame name must be a non-empty string")
            return cls(_vector(position, 3, "target position"), _vector(quaternion, 4, "target quaternion"), frame)
        values = _vector(value, 7, "target frame")
        return cls(values[:3], values[3:], None)

    def __post_init__(self) -> None:
        position = _vector(self.position, 3, "target position")
        quaternion = _vector(self.quaternion, 4, "target quaternion")
        norm = math.sqrt(sum(v * v for v in quaternion))
        if abs(norm - 1.0) > 1e-3:
            raise ValueError("target quaternion must be a unit quaternion")
        if self.frame is not None and (not isinstance(self.frame, str) or not self.frame.strip()):
            raise ValueError("target frame name must be a non-empty string")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion", quaternion)

    def to_dict(self) -> dict[str, Any]:
        result = {"position": list(self.position), "quaternion": list(self.quaternion)}
        if self.frame is not None:
            result["frame"] = self.frame
        return result


@dataclass(frozen=True)
class Trajectory:
    joint_names: tuple[str, ...]
    positions: tuple[tuple[float, ...], ...]
    velocities: tuple[tuple[float, ...], ...] | None = None
    dt: float = 0.01

    def __post_init__(self) -> None:
        names = tuple(str(name) for name in self.joint_names)
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("trajectory joint_names must be non-empty and unique")
        rows = tuple(tuple(_number(v, "trajectory positions") for v in row) for row in self.positions)
        if not rows or any(len(row) != len(names) for row in rows):
            raise ValueError("trajectory positions must be a non-empty [T,J] matrix")
        velocities = None
        if self.velocities is not None:
            velocities = tuple(tuple(_number(v, "trajectory velocities") for v in row) for row in self.velocities)
            if len(velocities) != len(rows) or any(len(row) != len(names) for row in velocities):
                raise ValueError("trajectory velocities must match positions")
        if not math.isfinite(float(self.dt)) or self.dt <= 0:
            raise ValueError("trajectory dt must be positive")
        object.__setattr__(self, "joint_names", names)
        object.__setattr__(self, "positions", rows)
        object.__setattr__(self, "velocities", velocities)
        object.__setattr__(self, "dt", float(self.dt))

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"joint_names": list(self.joint_names), "positions": [list(r) for r in self.positions], "dt": self.dt}
        if self.velocities is not None:
            result["velocities"] = [list(r) for r in self.velocities]
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Trajectory":
        return cls(tuple(value["joint_names"]), tuple(tuple(r) for r in value["positions"]),
                   None if value.get("velocities") is None else tuple(tuple(r) for r in value["velocities"]), float(value.get("dt", 0.01)))


@dataclass(frozen=True)
class PlanRequest:
    group: str
    qpos: tuple[float, ...]
    target_frame: TargetFrame | Mapping[str, TargetFrame] | None = None
    qpos_joint_names: tuple[str, ...] | None = None
    max_attempts: int = 10
    dt: float = 0.01
    world: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    version: int = PROTOCOL_VERSION
    target_joints: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != PROTOCOL_VERSION:
            raise ValueError("unsupported planner protocol version")
        if not isinstance(self.group, str) or not self.group.strip():
            raise ValueError("plan group must be a non-empty string")
        object.__setattr__(self, "group", self.group.strip())
        object.__setattr__(self, "qpos", _vector(self.qpos, None, "qpos"))
        target = self.target_frame
        if (target is None) == (self.target_joints is None):
            raise ValueError("Specify exactly one of target_frame and target_joints")
        if self.target_joints is not None:
            if self.metadata.get("ik_only") or "cartesian_path" in self.metadata:
                raise ValueError("Joint goals cannot be combined with IK or waypoints")
            object.__setattr__(self, "target_joints", _vector(self.target_joints, None, "target_joints"))
        elif isinstance(target, Mapping) and "position" not in target and "translation" not in target:
            if not target or any(not isinstance(k, str) or not k.strip() for k in target):
                raise ValueError("multi-tool targets require nonempty frame names")
            target = {k: TargetFrame.from_value(v) for k, v in target.items()}
            if any(v.frame not in (None, k) for k, v in target.items()):
                raise ValueError("target frame names must match their mapping keys")
        else:
            target = TargetFrame.from_value(target)
        object.__setattr__(self, "target_frame", target)
        if self.qpos_joint_names is not None:
            names = tuple(str(v) for v in self.qpos_joint_names)
            if len(names) != len(self.qpos) or len(set(names)) != len(names) or any(not n for n in names):
                raise ValueError("qpos_joint_names must align with qpos and be unique")
            object.__setattr__(self, "qpos_joint_names", names)
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if not math.isfinite(float(self.dt)) or self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.world is not None:
            object.__setattr__(self, "world", CollisionWorld.from_value(self.world))
        object.__setattr__(self, "metadata", _json(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        result = {"version": self.version, "group": self.group, "qpos": list(self.qpos),
                  "max_attempts": self.max_attempts, "dt": self.dt, "metadata": dict(self.metadata)}
        if self.target_joints is not None:
            result["target_joints"] = list(self.target_joints)
        else:
            result["target_frame"] = ({k: v.to_dict() for k, v in self.target_frame.items()}
                                      if isinstance(self.target_frame, Mapping) else self.target_frame.to_dict())
        if self.qpos_joint_names is not None:
            result["qpos_joint_names"] = list(self.qpos_joint_names)
        if self.world is not None:
            result["world"] = dict(self.world)
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PlanRequest":
        version = value.get("version", PROTOCOL_VERSION)
        if type(version) is not int or version != PROTOCOL_VERSION:
            raise ValueError(f"unsupported planner protocol version {version!r}")
        attempts = value.get("max_attempts", 10)
        if type(attempts) is not int:
            raise TypeError("max_attempts must be an integer")
        return cls(group=value["group"], qpos=value["qpos"], target_frame=value.get("target_frame"), target_joints=value.get("target_joints"), qpos_joint_names=value.get("qpos_joint_names"), max_attempts=attempts, dt=float(value.get("dt", 0.01)), world=value.get("world"), metadata=value.get("metadata", {}), version=version)

    def targets(self, frames):
        frames = tuple(frames)
        if isinstance(self.target_frame, Mapping):
            if set(self.target_frame) != set(frames):
                raise ValueError("targets must cover every configured tool frame exactly once")
            return self.target_frame
        if len(frames) != 1 or self.target_frame.frame not in (None, frames[0]):
            raise ValueError("single target requires one matching tool frame")
        return {frames[0]: self.target_frame}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> "PlanRequest":
        return cls.from_dict(json.loads(value))


@dataclass(frozen=True)
class PlanResponse:
    success: bool
    status: str
    trajectory: Trajectory | None = None
    error: str | None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    version: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if type(self.success) is not bool or not isinstance(self.status, str) or not self.status:
            raise ValueError("response success/status are required")
        if type(self.version) is not int or self.version != PROTOCOL_VERSION:
            raise ValueError("unsupported planner protocol version")
        if self.success and self.trajectory is None:
            raise ValueError("successful response requires a trajectory")
        if self.trajectory is not None and not self.success:
            raise ValueError("failed response cannot contain a trajectory")
        object.__setattr__(self, "diagnostics", _json(self.diagnostics))

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "success": self.success, "status": self.status, "trajectory": None if self.trajectory is None else self.trajectory.to_dict(), "error": self.error, "diagnostics": dict(self.diagnostics)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PlanResponse":
        success = value["success"]
        if type(success) is not bool:
            raise TypeError("response success must be boolean")
        version = value.get("version", PROTOCOL_VERSION)
        if type(version) is not int:
            raise TypeError("response version must be integer")
        return cls(success, str(value["status"]), None if value.get("trajectory") is None else Trajectory.from_dict(value["trajectory"]), value.get("error"), value.get("diagnostics", {}), version)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_json(cls, value: str) -> "PlanResponse":
        return cls.from_dict(json.loads(value))

# Explicit names for callers that want the cuRobo-specific protocol.
CuroboPlanRequest = PlanRequest
CuroboPlanResponse = PlanResponse
