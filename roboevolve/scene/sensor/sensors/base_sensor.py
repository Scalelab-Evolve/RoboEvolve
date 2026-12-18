"""Sensor declarations and metadata for borrowed, env-first observations.

Scene owns imported resources. CameraSensor and SensorManager schedule image
capture; physics sensors retain their solver's update policy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Mapping, Protocol, runtime_checkable


@dataclass(frozen=True)
class SensorCfg:
    """Runtime and native construction configuration for one sensor."""

    name: str
    update_period: float = 0.0
    requires_render: bool = False
    sensor_type: Any = None
    native_cfg: Any = None
    parent: str | None = None
    prim_path: str | None = None
    configure_prim: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # Optional process-local adapter configuration with bind(native, world=...).
    # InteractiveScene still constructs and updates native_cfg's sensor.
    wrapper: SensorWrapperCfg | None = None

    @property
    def scene_name(self) -> str:
        """Isaac Lab stores a mounted sensor and its parent in one flat namespace."""
        return f"sensor_{self.name}" if self.parent == self.name else self.name

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("SensorCfg.name must be a non-empty string.")
        if isinstance(self.update_period, bool) or not isinstance(
            self.update_period, (int, float)
        ):
            raise TypeError("SensorCfg.update_period must be a finite non-negative number.")
        if not isfinite(float(self.update_period)) or self.update_period < 0:
            raise ValueError("SensorCfg.update_period must be finite and >= 0.")


@dataclass(frozen=True)
class SensorSample:
    """A timestamped borrowed view of one native sensor buffer.

    ``payload`` is intentionally not copied. Isaac Lab owns the buffer and
    callers must consume it before the next refresh, or make an explicit copy.
    The first four fields preserve the original public positional contract.
    """

    payload: Any
    simulation_time: float
    physics_step_id: int
    resource_generation: int = 0
    world_id: str = "world"
    env_ids: tuple[int, ...] | None = None
    data_timestamp: float | None = None
    topology_generation: int = 0
    status: str = "valid"


@runtime_checkable
class BaseSensor(Protocol):
    """Sensor adapter with an explicit environment count and borrowed data."""

    cfg: Any
    num_instances: int

    @property
    def data(self) -> Any:
        ...


class SensorWrapper(Protocol):
    cfg: Any
    num_instances: int

    @property
    def data(self) -> Any: ...

    def invalidate(self) -> None: ...

    def close(self) -> None: ...


class SensorWrapperCfg(Protocol):
    """Complete lifecycle contract for a process-local native sensor wrapper."""

    @property
    def output_fields(self) -> tuple[str, ...]: ...

    def prepare_native_cfg(self, native_cfg: Any, *, world: Any = None) -> Any: ...

    def bind(self, native: BaseSensor, *, world: Any = None) -> SensorWrapper: ...


__all__ = ["BaseSensor", "SensorCfg", "SensorSample", "SensorWrapper", "SensorWrapperCfg"]
