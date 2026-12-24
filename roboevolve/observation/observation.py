"""Lazy, permission-aware observation views."""

from __future__ import annotations

from copy import deepcopy, copy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Protocol

import torch
from roboevolve.observation.utils.values import select_observation, is_packed_points
from roboevolve.utils.pose import Pose


class ObservationSource(Protocol):
    """Owner-local fields, already selected and ordered by ``env_ids``."""

    def available_keys(self) -> tuple[str, ...]: ...
    def prepare_observations(self, keys: tuple[str, ...]) -> None: ...
    def read_observation(self, key: str, *, env_ids: tuple[int, ...] | None = None) -> Any: ...


class PerceptionRoute(Protocol):
    input_keys: tuple[str, ...]
    tool_ref: Callable[..., Any]


class PerceptionRouter(Protocol):
    """Optional application-supplied routes; no default plugin is imported."""
    @property
    def world_ids(self) -> tuple[str, ...]: ...
    def route_for(self, key: str) -> PerceptionRoute | None: ...
    def register_remote_world(self, *, world_id: str, env_nums: int): ...
    def initialize_world(self, *, world_id: str, env_nums: int) -> None: ...
    def request(self, observation_view, output_key, *, world_id, env_ids=None, frame=None): ...


class ObservationAccessError(KeyError, PermissionError):
    """A field is unavailable or outside the caller's permission set."""


@dataclass(frozen=True)
class ObservationFrame:
    """Materialized flat batch; rows follow world registration then env order."""

    data: Mapping[str, Any]
    world_id: str | None = None
    physics_step_id: int = 0
    simulation_time: float = 0.0
    data_timestamp: float = 0.0
    topology_generation: int = 0
    resource_generation: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _keys(value: Iterable[str] | str | None) -> frozenset[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = (value,)
    result = frozenset(value)
    return result


class ObservationView:
    def __init__(self, observation: "Observation", allowed_keys: Iterable[str] | None, *, admin: bool = False) -> None:
        self._observation = observation
        self._allowed_keys = _keys(allowed_keys)
        self._admin = admin

    @property
    def data(self) -> Mapping[str, Any]:
        return self.read()

    @property
    def frame(self) -> ObservationFrame | None:
        return self._observation.frame

    def read(self, key: str | Iterable[str] | None = None, world_ids: Any = None, env_ids: Any = None,
             *, target_device: Any = None) -> Any:
        if key is None:
            key = tuple(self._allowed_keys or ())
        requested = (key,) if isinstance(key, str) else tuple(key)
        if not self._admin and self._allowed_keys is not None:
            denied = set(requested) - self._allowed_keys
            if denied:
                raise ObservationAccessError(f"Fields are not allowed: {sorted(denied)!r}")
        return self._observation.read(requested[0] if isinstance(key, str) else requested, world_ids, env_ids,
                                      target_device=target_device)

    def submit_camera_shards(self, keys, *, env_ids=None):
        """Submit only the native camera channels exposed by this view."""
        names = (keys,) if isinstance(keys, str) else tuple(keys)
        if not self._admin and self._allowed_keys is not None:
            denied = set(names) - self._allowed_keys
            if denied:
                raise ObservationAccessError(f"Fields are not allowed: {sorted(denied)!r}")
        return self._observation.submit_camera_shards(names, env_ids=env_ids)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.read(key)
        except (KeyError, PermissionError):
            return default


class Observation:
    """A lazy view over registered world sources.

    The object stores providers and borrowed values.  It does not clone values
    on read; ``snapshot`` is the explicit ownership boundary.
    """

    def __init__(
        self,
        data: Mapping[str, Any] | None = None,
        batch_size: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        allowed_keys: Iterable[str] | None = None,
        allowlist: Iterable[str] | None = None,
        providers: Mapping[str, Callable[..., Any]] | None = None,
        world_id: str = "world",
        admin: bool = False,
        actor: Any = None,
        robot: Any = None,
        sensor: Any = None,
        manager: Any = None,
        world_ids: Iterable[str] | None = None,
    ) -> None:
        del actor, robot, sensor
        self._data = dict(data or {})
        self.batch_size = batch_size
        self._metadata = dict(metadata or {})
        self._allowed_keys = _keys(allowed_keys if allowed_keys is not None else allowlist)
        self._providers = dict(providers or {})
        self._world_id = world_id
        self._world_ids = tuple(world_ids) if world_ids is not None else None
        self._admin = admin
        self._manager = manager
        self._frame: ObservationFrame | None = None

    @property
    def data(self) -> Mapping[str, Any]:
        return self.read()

    @property
    def frame(self) -> ObservationFrame | None:
        return self._frame

    @property
    def metadata(self) -> Mapping[str, Any]:
        return self._metadata

    def with_metadata(self, metadata: Mapping[str, Any]) -> "Observation":
        """Share fields and permissions; specialize only response metadata.

        Used for per-command results inside one synchronous Runtime batch.
        This is not a snapshot and does not copy Tensor storage.
        """
        result = copy(self)
        result._metadata = {**self._metadata, **metadata}
        result._frame = None
        return result

    def register(self, name: str, provider: Callable[..., Any]) -> None:
        self._providers[name] = provider
        self._data.pop(name, None)

    def update(self, data: Mapping[str, Any], *, metadata: Mapping[str, Any] | None = None) -> None:
        self._data.update(data)
        if metadata:
            self._metadata.update(metadata)
        self._frame = None

    def read(self, key: str | Iterable[str] | None = None, world_ids: Any = None, env_ids: Any = None,
             *, target_device: Any = None) -> Any:
        if key is None:
            if self._manager is not None:
                keys = self._manager.available_keys(world_ids=world_ids, allowed_keys=self._allowed_keys)
            else:
                keys = tuple(self._data) or tuple(self._providers)
            return self.read_many(keys, world_ids=world_ids, env_ids=env_ids, target_device=target_device)
        if isinstance(key, str):
            if not self._admin and self._allowed_keys is not None and key not in self._allowed_keys:
                if self._manager is None or not self._manager.can_resolve(key, self._allowed_keys):
                    raise ObservationAccessError(key)
            if self._manager is not None:
                return self._manager.read(key, world_ids=world_ids, env_ids=env_ids, observation=self,
                                          target_device=target_device)
            if key in self._data:
                value = self._data[key]
            else:
                provider = self._providers.get(key)
                if provider is None:
                    raise ObservationAccessError(key)
                value = provider()
                self._data[key] = value
            selected = self._select(value, env_ids)
            if target_device is not None:
                selected = ((Pose(selected[0][:].to(target_device)), selected[1].to(target_device))
                            if is_packed_points(selected) else selected.to(target_device))
            return selected
        return self.read_many(tuple(key), world_ids=world_ids, env_ids=env_ids, target_device=target_device)

    def read_many(self, keys: Iterable[str], world_ids: Any = None, env_ids: Any = None,
                  *, target_device: Any = None) -> Mapping[str, Any]:
        """Read several fields through one manager/transport batch."""
        names = tuple(keys)
        if self._manager is not None:
            if not self._admin and self._allowed_keys is not None:
                for name in names:
                    if name not in self._allowed_keys and not self._manager.can_resolve(name, self._allowed_keys):
                        raise ObservationAccessError(name)
            return self._manager.read_many(names, world_ids=world_ids, env_ids=env_ids,
                                           observation=self, target_device=target_device)
        return {name: self.read(name, world_ids, env_ids, target_device=target_device) for name in names}

    def submit_camera_shards(self, keys, *, env_ids=None):
        """Return a Future mapping resident environment tuples to device-local image fields."""
        if self._manager is None:
            raise RuntimeError("Camera shards require an Observation bound to a local World")
        names = (keys,) if isinstance(keys, str) else tuple(dict.fromkeys(keys))
        if not self._admin and self._allowed_keys is not None:
            denied = set(names) - self._allowed_keys
            if denied:
                raise ObservationAccessError(f"Fields are not allowed: {sorted(denied)!r}")
        return self._manager.submit_camera_shards(names, world_ids=self._world_ids, env_ids=env_ids)

    @staticmethod
    def _select(value: Any, env_ids: Any) -> Any:
        return select_observation(value, env_ids)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.read(key)
        except (KeyError, PermissionError):
            return default

    def read_actor(self, name: str | None = None) -> Any:
        return self.read(f"actor/{name}" if name else "actor")

    def read_robot(self, name: str | None = None) -> Any:
        return self.read(f"robot/{name}" if name else "robot")

    def read_sensor(self, name: str | None = None) -> Any:
        return self.read(f"sensor/{name}" if name else "sensor")

    def admin_view(self) -> ObservationView:
        return ObservationView(self, None, admin=True)

    def view(self, allowed_keys: Iterable[str] | None = None) -> ObservationView:
        return ObservationView(self, self._allowed_keys if allowed_keys is None else allowed_keys)

    def is_estimated(self, key: str, world_ids: Any = None, env_ids: Any = None) -> Any:
        if self._manager is None:
            return False
        return self._manager.is_estimated(key, world_ids=self._world_ids if world_ids is None else world_ids, env_ids=env_ids)

    def provenance(self, key: str, world_ids: Any = None, env_ids: Any = None) -> Any:
        if self._manager is None:
            return {"estimated": False}
        return self._manager.provenance(key, world_ids=self._world_ids if world_ids is None else world_ids, env_ids=env_ids)

    def sample(self, *, physics_step_id: int, simulation_time: float, topology_generation: int = 0,
               resource_generation: int = 0, names: Iterable[str] | None = None,
               data_timestamp: float | None = None) -> ObservationFrame:
        values = self.read(tuple(names) if names is not None else None)
        self._frame = ObservationFrame(dict(values), self._world_id, physics_step_id, simulation_time,
                                        simulation_time if data_timestamp is None else data_timestamp,
                                        topology_generation, resource_generation, dict(self._metadata))
        return self._frame

    def snapshot(self, *, copy_values: bool = True) -> ObservationFrame:
        if self._manager is not None:
            return self._manager.snapshot_observation(self, copy_values=copy_values)
        values = self.read()
        if copy_values:
            values = {key: _copy(value) for key, value in values.items()}
        self._frame = ObservationFrame(values, self._world_id, metadata=dict(self._metadata))
        return self._frame

    def clear(self) -> None:
        self._data.clear()
        self._frame = None


def _copy(value: Any) -> Any:
    if is_packed_points(value):
        points, starts = value
        return Pose(points[:].detach().clone()), starts.detach().clone()
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return deepcopy(value)


__all__ = ["Observation", "ObservationAccessError", "ObservationFrame", "ObservationView", "ObservationSource"]
