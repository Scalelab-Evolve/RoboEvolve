"""World identity, selection and dispatch shared by control-plane managers."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import inspect
from typing import Any

from roboevolve.utils.indexing import select_env_ids


@dataclass(frozen=True)
class WorldRegistration:
    world_id: str
    world: Any
    components: Any
    env_nums: int


@dataclass(frozen=True)
class WorldView:
    """Validated selection of environments belonging to one registered world."""

    registration: WorldRegistration
    env_ids: tuple[int, ...]

    @property
    def world_id(self) -> str:
        return self.registration.world_id

    @property
    def world(self) -> Any:
        return self.registration.world

    @property
    def components(self) -> Any:
        return self.registration.components

    @property
    def env_nums(self) -> int:
        return self.registration.env_nums

    @property
    def addresses(self) -> tuple[tuple[str, int], ...]:
        return tuple((self.world_id, env_id) for env_id in self.env_ids)


@dataclass(frozen=True)
class WorldSelection:
    """Normalized, aligned selection used by every cross-world operation."""

    world_ids: tuple[str, ...]
    env_ids: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if len(self.world_ids) != len(self.env_ids):
            raise ValueError("world_ids and env_ids must have the same length.")
        if len(set(self.world_ids)) != len(self.world_ids):
            raise ValueError("world_ids must be unique within a WorldSelection.")

    def __iter__(self):
        return iter(zip(self.world_ids, self.env_ids))

    def for_world(self, world_id: str) -> tuple[int, ...]:
        try:
            return self.env_ids[self.world_ids.index(world_id)]
        except ValueError as exc:
            raise KeyError(world_id) from exc


@dataclass(frozen=True)
class WorldBatchResult:
    """Result of a synchronized batch dispatch."""

    values: dict[str, Any]
    errors: dict[str, BaseException]

    @property
    def succeeded(self) -> tuple[str, ...]:
        return tuple(self.values)

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(self.errors)

    def raise_if_failed(self) -> "WorldBatchResult":
        if self.errors:
            details = ", ".join(f"{world_id}: {error!r}" for world_id, error in self.errors.items())
            raise RuntimeError(f"World batch failed: {details}") from next(iter(self.errors.values()))
        return self


class WorldRegistry:
    """A manager-owned registry; unregistering never closes the world itself."""

    def __init__(self) -> None:
        self._worlds: dict[str, WorldRegistration] = {}

    @property
    def world_ids(self) -> tuple[str, ...]:
        return tuple(self._worlds)

    def register_world(
        self, *, world_id: str, world: Any, components: Any, env_nums: int
    ) -> WorldRegistration:
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("world_id must be a non-empty string.")
        if world_id != world_id.strip():
            raise ValueError("world_id must not contain leading or trailing whitespace.")
        if isinstance(env_nums, bool) or not isinstance(env_nums, int) or env_nums < 1:
            raise ValueError("env_nums must be an integer >= 1.")
        if world_id in self._worlds:
            raise ValueError(f"World {world_id!r} is already registered.")
        registration = WorldRegistration(world_id, world, components, env_nums)
        self._worlds[world_id] = registration
        return registration

    def register_remote_world(self, *, world_id: str, env_nums: int) -> WorldRegistration:
        """Register a World identity without accepting native process objects."""
        return self.register_world(
            world_id=world_id,
            world=None,
            components=None,
            env_nums=env_nums,
        )

    def unregister_world(self, world_id: str) -> WorldRegistration:
        """Remove this manager's binding without affecting other worlds."""
        return self._worlds.pop(world_id)

    def get_world(self, world_id: str) -> WorldRegistration:
        return self._worlds[world_id]

    def view(
        self, world_id: str, env_ids: int | slice | Iterable[int] | None = None
    ) -> WorldView:
        registration = self.get_world(world_id)
        selected = select_env_ids(env_ids, registration.env_nums)
        return WorldView(registration, selected)

    def select(
        self,
        world_ids: str | Iterable[str] | WorldSelection | None = None,
        env_ids: Any = None,
    ) -> WorldSelection:
        """Normalize world/env addressing once at the public boundary."""
        if isinstance(world_ids, WorldSelection):
            if env_ids is not None:
                raise TypeError("env_ids cannot be supplied with WorldSelection.")
            selected_envs = tuple(
                self.view(world_id, selected).env_ids
                for world_id, selected in world_ids
            )
            return WorldSelection(world_ids.world_ids, selected_envs)
        selected_worlds = self.world_ids if world_ids is None else ((world_ids,) if isinstance(world_ids, str) else tuple(world_ids))
        if isinstance(env_ids, Mapping):
            selected_envs = tuple(self.view(world_id, env_ids.get(world_id)).env_ids for world_id in selected_worlds)
        else:
            selected_envs = tuple(self.view(world_id, env_ids).env_ids for world_id in selected_worlds)
        return WorldSelection(tuple(selected_worlds), selected_envs)

    def dispatch_worlds(
        self,
        operation: str | Any,
        *,
        selection: WorldSelection | None = None,
        requests: dict[str, dict[str, Any]] | None = None,
        max_workers: int | None = None,
    ) -> WorldBatchResult:
        """Dispatch all world calls, then wait for the synchronization barrier.

        ``requests`` is normalized by world id, so no worker needs to inspect
        optional world/env forms.  Exceptions are collected per world and can
        be re-raised together with ``raise_if_failed``.
        """
        selected = selection or self.select()
        method = getattr(self, operation) if isinstance(operation, str) else operation
        payloads = requests or {}
        parameters = inspect.signature(method).parameters
        accepts_env_ids = "env_ids" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
        )

        def invoke(world_id: str, env_ids: tuple[int, ...]) -> Any:
            kwargs = dict(payloads.get(world_id, {}))
            kwargs.setdefault("world_id", world_id)
            if accepts_env_ids:
                kwargs.setdefault("env_ids", env_ids)
            return method(**kwargs)

        values: dict[str, Any] = {}
        errors: dict[str, BaseException] = {}
        workers = max_workers or max(1, len(selected.world_ids))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="world-dispatch") as executor:
            futures = {world_id: executor.submit(invoke, world_id, env_ids) for world_id, env_ids in selected}
            for world_id, future in futures.items():
                try:
                    values[world_id] = future.result()
                except BaseException as exc:
                    errors[world_id] = exc
        return WorldBatchResult(values, errors)

    def update_worlds(
        self,
        requests: dict[str, dict[str, Any]],
        *,
        selection: WorldSelection | None = None,
        max_workers: int | None = None,
    ) -> WorldBatchResult:
        """Batch form of ``update_world`` with a completion barrier."""
        return self.dispatch_worlds("update_world", selection=selection, requests=requests, max_workers=max_workers)

    def initialize(self, *, world_id: str, env_nums: int, sim: Any, scene: Any) -> None:
        """Bind registered domain objects to this world's initialized scene."""
        raise NotImplementedError("Manager implementations must bind their world objects.")

    def initialize_world(self, *, world_id: str, env_nums: int) -> None:
        """Validate initialization of a manager-owned World registration."""
        registration = self.get_world(world_id)
        if registration.env_nums != env_nums:
            raise ValueError("Manager env_nums does not match its registration.")

    def update_world(self, *, world_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError("Manager implementations must update world state.")

    def sample_world(self, *, world_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError("Manager implementations must sample world state.")

    def apply_action_world(self, *, world_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError("Manager implementations must apply actions.")

    def apply_interaction_world(self, *, world_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError("Manager implementations must apply interactions.")

    def apply_mutations_world(self, *, world_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError("Manager implementations must apply mutations.")

    def reset_world(self, *, world_id: str, env_ids: Any = None) -> None:
        """Reset only the selected environments' manager-owned state."""
        raise NotImplementedError("Manager implementations must reset world state.")
