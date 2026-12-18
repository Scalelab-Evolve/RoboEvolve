"""Cross-World perception route registry.

The manager only routes a restricted observation view to a registered tool. It
never reads Isaac Lab state and never fabricates a missing field itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from roboevolve.runtime.runtime.runtime_manager import WorldRegistry


@dataclass(frozen=True)
class PerceptionRoute:
    input_keys: tuple[str, ...]
    output_key: str
    tool_ref: Callable[..., Any]


class PerceptionManager(WorldRegistry):
    """Manage permission-preserving routes for the cross-Runtime Check service."""

    def __init__(self) -> None:
        super().__init__()
        self._routes: dict[str, PerceptionRoute] = {}
        self._contexts: dict[str, tuple[Any, Any]] = {}

    def register_route(
        self,
        input_keys: str | Iterable[str],
        output_key: str,
        tool_ref: Callable[..., Any],
    ) -> None:
        inputs = (input_keys,) if isinstance(input_keys, str) else tuple(input_keys)
        if not inputs or any(not isinstance(key, str) or not key for key in inputs):
            raise ValueError("input_keys must contain non-empty field names.")
        if not isinstance(output_key, str) or not output_key:
            raise ValueError("output_key must be a non-empty string.")
        if not callable(tool_ref):
            raise TypeError("tool_ref must be callable.")
        if output_key in self._routes:
            raise ValueError(f"Perception route for {output_key!r} already exists.")
        self._routes[output_key] = PerceptionRoute(inputs, output_key, tool_ref)

    def route_for(self, key: str) -> PerceptionRoute | None:
        """Public route lookup used by permission-aware observation readers."""
        return self._routes.get(key)

    def unregister_route(self, output_key: str) -> PerceptionRoute:
        return self._routes.pop(output_key)

    def initialize(self, *, world_id: str, env_nums: int, sim: Any, scene: Any) -> None:
        del sim, scene
        self.initialize_world(world_id=world_id, env_nums=env_nums)

    def initialize_world(self, *, world_id: str, env_nums: int) -> None:
        super().initialize_world(world_id=world_id, env_nums=env_nums)
        self._contexts[world_id] = (None, None)

    def unregister_world(self, world_id: str):
        self._contexts.pop(world_id, None)
        return super().unregister_world(world_id)

    def request(
        self,
        observation_view: Any,
        output_key: str,
        *,
        world_id: str,
        env_ids: Any = None,
        frame: Any = None,
    ) -> Any:
        self.view(world_id, env_ids)
        route = self._routes.get(output_key)
        if route is None:
            raise KeyError(f"No perception route produces {output_key!r}.")
        if observation_view is None:
            raise PermissionError("Perception requires a restricted Observation view.")
        return route.tool_ref(
            observation_view,
            world_id=world_id,
            env_ids=env_ids,
            frame=frame,
            input_keys=route.input_keys,
            output_key=route.output_key,
        )


__all__ = ["PerceptionManager", "PerceptionRoute"]
