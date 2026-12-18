"""Explicit, lazy backend registration; importing this module loads no SDK."""
from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points


class BackendRegistry:
    def __init__(self, group: str, implementations: dict[str, str]):
        self.group = group
        self._implementations = dict(implementations)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._implementations)

    def register(self, name: str, implementation: str | type) -> None:
        if name in self._implementations:
            raise ValueError(f"Backend {name!r} is already registered in {self.group}")
        self._implementations[name] = implementation

    def discover(self) -> None:
        """Register installed entry points explicitly, without importing their modules."""
        plugins = tuple(entry_points(group=self.group))
        names = [entry.name for entry in plugins]
        if len(set(names)) != len(names) or set(names).intersection(self.names):
            raise ValueError(f"Conflicting backend entry points in {self.group}")
        for entry in plugins:
            self.register(entry.name, entry.value)

    def resolve(self, name: str) -> type:
        try:
            implementation = self._implementations[name]
        except KeyError:
            raise ValueError(f"Unknown backend {name!r}; available: {', '.join(self.names)}") from None
        if isinstance(implementation, str):
            module, _, attribute = implementation.partition(":")
            implementation = import_module(module)
            for part in attribute.split("."):
                implementation = getattr(implementation, part)
        if not isinstance(implementation, type):
            raise TypeError(f"Backend {name!r} did not resolve to a class")
        return implementation

    def create(self, name: str, **kwargs):
        return self.resolve(name)(**kwargs)
