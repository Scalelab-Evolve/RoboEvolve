"""Instance-local path mounts backed by Werkzeug."""
from collections.abc import Callable
from typing import Any

from werkzeug.exceptions import NotFound
from werkzeug.routing import Map, Rule


class PathRouter:
    """Register handlers during owner initialization, then dispatch by path.

    Paths are relative to the owning manager. Route variables are passed as
    keyword arguments alongside read context such as ``env_ids``.
    """

    def __init__(self) -> None:
        self._map = Map(merge_slashes=False, redirect_defaults=False)
        self._adapter = self._map.bind("")

    def register(self, path: str, handler: Callable[..., Any], **defaults: Any) -> None:
        self._map.add(Rule("/" + path, endpoint=handler, defaults=defaults or None))

    def match(self, path: str) -> tuple[Callable[..., Any], dict[str, Any]]:
        try:
            return self._adapter.match("/" + path)
        except NotFound as exc:
            raise KeyError(path) from exc

    def read(self, path: str, **context: Any) -> Any:
        handler, variables = self.match(path)
        return handler(**variables, **context)
