"""Stage-local USD resource and batch layout helpers.

The layout and Isaac Lab spawner adapters are imported lazily.  A process that
only catalogs USD files can therefore import :class:`LayoutManager` before
Kit/Isaac Lab has been initialized.
"""

from typing import TYPE_CHECKING, Any

from roboevolve.scene.layout.layout_manager import (
    ActorResource,
    BackgroundResource,
    InstanceBinding,
    Resource,
    ResourceKind,
    LayoutManager,
    ResourceManager,
    ResourceManagerCfg,
)

if TYPE_CHECKING:  # pragma: no cover - imported by static type checkers only
    from roboevolve.scene.layout.asset_info import AssetInfo, canonical_body_path
    from roboevolve.scene.layout.utils.spawner import bind_resource_spawner, spawn_resource

__all__ = [
    "ResourceManager",
    "InstanceBinding",
    "ResourceManagerCfg",
    "BuildView",
    "ActorDeclaration",
    "AssetInfo",
    "canonical_body_path",
    "ActorResource",
    "BackgroundResource",
    "Resource",
    "ResourceKind",
    "LayoutManager",
    "bind_resource_spawner",
    "spawn_resource",
]


def __getattr__(name: str) -> Any:
    if name == "BuildView":
        from .view import BuildView
        return BuildView
    if name == "ActorDeclaration":
        from roboevolve.interface import ActorDeclaration
        return ActorDeclaration
    if name in {"AssetInfo", "canonical_body_path"}:
        from roboevolve.scene.layout import asset_info

        return getattr(asset_info, name)
    if name in {"bind_resource_spawner", "spawn_resource"}:
        from roboevolve.scene.layout.utils import spawner

        return getattr(spawner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
