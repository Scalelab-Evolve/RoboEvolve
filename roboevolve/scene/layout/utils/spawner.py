"""Isaac Lab spawner adapter for resources registered by ``LayoutManager``.

The adapter deliberately keeps Isaac Lab's ``Asset`` lifecycle intact: its
``@clone`` wrapper still expands ``{ENV_REGEX_NS}`` paths and ``AssetBaseCfg``
still applies all configured physics/visual overrides in ``_post_spawn``.  The
only difference from ``spawn_from_usd`` is that the file reference is authored
through the process-local LayoutManager.
"""
from __future__ import annotations

import weakref
from typing import Any

from isaaclab import sim as sim_utils
from isaaclab.sim.utils import clone
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file


@clone
def spawn_resource(
    prim_path: str,
    cfg: Any,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    *,
    manager_ref: weakref.ReferenceType[Any],
    resource_path: str,
    resource_name: str | None = None,
    resource_kind: Any = None,
    source_prim_path: str | None = None,
    passthrough: bool = False,
    **kwargs: Any,
) -> Any:
    """Create one external reference and return its root prim.

    ``translation`` and ``orientation`` are accepted to match Isaac Lab's
    spawner protocol and are authored on the outer reference root.  The
    manager itself never stores pose state.
    """
    del kwargs
    manager = manager_ref()
    if manager is None:
        raise RuntimeError("LayoutManager was released before USD spawning.")
    manager.bind_stage(get_current_stage())
    if resource_kind is None:
        resource = manager.load(resource_path, name=resource_name, source_prim_path=source_prim_path)
    else:
        resource = manager.load(
            resource_path,
            name=resource_name,
            kind=resource_kind,
            source_prim_path=source_prim_path,
        )
    if passthrough:
        prim = manager.create_reference(resource, prim_path)
        sim_utils.standardize_xform_ops(prim, translation=translation, orientation=orientation, scale=cfg.scale)
        return prim
    # ``spawn_from_usd_file`` authors the reference itself.  Pre-authoring a
    # second reference through LayoutManager makes Isaac Lab emit the noisy
    # "A prim already exists" warning for the common defaultPrim case.  Keep
    # LayoutManager's explicit reference path for assets whose source prim
    # is not the file default; those need the selected source root.
    if resource.source_prim_path == "/World":
        prim = None
    else:
        prim = manager.create_reference(resource, prim_path)
    # Reuse Isaac Lab's mature schema/material override path.  It detects the
    # already-authored reference and skips composition, then applies the
    # configured overrides to that root and its descendants.
    prim = spawn_from_usd_file(prim_path, resource_path, cfg, translation, orientation)
    if translation is not None or orientation is not None or cfg.scale is not None:
        sim_utils.standardize_xform_ops(
            prim,
            translation=translation,
            orientation=orientation,
            scale=cfg.scale,
        )
    return prim


def bind_resource_spawner(
    spawn_cfg: Any,
    *,
    manager: Any,
    resource_path: str,
    resource_name: str | None = None,
    resource_kind: Any = None,
    source_prim_path: str | None = None,
    passthrough: bool = False,
) -> Any:
    """Install :func:`spawn_resource` on an Isaac Lab file spawner config.

    A weak reference avoids deep-copying the manager when Isaac Lab clones an
    ``AssetBaseCfg`` before spawning it.
    """
    spawn_cfg.func = lambda prim_path, cfg, *args, **kwargs: spawn_resource(
        prim_path,
        cfg,
        *args,
        manager_ref=weakref.ref(manager),
        resource_path=resource_path,
        resource_name=resource_name,
        resource_kind=resource_kind,
        source_prim_path=source_prim_path,
        passthrough=passthrough,
        **kwargs,
    )
    return spawn_cfg


__all__ = ["bind_resource_spawner", "spawn_resource"]
