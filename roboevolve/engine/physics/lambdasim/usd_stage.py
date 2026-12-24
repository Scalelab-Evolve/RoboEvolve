"""Zero-copy USD stage unit/upAxis/scale/root-joint wrapper for LambdaSim asset loading.

Official RoboEvolve embodiment USDs (e.g. aloha-agilex.usda) are thin
overlay layers referencing geometry.usdc via subLayers without repeating
metersPerUnit=1 / upAxis="Z" in the root layer. This helper creates an equivalent
zero-copy subLayer wrapper inside a caller-owned cache directory without mutating
or copying any source asset files.

It also supports optional non-mutating overlays for:
- scale: applying an Xform scale op on the defaultPrim
- fix_root_link: anchoring an articulation's root link to world via a
  PhysicsFixedJoint so the base stays fixed while internal joints remain active
- configure_prim: running a RoboEvolve (prim, stage) callback on the overlay
  stage before LambdaSim loads it
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

from .cache import cache_root, write_cached


def ensure_zup_meter_usd(
    asset_path: str | Path,
    cache_dir: str | Path | None = None,
    *,
    scale: tuple[float, float, float] | None = None,
    fix_root_link: bool = False,
    free_root_link: bool = False,
    link_mass: float | None = None,
    configure_prim: Callable[[Any, Any], None] | None = None,
    namespace: str | None = None,
    tag: str | None = None,
    env_index: int | None = None,
) -> Path:
    """Return a USD path guaranteed to author metersPerUnit=1, upAxis='Z', and optional overlays."""
    import re
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    src = Path(asset_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(src)

    safe_ns = None
    if namespace:
        cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(namespace))
        if cleaned and cleaned[0].isdigit():
            cleaned = "_" + cleaned
        safe_ns = cleaned or None

    need_scale = (
        scale is not None
        and any(abs(float(v) - 1.0) > 1e-6 for v in scale)
    )
    need_overlay = link_mass is not None or need_scale or fix_root_link or free_root_link or configure_prim is not None or safe_ns is not None

    stage = Usd.Stage.Open(str(src))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {src}")
    # Some released rigid assets retain a materialBind partition declaration
    # after all face subsets were removed. Use the mesh's existing bound material
    # for those faces; author the correction only in our temporary overlay.
    from pxr import UsdShade

    def empty_material_partitions(target_stage):
        for prim in target_stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            binding = UsdShade.MaterialBindingAPI(prim)
            if str(binding.GetMaterialBindSubsetsFamilyType()) != "partition":
                continue
            if not any(str(subset.GetElementTypeAttr().Get()) == "face"
                       for subset in binding.GetMaterialBindSubsets()):
                yield prim

    need_overlay = need_overlay or any(empty_material_partitions(stage))
    has_meters = UsdGeom.StageHasAuthoredMetersPerUnit(stage)
    has_up = stage.HasAuthoredMetadata("upAxis")
    if has_meters and has_up and not need_overlay:
        return src

    meters = 1.0
    up_axis = "Z"
    if has_meters:
        meters = float(UsdGeom.GetStageMetersPerUnit(stage))
    if has_up:
        up_axis = str(UsdGeom.GetStageUpAxis(stage))
    for layer in stage.GetLayerStack(includeSessionLayers=False)[1:]:
        root_spec = layer.pseudoRoot
        if not has_meters and root_spec.HasInfo("metersPerUnit"):
            meters = float(root_spec.GetInfo("metersPerUnit"))
            has_meters = True
        if not has_up and root_spec.HasInfo("upAxis"):
            up_axis = str(root_spec.GetInfo("upAxis"))
            has_up = True
        if has_meters and has_up:
            break

    default_prim = stage.GetDefaultPrim().GetName() if stage.GetDefaultPrim() else "World"
    out_dir = Path(cache_dir) if cache_dir is not None else cache_root() / "usd_wrappers"

    h = hashlib.sha256()
    h.update(src.as_posix().encode("utf-8"))
    if link_mass is not None:
        h.update(f"|link_mass={link_mass!r}".encode("utf-8"))
    if need_scale:
        h.update(f"|scale_v2={scale[0]:.6f},{scale[1]:.6f},{scale[2]:.6f}".encode("utf-8"))
    if fix_root_link:
        h.update(b"|fix_root_link=1")
    if free_root_link:
        h.update(b"|free_root_link=1")
    if safe_ns:
        h.update(f"|ns={safe_ns}".encode("utf-8"))
    if "016_oven" in src.as_posix():
        h.update(b"|oven_rail_v2")
    if configure_prim is not None:
        if env_index is not None:
            h.update(f"|env_index={env_index}".encode("utf-8"))
        h.update(f"|cfg={id(configure_prim)}|{tag or ''}".encode("utf-8"))
    digest = h.hexdigest()[:12]
    stem = f"{src.parent.name}_{src.stem}_{digest}_zup.usda"
    wrapper = out_dir / stem

    if not need_overlay:
        lines = [
            "#usda 1.0",
            "(",
            f'    defaultPrim = "{default_prim}"',
            f"    metersPerUnit = {meters:g}",
            f'    upAxis = "{up_axis}"',
            "    subLayers = [",
            f"        @{src.as_posix()}@",
            "    ]",
            ")",
            "",
        ]
        return write_cached(wrapper, "\n".join(lines))

    overlay = Usd.Stage.CreateInMemory()
    overlay.SetMetadata("metersPerUnit", float(meters))
    overlay.SetMetadata("upAxis", str(up_axis))
    if safe_ns:
        dp = UsdGeom.Xform.Define(overlay, f"/{safe_ns}").GetPrim()
        dp.GetReferences().AddReference(src.as_posix())
        overlay.SetDefaultPrim(dp)
        default_prim = safe_ns
    else:
        overlay.GetRootLayer().subLayerPaths.append(src.as_posix())
        dp = overlay.GetPrimAtPath(f"/{default_prim}")
        if not dp or not dp.IsValid():
            dp = overlay.DefinePrim(f"/{default_prim}", "Xform")
        overlay.SetDefaultPrim(dp)

    if need_scale:
        xf = UsdGeom.Xformable(dp)
        existing_ops = list(xf.GetOrderedXformOps())
        op = xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble, "lambdasimScale")
        op.Set(Gf.Vec3d(float(scale[0]), float(scale[1]), float(scale[2])))
        xf.SetXformOpOrder([op, *existing_ops])

    if fix_root_link:
        art_roots = [
            prim for prim in overlay.Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if not art_roots:
            bodies = {
                prim.GetPath(): prim
                for prim in overlay.Traverse()
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
            }
            children = set()
            for prim in overlay.Traverse():
                if prim.IsA(UsdPhysics.Joint):
                    b1 = prim.GetRelationship("physics:body1").GetTargets()
                    if b1:
                        children.add(b1[0])
            art_roots = [prim for path, prim in bodies.items() if path not in children]
        if art_roots:
            root_prim = art_roots[0]
            already_anchored = False
            for prim in overlay.Traverse():
                if prim.IsA(UsdPhysics.Joint):
                    b0 = prim.GetRelationship("physics:body0").GetTargets()
                    b1 = prim.GetRelationship("physics:body1").GetTargets()
                    if not b0 and b1 and b1[0] == root_prim.GetPath():
                        already_anchored = True
                        break
            if not already_anchored:
                j = UsdPhysics.FixedJoint.Define(overlay, f"/{default_prim}/_LambdaSimFixedRootJoint")
                j.CreateBody1Rel().SetTargets([root_prim.GetPath()])

    if free_root_link:
        art_roots = [
            prim for prim in overlay.Traverse()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if art_roots:
            root_prim = art_roots[0]
            proxy_path = root_prim.GetPath().AppendChild("_chassis_root_proxy")
            if not overlay.GetPrimAtPath(proxy_path):
                sph = UsdGeom.Sphere.Define(overlay, proxy_path)
                sph.CreateRadiusAttr(0.01)
                sph.CreatePurposeAttr("guide")
                UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
                UsdPhysics.CollisionAPI(sph.GetPrim()).CreateCollisionEnabledAttr(False)

    if dp == overlay.GetDefaultPrim() and dp.GetName() == "switch":
        # LambdaSim batching requires matching body/joint paths across switch variants.
        # Relocate Objects/_056_switch_<id> -> Objects/_056_switch before configure_prim.
        objects = dp.GetChild("Objects")
        if objects:
            model = next(
                (child for child in objects.GetChildren() if child.GetName().startswith("_056_switch_")),
                None,
            )
            if model is not None:
                source = model.GetPath()
                destination = source.ReplaceName("_056_switch")
                anchor = overlay.GetPrimAtPath(dp.GetPath().AppendChild("_LambdaSimFixedRootJoint"))
                anchor_targets = UsdPhysics.Joint(anchor).GetBody1Rel().GetTargets() if anchor else []
                layer = overlay.GetRootLayer()
                layer.relocates = [*layer.relocates, (source, destination)]
                if anchor_targets:
                    UsdPhysics.Joint(anchor).GetBody1Rel().SetTargets(
                        [path.ReplacePrefix(source, destination) for path in anchor_targets]
                    )

    if configure_prim is not None:
        previous_env_index = dp.GetCustomDataByKey("roboevolve:env_index")
        if env_index is not None:
            dp.SetCustomDataByKey("roboevolve:env_index", int(env_index))
        try:
            configure_prim(dp, overlay)
        finally:
            # This is callback context, not an asset variant. Keeping it in
            # the USD would make otherwise identical environments distinct.
            if env_index is not None:
                if previous_env_index is None:
                    dp.ClearCustomDataByKey("roboevolve:env_index")
                else:
                    dp.SetCustomDataByKey("roboevolve:env_index", previous_env_index)

    if "016_oven" in src.as_posix():
        rail_names = {f"ConvexPart_0035{i}" for i in range(2, 7)}
        for prim in overlay.Traverse():
            if prim.GetName() not in rail_names or "door_02" not in str(prim.GetPath()):
                continue
            pts_attr = UsdGeom.Mesh(prim).GetPointsAttr()
            pts = pts_attr.Get()
            if not pts:
                continue
            updated = [Gf.Vec3f(float(pt[0]), float(pt[1]), min(float(pt[2]), 0.012)) for pt in pts]
            pts_attr.Set(updated)

    # Preserve unvalued shader inputs. LambdaSim resolves their material defaults;
    # assigning numeric zero here would make an unvalued opacity fully transparent.

    if link_mass is not None:
        from roboevolve.scene.actor.actors.articulation import configure_articulation_prim
        configure_articulation_prim(dp, overlay, mass=link_mass)

    for prim in empty_material_partitions(overlay):
        UsdShade.MaterialBindingAPI(prim).SetMaterialBindSubsetsFamilyType("nonOverlapping")

    content = overlay.GetRootLayer().ExportToString()
    # Callback identity and env index are not geometry. Reuse only byte-identical
    # overlays, while retaining every genuinely different asset/collider variant.
    content_digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    shared_wrapper = out_dir / f"content_{content_digest}.usda"
    return write_cached(shared_wrapper, content)
