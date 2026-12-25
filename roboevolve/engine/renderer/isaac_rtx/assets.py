"""Render-only USD references for external physics sources."""

import json
from pathlib import Path


def _reference_materials(stage, root, usd_path, source_prim=None):
    """Bring root-level material libraries into the render-only asset subtree."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    source_stage = Usd.Stage.Open(str(usd_path))
    if source_stage is None:
        return
    content_root = (
        Sdf.Path(source_prim)
        if source_prim
        else source_stage.GetDefaultPrim().GetPath()
    )
    mappings = []
    for source_root in source_stage.GetPseudoRoot().GetChildren():
        if content_root.HasPrefix(source_root.GetPath()):
            continue
        if not any(
            prim.IsA(UsdShade.Material)
            for prim in Usd.PrimRange(source_root)
        ):
            continue
        destination_path = f"{root.GetPath()}/{source_root.GetName()}"
        destination = UsdGeom.Scope.Define(stage, destination_path).GetPrim()
        destination.GetReferences().AddReference(str(usd_path), source_root.GetPath())
        mappings.append((source_root.GetPath(), Sdf.Path(destination_path)))
    if not mappings:
        return
    for source_asset_prim in Usd.PrimRange(source_stage.GetPrimAtPath(content_root)):
        source_binding = source_asset_prim.GetRelationship("material:binding")
        if not source_binding:
            continue
        remapped = []
        changed = False
        for target in source_binding.GetTargets():
            replacement = target
            for source_path, destination_path in mappings:
                if target.HasPrefix(source_path):
                    suffix = target.MakeRelativePath(source_path)
                    replacement = (
                        destination_path.AppendPath(suffix)
                        if suffix
                        else destination_path
                    )
                    changed = True
                    break
            remapped.append(replacement)
        if changed:
            relative_path = source_asset_prim.GetPath().MakeRelativePath(content_root)
            destination_path = (
                root.GetPath().AppendPath(relative_path)
                if relative_path
                else root.GetPath()
            )
            destination_binding = stage.GetPrimAtPath(
                destination_path
            ).GetRelationship("material:binding")
            destination_binding.SetTargets(remapped)


def _hide_simulation_mesh_for_high_res(stage, root, usd_path, source_prim=None):
    """Prefer the authored high-resolution render mesh over the simulation shell."""
    model_data_path = Path(usd_path).parent / "model_data.json"
    if not model_data_path.is_file():
        return
    model_data = json.loads(model_data_path.read_text(encoding="utf-8"))
    if model_data.get("import_options", {}).get("render_mode") != "high":
        return
    simulation_mesh = model_data.get("deformable", {}).get("simulation_mesh")
    if not simulation_mesh:
        return
    from pxr import Sdf, UsdGeom

    content_root = (
        Sdf.Path(source_prim)
        if source_prim
        else Sdf.Path(f"/{root.GetName()}")
    )
    relative_path = Sdf.Path(simulation_mesh).MakeRelativePath(content_root)
    if not relative_path:
        return
    simulation_prim = stage.GetPrimAtPath(root.GetPath().AppendPath(relative_path))
    if simulation_prim and simulation_prim.IsA(UsdGeom.Mesh):
        UsdGeom.Imageable(simulation_prim).MakeInvisible()


def spawn_visual_usd(stage, path, usd_path, *, source_prim=None):
    """Keep geometry/materials, remove native dynamics on the session's copy.

    Source files are never edited. Physics joints and embedded cameras are
    disabled so the asset cannot create a second simulation or capture pipeline.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    root = UsdGeom.Xform.Define(stage, path).GetPrim()
    if source_prim is None:
        root.GetReferences().AddReference(str(usd_path))
    else:
        root.GetReferences().AddReference(str(usd_path), source_prim)
    while True:
        instances = [p for p in Usd.PrimRange(root) if p.IsInstanceable()]
        if not instances:
            break
        for prim in instances:
            prim.SetInstanceable(False)
    for prim in list(Usd.PrimRange(root)):
        if prim.IsA(UsdPhysics.Joint) or prim.IsA(UsdGeom.Camera):
            prim.SetActive(False)
            continue
        for schema in prim.GetAppliedSchemas():
            if any(name in schema.lower() for name in ('physics', 'physx', 'newton')):
                prim.RemoveAPI(schema)
    _reference_materials(stage, root, usd_path, source_prim=source_prim)
    _hide_simulation_mesh_for_high_res(
        stage,
        root,
        usd_path,
        source_prim=source_prim,
    )
    return root
