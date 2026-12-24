"""Derived USDs with stable model container names; source assets remain untouched."""

from pathlib import Path
import hashlib
import json
import re


def normalized_actor_usd(entry, cache_dir=None, *, open_source=None):
    from pxr import Usd, UsdGeom, UsdPhysics

    family = str(entry.metadata.get("model_name", ""))
    model_id = str(entry.metadata.get("model_id", ""))
    if not family or not model_id:
        return entry.resource.usd_path
    source = open_source(entry.resource.usd_path) if open_source else Usd.Stage.Open(str(entry.resource.usd_path))
    if source is None:
        raise ValueError(f"Cannot open {entry.resource.usd_path}")
    dependencies = [
        (
            layer.realPath,
            Path(layer.realPath).stat().st_mtime_ns,
            Path(layer.realPath).stat().st_size,
        )
        for layer in source.GetUsedLayers()
        if layer.realPath and Path(layer.realPath).is_file()
    ]
    metadata_path = entry.resource.usd_path.with_name("metadata.json")
    if metadata_path.is_file():
        dependencies.append((str(metadata_path), metadata_path.stat().st_mtime_ns, metadata_path.stat().st_size))
    key = hashlib.sha256(
        json.dumps(
            [5, str(entry.resource.usd_path), sorted(dependencies)], sort_keys=True
        ).encode()
    ).hexdigest()
    directory = (
        Path(cache_dir)
        if cache_dir
        else Path(__file__).resolve().parents[4] / ".cache/actor_assets"
    )
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (key + ".usdc")
    if target.exists():
        return target
    candidates = [
        str(p.GetPath())
        for p in source.Traverse()
        if family in p.GetName()
        and re.search(r"(?<!\d)" + re.escape(model_id) + r"(?!\d)", p.GetName())
    ]
    rigid = entry.metadata.get("physics", "rigid") == "rigid"
    if not candidates and not rigid:
        return entry.resource.usd_path
    # Flatten resolves asset paths and lets NamespaceEditor update joint and material
    # relationship targets together with the renamed prims.
    layer = source.Flatten()
    stage = Usd.Stage.Open(layer)
    for path in sorted(candidates, key=lambda value: value.count("/"), reverse=True):
        prim = stage.GetPrimAtPath(path)
        parent = prim.GetParent()
        name = "Body" if entry.metadata.get("physics", "rigid") == "rigid" else "Model"
        destination = str(parent.GetPath()) + "/" + name
        suffix = 1
        while stage.GetPrimAtPath(destination):
            destination = str(parent.GetPath()) + "/" + name + str(suffix)
            suffix += 1
        editor = Usd.NamespaceEditor(stage)
        editor.MovePrimAtPath(path, destination)
        if not editor.CanApplyEdits():
            raise ValueError(f"Cannot normalize actor prim {path}")
        editor.ApplyEdits()
    if rigid:
        # All variants of one rigid actor need one sensor/body address. Some
        # assets put the rigid body on the source root, others several levels
        # below it. Normalize the derived copy only, preserving world geometry.
        root_path = entry.resource.source_prim_path
        root = stage.GetPrimAtPath(root_path)
        bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies) != 1:
            raise ValueError(f"Rigid asset requires exactly one body: {entry.resource.usd_path}")
        body_path = str(bodies[0].GetPath())
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(bodies[0])
        # Keep the physics leaf distinct from legacy non-rigid "Body" nodes:
        # PhysX contact-filter wildcard lookup can count those aliases twice.
        destination = root_path + "/RigidBody"
        if body_path != destination:
            editor = Usd.NamespaceEditor(stage)
            if body_path == root_path:
                temporary_root = root_path + "_rigid_source"
                if stage.GetPrimAtPath(temporary_root):
                    raise ValueError(f"Reserved normalization path exists: {temporary_root}")
                editor.MovePrimAtPath(root_path, temporary_root)
                if not editor.CanApplyEdits():
                    raise ValueError(f"Cannot wrap rigid source root: {root_path}")
                editor.ApplyEdits()
                root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
                stage.SetDefaultPrim(root)
                body_path = temporary_root
                editor = Usd.NamespaceEditor(stage)
            if stage.GetPrimAtPath(destination):
                raise ValueError(f"Canonical rigid body destination is occupied: {destination}")
            editor.MovePrimAtPath(body_path, destination)
            if not editor.CanApplyEdits():
                raise ValueError(f"Cannot normalize rigid body path: {body_path}")
            editor.ApplyEdits()
            root_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(root_path))
            xform = UsdGeom.Xformable(stage.GetPrimAtPath(destination))
            xform.ClearXformOpOrder()
            xform.AddTransformOp().Set(matrix * root_matrix.GetInverse())
    # Imported assets can expose an untextured collision shell over their
    # visual mesh. Hide only explicitly separate collision geometry; retain
    # collision APIs and meshes that also serve as the visual representation.
    for prim in stage.Traverse():
        if prim.GetName() == "Collisions" and prim.GetParent().GetChild("Visuals"):
            imageable = UsdGeom.Imageable(prim)
            if imageable:
                imageable.MakeInvisible()
    import os

    temporary = target.with_name(f"{key}.{os.getpid()}.usdc")
    layer.Export(str(temporary))
    os.replace(temporary, target)
    return target
