"""Attach visual USD prims without creating another physics body or actor view."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=256)
def _validate_asset(path, inputs):
    from pxr import Sdf, Usd, UsdPhysics

    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim()
    if not root or stage.GetCompositionErrors():
        raise ValueError(f"Invalid visual asset: {path}")
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI) or prim.IsA(UsdPhysics.Joint):
            raise ValueError(f"Visual references must contain no bodies, colliders or joints: {path}")
    for key in inputs:
        if Sdf.Path(key).IsAbsolutePath() or ".." in key.split("/"):
            raise ValueError(f"Expected a relative visual input path: {key!r}")
        attr = root.GetAttributeAtPath(key)
        if not attr or attr.GetTypeName() != Sdf.ValueTypeNames.Asset or not attr.GetPath().HasPrefix(root.GetPath()):
            raise ValueError(f"Invalid asset input {key!r} in {path}")


def apply_visuals(stage, env_paths, env_ids, visuals):
    """Commit selected local child references in one USD change block."""
    from pxr import Sdf

    edits = []
    for name, rows in visuals.items():
        if not Sdf.Path.IsValidIdentifier(name):
            raise ValueError(f"Invalid actor name {name!r}")
        for env, visual in zip(env_ids, rows, strict=True):
            if not all(Sdf.Path.IsValidIdentifier(part) for part in visual.path.split("/")):
                raise ValueError(f"Invalid visual prim path {visual.path!r}")
            target = Sdf.Path(env_paths[env]).AppendChild(name).AppendPath(visual.path)
            if not stage.GetPrimAtPath(target.GetParentPath()):
                raise ValueError(f"Missing visual parent for {target}")
            _validate_asset(visual.usd_path, tuple(key for key, _ in visual.asset_inputs))
            for _, path in visual.asset_inputs:
                if not Path(path).is_file():
                    raise FileNotFoundError(path)
            edits.append((target, visual))
    layer = stage.GetRootLayer()
    with Sdf.ChangeBlock():
        for target, visual in edits:
            root = Sdf.CreatePrimInLayer(layer, target)
            root.referenceList.explicitItems = [Sdf.Reference(visual.usd_path)]
            for key, value in visual.asset_inputs:
                path = target.AppendPath(key)
                owner = Sdf.CreatePrimInLayer(layer, path.GetPrimPath())
                attr = owner.attributes.get(path.name) or Sdf.AttributeSpec(owner, path.name, Sdf.ValueTypeNames.Asset)
                attr.default = Sdf.AssetPath(value)
