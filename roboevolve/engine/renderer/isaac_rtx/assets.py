"""Render-only USD references for external physics sources."""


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
    return root
