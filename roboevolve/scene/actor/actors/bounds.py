"""Cached metric geometry and live axis-aligned bounds for solid actors."""

import torch


def transform_bounds(boxes, poses):
    """Transform local [min, max] corners using the absolute rotation matrix."""
    low, high = boxes.unbind(-2)
    center = poses.p + (poses.R @ ((low + high) * .5).unsqueeze(-1)).squeeze(-1)
    radius = (poses.R.abs() @ ((high - low) * .5).unsqueeze(-1)).squeeze(-1)
    return torch.stack((center - radius, center + radius), dim=-2)


def usd_bounds(root, links=None):
    """Group USD geometry by its closest rigid ancestor, excluding nested links."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                       UsdGeom.Tokens.proxy])
    if links is None:
        boxes = [cache.ComputeUntransformedBound(root).ComputeAlignedRange()]
    else:
        ranges = {name: Gf.Range3d() for name in links}
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Boundable):
                continue
            body = prim
            while body != root and not body.HasAPI(UsdPhysics.RigidBodyAPI):
                body = body.GetParent()
            if not body.HasAPI(UsdPhysics.RigidBodyAPI) or body.GetName() not in ranges:
                continue
            bound = (cache.ComputeUntransformedBound(body) if prim == body
                     else cache.ComputeRelativeBound(prim, body))
            ranges[body.GetName()].UnionWith(bound.ComputeAlignedRange())
        boxes = list(ranges.values())
    if all(box.IsEmpty() for box in boxes):
        raise ValueError(f"No geometric extent for {root.GetPath()}")
    return torch.tensor([([*box.GetMin()], [*box.GetMax()]) if not box.IsEmpty()
                         else [[float('nan')] * 3] * 2 for box in boxes], dtype=torch.float32)
