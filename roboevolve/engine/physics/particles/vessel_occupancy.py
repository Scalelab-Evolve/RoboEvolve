"""Exact polygon crossing queries, accelerated by per-section horizontal edge bins.

bake_vessel_floor lazily imports the existing trimesh dependency at initialization;
runtime occupancy queries use only PyTorch.
"""
from functools import lru_cache
from typing import NamedTuple, Optional

import numpy as np
import torch


BINS = 32


def pack_edges(polygons):
    """Retain every non-horizontal edge touching each bin, including endpoint bins."""
    a = polygons.numpy()
    b = np.roll(a, -1, axis=2)
    lo = np.minimum(a[..., 1], b[..., 1])
    hi = np.maximum(a[..., 1], b[..., 1])
    y0 = lo.min(-1)
    span = hi.max(-1) - y0
    scale = BINS / np.where(span > 0, span, 1.)
    def bins(y):
        return np.clip(((y-y0[..., None])*scale[..., None]).astype(int), 0, BINS-1)
    first, last = bins(lo), bins(hi)
    dy = b[..., 1] - a[..., 1]
    slope = (b[..., 0]-a[..., 0]) / np.where(dy != 0, dy, 1.)
    x0 = np.where(a[..., 1] <= b[..., 1], a[..., 0], b[..., 0])
    values = np.stack((lo, hi, x0, slope), -1)
    groups = []
    for i in range(BINS):
        e, s, edge = np.nonzero((lo < hi) & (first <= i) & (i <= last))
        _, start, count = np.unique(e*a.shape[1]+s, return_index=True, return_counts=True)
        groups.append((e, s, edge, np.arange(len(e))-np.repeat(start, count)))
    width = max((k.max()+1 for _, _, _, k in groups if len(k)), default=1)
    packed = np.zeros((*a.shape[:2], BINS, width, 4), np.float32)
    for i, (e, s, edge, slot) in enumerate(groups):
        packed[e, s, i, slot] = values[e, s, edge]
    return torch.from_numpy(packed), torch.from_numpy(np.stack((y0, scale), -1))


class VesselProfile(NamedTuple):
    heights: torch.Tensor
    first: torch.Tensor
    limits: torch.Tensor
    edges: torch.Tensor
    y_params: torch.Tensor
    bottom: Optional[torch.Tensor]
    xy_params: Optional[torch.Tensor]


def contains(local, index, profile: VesselProfile):
    x, y, z = local.unbind(-1)
    row = index[:, None]
    low = profile.first[row]
    upper = torch.searchsorted(profile.heights[index].contiguous(), z.contiguous())
    upper = torch.maximum(upper, low + 1).clamp(max=profile.heights.shape[1]-1)
    below = z < profile.limits[row, 0]
    inside = ~below & (z <= profile.limits[row, 1])
    if profile.bottom is not None:
        params = profile.xy_params[row]
        uv = (local[..., :2] - params[..., :2]) * params[..., 2:]
        size = profile.bottom.shape[-1]
        i, j = uv.long().clamp(0, size - 1).unbind(-1)
        inside |= below & (uv >= 0).all(-1) & (uv < size).all(-1) & (z >= profile.bottom[row, j, i])
    for s in (torch.where(below, low, upper-1), torch.where(below, low, upper)):
        base, scale = profile.y_params[row, s].unbind(-1)
        band = ((y-base)*scale).long().clamp(0, BINS-1)
        ymin, ymax, x0, slope = profile.edges[row, s, band].unbind(-1)
        crossing = (y[..., None] >= ymin) & (y[..., None] < ymax)
        inside &= (crossing & (x[..., None] < x0 + (y[..., None]-ymin)*slope)).sum(-1).remainder(2).bool()
    return inside


@lru_cache(maxsize=32)
def bake_vessel_floor(path, height, bounds, resolution=128):
    """Cast down from the first complete slice. Layout is [Y, X], in metres."""
    from pxr import Usd
    import trimesh
    from .fluid_assets import geometry, role_paths

    atlas = np.full((resolution, resolution), np.inf, np.float32)
    roles = role_paths(path)
    # Generated vessel_interior can be capped at `height`; prefer the actual SPH wall.
    roots = roles['fluid_collision'] or roles['vessel_interior']
    if not roots:
        return atlas
    points, faces = geometry(Usd.Stage.Open(str(path)), roots)
    faces = faces[points[:, 2][faces].min(axis=1) <= height]
    if not len(faces):
        return atlas
    mesh = trimesh.Trimesh(points, faces, process=False)
    lo, hi = np.asarray(bounds).reshape(2, 2)
    def sample(size, offset):
        xy = lo + (hi-lo) * (np.indices((size, size))[::-1].reshape(2, -1).T + offset) / resolution
        origins = np.column_stack((xy, np.full(len(xy), height)))
        depth = np.full((size, size), np.inf, np.float32)
        for start in range(0, len(origins), 1024):
            rays = origins[start:start+1024]
            hits, ids, _ = mesh.ray.intersects_location(
                rays, np.tile((0., 0., -1.), (len(rays), 1)), multiple_hits=False)
            if len(ids):
                depth.flat[start+ids] = hits[:, 2]
        return depth

    # Conservative cell lookup: keep the highest of center and four corner samples;
    # in particular, never interpolate a missing hit into a finite threshold.
    center = sample(resolution, .5)
    corner = sample(resolution+1, 0.)
    return np.maximum.reduce((center, corner[:-1, :-1], corner[:-1, 1:], corner[1:, :-1], corner[1:, 1:]))


def prepare_vessel_profile(info, device=None, bake_bottom=False) -> VesselProfile:
    """Pack per-model horizontal liquid cross sections in their actor frames."""
    containers = [entry.model["fluid_container"] for entry in info.entries]
    sections = [container["interior_geometry"]["sections"] for container in containers]
    count = max(map(len, sections))
    width = max(len(section["outline_xy_m"]) for rows in sections for section in rows)
    heights = torch.full((len(sections), count), torch.inf)
    polygons = torch.zeros(len(sections), count, width, 2)
    limits = torch.tensor([[rows[0]["height_m"], rows[-1]["height_m"]] for rows in sections])
    floors = torch.empty(len(sections))
    bottoms, params = [], []
    for env, (rows, container) in enumerate(zip(sections, containers)):
        span = container.get("interior_height_range_m")
        floor = span[0] if span else rows[0]['height_m']
        floors[env] = floor
        if bake_bottom:
            row = next(row for row in rows if row['height_m'] >= floor)
            outline = torch.tensor(row['outline_xy_m'])
            lo, hi = outline.amin(0), outline.amax(0)
            grid = bake_vessel_floor(info.entries[env].path / 'object.usd', row['height_m'],
                                     tuple(torch.cat((lo, hi)).tolist()))
            bottoms.append(torch.from_numpy(grid))
            params.append(torch.cat((lo, grid.shape[0] / (hi - lo))))
        for index, section in enumerate(rows):
            outline = torch.tensor(section["outline_xy_m"])
            heights[env, index] = section["height_m"]
            polygons[env, index] = outline[0]
            polygons[env, index, :len(outline)] = outline
    # Disconnected lower metadata slices are not usable as complete polygons.
    valid = torch.isfinite(heights) & (heights >= floors[:, None])
    first = valid.long().argmax(-1)
    limits[:, 0] = heights.gather(1, first[:, None])[:, 0]
    packed = (heights, first, limits, *pack_edges(polygons))
    if device is not None:
        packed = tuple(value.to(device) for value in packed)
    return VesselProfile(
        *packed,
        bottom=torch.stack(bottoms).to(device) if bottoms else None,
        xy_params=torch.stack(params).to(device) if params else None,
    )
