"""Static collision geometry: occupied voxel centres, in metres.

Every point denotes a solid axis-aligned cube of side ``resolution``. This
finite-volume contract is shared by layout, navigation and mesh planning.
Asset decoding may use numpy; published observation fields are always Tensor.
"""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class CollisionCloud:
    points: torch.Tensor  # [P,3], voxel centres in the declared coordinate frame
    resolution: float

    def __post_init__(self):
        p = self.points
        if (not isinstance(p, torch.Tensor) or p.ndim != 2 or p.shape[1] != 3
                or not p.is_floating_point() or not torch.isfinite(p).all()):
            raise ValueError('collision points must be finite floating Tensor [P,3]')
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError('collision resolution must be positive')

    @classmethod
    def voxelize(cls, points, resolution):
        cls(points, resolution)
        cells = torch.unique(torch.floor(points / resolution).to(torch.int64), dim=0)
        return cls((cells.to(points.dtype) + .5) * resolution, resolution)

    def boxes(self):
        half = self.resolution / 2
        return torch.stack((self.points - half, self.points + half), dim=1)


def boxes_to_cloud(boxes, resolution, *, max_voxels=2_000_000):
    """Fill individual solid boxes, never the aggregate bbox of an assembly."""
    if boxes.ndim != 3 or boxes.shape[1:] != (2, 3) or not torch.isfinite(boxes).all():
        raise ValueError('collision boxes require finite [K,2,3]')
    if bool((boxes[:, 1] <= boxes[:, 0]).any()):
        raise ValueError('collision boxes must have positive volume')
    CollisionCloud(boxes.new_empty((0, 3)), resolution)
    chunks, total = [], 0
    for box in boxes:
        lo = torch.floor(box[0] / resolution).to(torch.int64)
        hi = torch.ceil(box[1] / resolution).to(torch.int64)
        total += int(torch.prod(hi - lo))
        if total > max_voxels:
            raise ValueError('collision voxel budget exceeded; use a coarser explicit resolution')
        axes = [torch.arange(int(a), int(b), device=boxes.device) for a, b in zip(lo, hi)]
        chunks.append(torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3))
    cells = torch.unique(torch.cat(chunks), dim=0) if chunks else boxes.new_empty((0, 3))
    return CollisionCloud((cells.to(boxes.dtype) + .5) * resolution, resolution)


def voxel_mesh(points, resolution):
    """Sparse boundary mesh of voxel cubes; no dense room-sized allocation.

    Returns vertices and triangular faces with outward winding. The cloud is
    not re-quantized: its cube centres are identical in all consumers.
    """
    CollisionCloud(points, resolution)
    cells = torch.round(points.detach().cpu() / resolution - .5).to(torch.int64)
    if not torch.allclose((cells.to(points.dtype) + .5) * resolution, points.detach().cpu(), atol=resolution*1e-4, rtol=0):
        raise ValueError('mesh points must be canonical voxel centres')
    occupied = set(map(tuple, cells.tolist()))
    templates = (
        ((-1,0,0), ((0,0,0),(0,0,1),(0,1,1),(0,1,0))),
        ((1,0,0), ((1,0,0),(1,1,0),(1,1,1),(1,0,1))),
        ((0,-1,0), ((0,0,0),(1,0,0),(1,0,1),(0,0,1))),
        ((0,1,0), ((0,1,0),(0,1,1),(1,1,1),(1,1,0))),
        ((0,0,-1), ((0,0,0),(0,1,0),(1,1,0),(1,0,0))),
        ((0,0,1), ((0,0,1),(1,0,1),(1,1,1),(0,1,1))),
    )
    vertices, faces = [], []
    for cell in sorted(occupied):
        for direction, corners in templates:
            if tuple(a+b for a,b in zip(cell,direction)) in occupied:
                continue
            offset = len(vertices)
            vertices.extend([[resolution*(a+b) for a,b in zip(cell,corner)] for corner in corners])
            faces.extend(((offset,offset+1,offset+2),(offset,offset+2,offset+3)))
    return vertices, faces
