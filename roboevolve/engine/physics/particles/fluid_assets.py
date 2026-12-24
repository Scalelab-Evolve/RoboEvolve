"""Canonical container boundaries and collision-derived liquid initialization."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True, eq=False)
class FluidContainer:
    path: Path
    metadata: dict
    points: np.ndarray
    triangles: np.ndarray

    @classmethod
    @lru_cache(maxsize=32)
    def load(cls, path):
        from pxr import Usd, UsdGeom

        path = Path(path)
        metadata = json.loads(path.with_name('model_data.json').read_text())['fluid_container']
        if metadata['coordinate_frame'] != 'canonical' or metadata['up_axis'] != 2 or metadata['units'] != 'm':
            raise ValueError(f'Fluid container must use canonical Z-up metres: {path}')
        boundary = metadata['fluid_collision']
        stage = Usd.Stage.Open(str(path.parent/boundary['usd']))
        root = stage.GetPrimAtPath(boundary['prim_path'])
        cache = UsdGeom.XformCache()
        inverse = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
        vertices, faces = [], []
        from roboevolve.utils.usd_structure import schema_prims
        for prim in schema_prims(root, UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim)*inverse)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            if np.any(counts != 3):
                raise ValueError(f'Fluid boundary must be triangulated: {path}:{prim.GetPath()}')
            triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
            if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                triangles = triangles[:, ::-1]
            faces.append(triangles+sum(len(part) for part in vertices))
            vertices.append(points@matrix[:3, :3]+matrix[3, :3])
        return cls(path, metadata, np.concatenate(vertices).astype(np.float32), np.concatenate(faces))

    @lru_cache(maxsize=32)
    def sample(self, particle_size, count):
        """Bottom-up lattice in both adjacent cavity slices, clear of actual walls.

        Requested volume overrides the authored fill height; the authored fill
        fraction and lower bound remain the initialization prescription.
        """
        import shapely
        import trimesh
        from trimesh.ray.ray_triangle import RayMeshIntersector

        sections = self.metadata['interior_geometry']['sections']
        heights = np.array([row['height_m'] for row in sections])
        polygons = tuple(shapely.Polygon(row['outline_xy_m']) for row in sections)
        region = self.metadata['initial_region']
        lower = heights[0] if region is None else region['height_range_m'][0]
        fraction = 1. if region is None else region['fill_radius_fraction']
        center = np.array(self.metadata['center_local_m'][:2])
        radius = particle_size/2
        xy_min, xy_max = self.points[:, :2].min(0), self.points[:, :2].max(0)
        x, y = np.meshgrid(np.arange(xy_min[0]+radius, xy_max[0], particle_size),
                           np.arange(xy_min[1]+radius, xy_max[1], particle_size), indexing='ij')
        xy = np.column_stack((x.ravel(), y.ravel()))
        rows = []
        for z in np.arange(lower+radius, heights[-1]-radius, particle_size):
            high = np.searchsorted(heights, z)
            low = high-1
            # Adjacent sections and a half-slice margin avoid claiming the
            # cylindrical metadata envelope describes shoulder/neck geometry.
            margin = radius+(heights[high]-heights[low])/2
            cavity = polygons[low].intersection(polygons[high]).buffer(-margin)
            inset_xy = center+(xy-center)/fraction
            selected = shapely.contains_xy(cavity, inset_xy[:, 0], inset_xy[:, 1])
            rows.append(np.column_stack((xy[selected], np.full(selected.sum(), z))))
        points = np.concatenate(rows)
        mesh = trimesh.Trimesh(self.points, self.triangles, process=False)
        if not mesh.is_watertight or not mesh.is_winding_consistent:
            raise ValueError(f'Fluid wall must be watertight with consistent winding: {self.path}')
        # The installed Embree backend loses second hits on these thin walls.
        # Explicit triangle rays preserve the wall-material parity query.
        ray = RayMeshIntersector(mesh)
        valid = np.ones(len(points), dtype=bool)
        for start in range(0, len(points), 256):
            batch = points[start:start+256]
            _, distance, _ = mesh.nearest.on_surface(batch)
            valid[start:start+len(batch)] = (distance > radius) & ~ray.contains_points(batch)
        points = points[valid]
        if len(points) < count:
            raise ValueError(f'{self.path}: requested {count} liquid particles but cavity holds {len(points)}')
        return np.ascontiguousarray(points[:count], dtype=np.float32)
