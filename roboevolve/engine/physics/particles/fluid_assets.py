"""Canonical container boundaries and collision-derived liquid initialization."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from operator import index
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


# Bump when changing the lattice, wall selection, or position ordering.
_SAMPLE_VERSION = 1


def _store_sample(path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            np.save(stream, points, allow_pickle=False)
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def surface_boundary(surface, scale, particle_size):
    """A closed SPH boundary with its top at the asset's calibrated support surface."""
    import trimesh
    import torch
    from roboevolve.engine.physics.particles.colliders import CollisionMesh
    from roboevolve.utils.pose import Pose

    low, high = np.asarray(surface['bounds'], dtype=np.float64)
    thickness = 2 * particle_size  # One SPH support radius below the contact face.
    width, depth = high - low
    slab = trimesh.creation.box(extents=(width, depth, thickness))
    center_x, center_y = (low + high) / 2
    slab.apply_translation((center_x, center_y, -thickness / 2))
    frame = Pose(surface['pose'], device='cpu').to_transformation_matrix()[0].double().numpy()
    slab.apply_transform(frame)
    points = np.asarray(slab.vertices) * np.asarray(scale)
    return CollisionMesh(torch.as_tensor(points, dtype=torch.float32), torch.tensor(slab.faces, dtype=torch.int32))


@dataclass(frozen=True, eq=False)
class FluidContainer:
    path: Path
    metadata: dict
    points: np.ndarray
    triangles: np.ndarray

    @classmethod
    @lru_cache(maxsize=32)
    def load(cls, path):
        from pxr import Usd

        path = Path(path)
        metadata = json.loads(path.with_name('model_data.json').read_text())['fluid_container']
        if metadata['coordinate_frame'] != 'canonical' or metadata['up_axis'] != 2 or metadata['units'] != 'm':
            raise ValueError(f'Fluid container must use canonical Z-up metres: {path}')
        boundary = metadata.get('fluid_collision')
        if boundary:
            wall_path = path.parent / boundary['usd']
            roots = [boundary['prim_path']]
        else:
            wall_path = path
            roots = role_paths(path)['fluid_collision']
        stage = Usd.Stage.Open(str(wall_path))
        return cls(path, metadata, *geometry(stage, roots))

    @lru_cache(maxsize=32)
    def sample(self, particle_size, count):
        """Bottom-up lattice in both adjacent cavity slices, clear of actual walls.

        Requested volume overrides the authored fill height; the authored fill
        fraction and lower bound remain the initialization prescription.
        """
        count = index(count)
        prescription = (_SAMPLE_VERSION, type(particle_size).__module__, type(particle_size).__qualname__,
                        float(particle_size), count, self.metadata['interior_geometry']['sections'],
                        self.metadata['initial_region'], self.metadata['center_local_m'])
        digest = hashlib.sha256(json.dumps(prescription, sort_keys=True).encode())
        for array in (self.points, self.triangles):
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(np.ascontiguousarray(array).view(np.uint8))
        root = Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache') / 'roboevolve/fluid_samples'
        path = root / (digest.hexdigest() + '.npy')
        try:
            with path.open('rb') as stream:
                cached = np.lib.format.read_array(stream, allow_pickle=False)
            if cached.shape == (count, 3) and cached.dtype == np.float32 and cached.flags.c_contiguous:
                return cached
        except (OSError, ValueError, EOFError):
            pass  # A missing or incomplete cache is a cold start.

        points = self._sample_uncached(particle_size, count)
        try:
            _store_sample(path, points)
        except OSError:
            pass  # Sampling also works with a read-only or full cache directory.
        return points

    def _sample_uncached(self, particle_size, count):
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


ROLES = ('visual', 'rigid_collision', 'fluid_collision', 'vessel_interior')


def mesh_role(prim):
    """Nearest authored role wins; legacy attribute namespaces are just USD data."""
    while prim and not prim.IsPseudoRoot():
        for value in (prim.GetAttribute('roboevolve:role').Get(), prim.GetAttribute('lambdasim:assetRole').Get(),
                      prim.GetAttribute('ektro:role').Get(), prim.GetName().lower()):
            if value == 'sph_collision':
                return 'fluid_collision'
            if value in ROLES:
                return value
        prim = prim.GetParent()
    return None


@lru_cache(maxsize=32)
def role_paths(path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    result = {role: [] for role in ROLES}
    for prim in Usd.PrimRange(stage.GetDefaultPrim()):
        if prim.IsA(UsdGeom.Mesh) and (role := mesh_role(prim)):
            result[role].append(str(prim.GetPath()))
    return {role: tuple(paths) for role, paths in result.items()}


def geometry(stage, roots):
    """Read triangles in the default prim frame (composed transform exactly once)."""
    from pxr import UsdGeom
    from roboevolve.utils.usd_structure import schema_prims

    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
    vertices, faces, offset = [], [], 0
    for root in roots:
        for prim in schema_prims(stage.GetPrimAtPath(root), UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
            points = np.asarray(mesh.GetPointsAttr().Get())
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            if np.all(counts == 3):
                triangles = indices.reshape(-1, 3)
            else:
                starts = np.cumsum(counts) - counts
                triangles = np.concatenate([indices[np.column_stack((s, s+j, s+j+1))]
                    for j in range(1, max(counts)-1) if (s := starts[counts > j+1]).size])
            if (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (np.linalg.det(matrix[:3,:3]) < 0):
                triangles = triangles[:, ::-1]
            vertices.append(points @ matrix[:3, :3] + matrix[3, :3])
            faces.append(triangles + offset)
            offset += len(points)
    if not vertices:
        raise ValueError(f'No meshes under {roots}')
    return np.concatenate(vertices).astype(np.float32), np.concatenate(faces)


@lru_cache(maxsize=32)
def initialize_particles(container, size, count, mode='auto'):
    """auto preserves legacy section sampling for assets without an interior role."""
    count = index(count)
    if count < 1 or not np.isfinite(size) or size <= 0:
        raise ValueError('Particle count and spacing must be positive')
    if mode is None:
        return container.sample(size, count)
    if mode == 'gravity_drop':
        return _drop_column(container.metadata, size, count)
    if mode not in ('auto', 'vessel_interior'):
        raise ValueError(f'Unknown fluid initialization mode: {mode}')
    roots = role_paths(container.path)['vessel_interior']
    if not roots:
        if mode == 'auto':
            return container.sample(size, count)
        raise ValueError(f'{container.path}: missing vessel_interior mesh')
    return _sample_interior(container.path, roots, size, count)


def _drop_column(data, size, count):
    # A square column strictly inside the declared cylindrical envelope,
    # released above its floor. No interior mesh/section query is needed.
    width = int(np.floor(np.sqrt(2)*data['interior_radius_m']/size))
    if width < 1:
        raise ValueError('Drop column narrower than a particle')
    ids = np.arange(count)
    center = data['center_local_m']
    floor = data['interior_height_range_m'][0]
    points = np.column_stack((center[0]+(ids%width-(width-1)/2)*size,
                              center[1]+((ids//width)%width-(width-1)/2)*size,
                              floor+(2+ids//(width**2))*size))
    return np.ascontiguousarray(points, dtype=np.float32)


def _sample_interior(path, roots, size, count):
    import trimesh
    from pxr import Usd
    from trimesh.ray.ray_triangle import RayMeshIntersector
    mesh = trimesh.Trimesh(*geometry(Usd.Stage.Open(str(path)), roots), process=True)
    if not mesh.is_volume:
        raise ValueError(f'{path}: vessel_interior must enclose positive volume')
    low, high = mesh.bounds
    r = size/2
    axes = [np.arange(lo+r, hi, size) for lo, hi in zip(low, high)]
    xy = np.stack(np.meshgrid(*axes[:2], indexing='ij'), axis=-1).reshape(-1, 2)
    ray = RayMeshIntersector(mesh)
    rows, total = [], 0
    for z in axes[2]:
        layer = np.column_stack((xy, np.full(len(xy), z)))
        inside = layer[ray.contains_points(layer)]
        if len(inside):
            points = inside[mesh.nearest.on_surface(inside)[1] >= r-1e-9]
            rows.append(points)
            total += len(points)
            if total >= count:
                return np.ascontiguousarray(np.concatenate(rows)[:count], dtype=np.float32)
    raise ValueError(f'{path}: requested {count} particles but interior holds {total}')
