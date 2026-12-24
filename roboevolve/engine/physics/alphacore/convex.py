"""Explicit convex proxy compilation for affine-body debug scenes.

Visual USD assets remain separate. This is a uniform-density convex proxy,
not a general USD physics importer or calibrated rigid-body model.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ConvexMesh:
    points: object
    triangles: object
    volume: float
    first_moment: object
    second_moment: object


def convex_mesh(points):
    import numpy as np
    from scipy.spatial import ConvexHull

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Convex input must be finite points [N,3]")
    hull = ConvexHull(points)
    triangles = hull.simplices.copy()
    corners = points[triangles]
    normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    flip = (normals*hull.equations[:, :3]).sum(-1) < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    a, b, c = np.moveaxis(points[triangles], 1, 0)
    volumes = np.einsum('ij,ij->i', a, np.cross(b, c))/6
    volume = float(volumes.sum())
    if volume <= 1e-12:
        raise ValueError("Convex body must enclose positive volume")
    total = a+b+c
    first = np.einsum('i,ij->j', volumes, total)/4
    second = np.einsum('i,ij,ik->jk', volumes, total, total)
    for corner in (a, b, c):
        second += np.einsum('i,ij,ik->jk', volumes, corner, corner)
    second /= 20
    indices, inverse = np.unique(triangles, return_inverse=True)
    return ConvexMesh(points[indices].astype(np.float32), inverse.reshape(-1, 3).astype(np.int32),
                      volume, first/volume, second/volume)


def usd_convex_mesh(path):
    """Read metric Z-up USD into a convex proxy in the default prim's frame."""
    import numpy as np
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if stage is None or not stage.GetDefaultPrim():
        raise ValueError(f"USD asset has no default prim: {path}")
    if UsdGeom.GetStageUpAxis(stage) != 'Z' or abs(UsdGeom.GetStageMetersPerUnit(stage)-1.) > 1e-8:
        raise ValueError("Convex debug importer requires metre units and Z-up")
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    root_inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    parts = []
    from roboevolve.utils.usd_structure import schema_prims
    for prim in schema_prims(root, UsdGeom.Mesh, proxies=True):
        matrix = np.array(cache.GetLocalToWorldTransform(prim)*root_inverse)
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        parts.append(points@matrix[:3, :3]+matrix[3, :3])
    if not parts:
        raise ValueError(f"USD asset contains no meshes: {path}")
    return convex_mesh(np.concatenate(parts))


def compile_affine_scene(bodies, *, device, friction=.5):
    """Compile (id, mesh, matrix, mass-or-None) rows; None denotes a fixed body."""
    import numpy as np
    import ektro as ek
    from solid_dynamics.ipc import AffineBodyMassProperties, AffineBodySet, AffineSurface, IPCProblemBuilder

    builder = IPCProblemBuilder(device=device)
    material = builder.contact_materials.create('surface')
    group = builder.collision_groups.create('objects')
    builder.collision_filter.enable(group, group)
    builder.contact_pairs.set_default(friction_coefficient=friction)
    builder.contact_pairs.set(material, material, friction_coefficient=friction)
    array = lambda values, dtype: ek.array(np.asarray(values), dtype=dtype, device=device)
    ids = []
    for name, mesh, matrix, mass in bodies:
        if name in ids:
            raise ValueError(f"Duplicate body ID: {name}")
        ids.append(name)
        matrix = np.asarray(matrix, dtype=np.float32)
        q = np.concatenate((matrix[None, :3, 3], matrix[:3, :3]), axis=0)[None]
        kwargs = {}
        if mass is not None:
            if mass <= 0:
                raise ValueError("Dynamic body mass must be positive")
            kwargs = dict(
                mass_properties=AffineBodyMassProperties(
                    mass=array([mass], ek.float32), first_moment=array([mass*mesh.first_moment], ek.vec3),
                    second_moment=array([mass*mesh.second_moment], ek.mat33)),
                volume=array([mesh.volume], ek.float32), shape_stiffness=array([1e8], ek.float32))
        builder.add_affine_bodies(name, AffineBodySet(
            surface=AffineSurface(local_positions=array(mesh.points, ek.vec3),
                triangles=array(mesh.triangles, ek.int32), body_ids=array(np.zeros(len(mesh.points)), ek.int32),
                contact_thickness=array(np.full(len(mesh.points), .0005), ek.float32)),
            motion_type='fixed' if mass is None else 'dynamic', initial_q=array(q, ek.vec3),
            contact_material=material, collision_group=group, **kwargs))
    return builder.build(), tuple(ids)
