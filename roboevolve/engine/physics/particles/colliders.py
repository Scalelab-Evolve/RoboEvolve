"""USD collision topology and live primary-solver transforms for subsolvers."""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class CollisionMesh:
    points: torch.Tensor
    triangles: torch.Tensor


def mesh_arrays(prim):
    from pxr import UsdGeom
    import trimesh

    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        triangles, offset = [], 0
        for count in counts:
            face = indices[offset:offset+count]
            triangles.extend((face[0], face[index], face[index+1]) for index in range(1, count-1))
            offset += count
        return points, np.asarray(triangles, dtype=np.int32)
    if prim.IsA(UsdGeom.Cube):
        size = float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        mesh = trimesh.creation.box(extents=(size, size, size))
    elif prim.IsA(UsdGeom.Sphere):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()))
    elif prim.IsA(UsdGeom.Capsule):
        capsule = UsdGeom.Capsule(prim)
        mesh = trimesh.creation.capsule(height=float(capsule.GetHeightAttr().Get()),
                                        radius=float(capsule.GetRadiusAttr().Get()))
        axis = capsule.GetAxisAttr().Get()
        if axis != 'Z':
            rotation = trimesh.geometry.align_vectors((0, 0, 1), {'X': (1, 0, 0), 'Y': (0, 1, 0)}[axis])
            mesh.apply_transform(rotation)
    else:
        raise ValueError(f'Unsupported particle collision shape {prim.GetPath()}: {prim.GetTypeName()}')
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)


class CollisionScene:
    def __init__(self, stage, env_paths, origins, primary_source, *, exclude, roots=()):
        from pxr import UsdGeom, UsdPhysics
        from roboevolve.utils.usd_structure import schema_prims

        self.source, self.origins = primary_source, origins
        frame = primary_source.read()
        cache = UsdGeom.XformCache()
        body_indices = {name: row for row, name in enumerate(frame.layout.transform_ids)}
        self.meshes, self.indices, self.static_poses = [], [], []
        for env_path, origin, excluded in zip(env_paths, origins, exclude):
            meshes, indices, poses = [], [], []
            for prim in schema_prims(stage.GetPrimAtPath(env_path), UsdPhysics.CollisionAPI, proxies=True):
                path = str(prim.GetPath())
                if path == excluded or path.startswith(excluded+'/'):
                    continue
                if roots and not any(path == env_path+'/'+root or path.startswith(env_path+'/'+root+'/') for root in roots):
                    continue
                if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    continue
                points, triangles = mesh_arrays(prim)
                body = prim
                while body.IsValid() and str(body.GetPath()) not in body_indices:
                    body = body.GetParent()
                world = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float32).T
                if body.IsValid():
                    matrix = np.asarray(cache.GetLocalToWorldTransform(body), dtype=np.float32).T
                    local = np.linalg.inv(matrix) @ world
                    indices.append(body_indices[str(body.GetPath())])
                else:
                    matrix, local = world, np.eye(4, dtype=np.float32)
                    indices.append(-1)
                points = points @ local[:3, :3].T + local[:3, 3]
                meshes.append(CollisionMesh(torch.from_numpy(points.copy()), torch.from_numpy(triangles)))
                pose = torch.tensor(matrix, device=origins.device)
                pose[:3, 3] -= origin
                poses.append(pose)
            self.meshes.append(tuple(meshes))
            self.indices.append(tuple(indices))
            self.static_poses.append(torch.stack(poses) if poses else torch.empty((0, 4, 4), device=origins.device))
        if len({len(row) for row in self.meshes}) != 1:
            raise ValueError('Particle actor batches require matching collision-shape counts across envs')
        self.static_poses = torch.stack(self.static_poses)

    def poses(self):
        frame = self.source.read()
        frame.ready.wait()
        poses = self.static_poses.clone()
        for env, row in enumerate(self.indices):
            for shape, index in enumerate(row):
                if index >= 0:
                    poses[env, shape] = frame.transforms[index]
                    poses[env, shape, :3, 3] -= self.origins[env]
        return poses
