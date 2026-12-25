"""Read conservative convex collision parts; no placement policy or native state.

Parts stay separate across links/colliders. A concave mesh is conservatively
enclosed by its hull, never split into components that could omit a cooked hull.
"""
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from roboevolve.utils.pose import Pose


@dataclass(frozen=True)
class CollisionGeometry:
    vertices: tuple[torch.Tensor, ...]
    links: tuple[str, ...]
    initial_poses: torch.Tensor

    def transformed(self, poses=None):
        poses = self.initial_poses[None] if poses is None else poses
        matrix = Pose(poses.reshape(-1, 7)).to_transformation_matrix().reshape(*poses.shape[:2], 4, 4)
        return tuple(torch.einsum('nij,kj->nki', matrix[:, i, :3, :3], vertices.to(matrix))
                     + matrix[:, i, None, :3, 3] for i, vertices in enumerate(self.vertices))


def box_vertices(bounds):
    indices = torch.tensor([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    return torch.as_tensor(bounds)[indices, torch.arange(3)]


def _convex_vertices(vertices):
    vertices = np.unique(vertices, axis=0)
    # A zero-volume collider cannot be represented as a solid convex polytope.
    # Its caller retains the aggregate bbox instead of dropping this collider.
    if len(vertices) < 4 or np.linalg.matrix_rank(vertices-vertices[0]) < 3:
        return None
    return torch.tensor(vertices[ConvexHull(vertices).vertices], dtype=torch.float32)


def usd_collision_geometry(stage, root_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims
    root = stage.GetPrimAtPath(root_path)
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    vertices = []
    for prim in schema_prims(root, UsdPhysics.CollisionAPI):
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        elif prim.IsA(UsdGeom.Boundable):
            extent = UsdGeom.Boundable(prim).ComputeExtent(Usd.TimeCode.Default())
            points = box_vertices(np.asarray(extent)).numpy()
        else:
            return None
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * inverse)
        hull = _convex_vertices(points @ transform[:3, :3] + transform[3, :3])
        if hull is None:
            return None
        vertices.append(hull)
    if not vertices:
        return None
    return CollisionGeometry(tuple(vertices), ('',)*len(vertices),
                             torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]).repeat(len(vertices), 1))


@cache
def link_collision_vertices(path, *links):
    """Read the collision vertices of each USD link in its own frame."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(path))
    return tuple(torch.cat(usd_collision_geometry(stage, link).vertices) for link in links)


def _origin(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        matrix[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return matrix


def urdf_collision_geometry(spec):
    """Use the full collision URDF and configured joints, including torso/fingers."""
    import trimesh
    path = Path(spec['urdf_path'])
    tree = ET.parse(path).getroot()
    children = {joint.find('child').get('link') for joint in tree.findall('joint')}
    root, = [link.get('name') for link in tree.findall('link') if link.get('name') not in children]
    frames = {root: np.eye(4)}
    pending = list(tree.findall('joint'))
    while pending:
        ready = [joint for joint in pending if joint.find('parent').get('link') in frames]
        if not ready:
            raise ValueError('Collision URDF joints must form a tree')
        for joint in ready:
            motion = np.eye(4)
            kind = joint.get('type')
            if kind != 'fixed':
                value = spec['joint_positions'][joint.get('name')]
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                if kind in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis*value).as_matrix()
                elif kind == 'prismatic':
                    motion[:3, 3] = axis*value
                else:
                    raise ValueError(f'Unsupported collision URDF joint: {kind}')
            frames[joint.find('child').get('link')] = frames[joint.find('parent').get('link')] @ _origin(joint.find('origin')) @ motion
            pending.remove(joint)
    vertices, links, poses = [], [], []
    for link in tree.findall('link'):
        name = link.get('name')
        for collider in link.findall('collision'):
            shape, = list(collider.find('geometry'))
            if shape.tag == 'mesh':
                filename = shape.get('filename')
                if filename.startswith('package://'):
                    package, relative = filename.removeprefix('package://').split('/', 1)
                    mesh_path = Path(spec['packages'][package])/relative
                else:
                    mesh_path = path.parent/filename
                mesh = trimesh.load(mesh_path, force='mesh', process=False)
                points = mesh.vertices*np.fromstring(shape.get('scale', '1 1 1'), sep=' ')
            else:
                if shape.tag == 'box':
                    half = np.fromstring(shape.get('size'), sep=' ')/2
                elif shape.tag == 'sphere':
                    half = np.repeat(float(shape.get('radius')), 3)
                elif shape.tag in ('cylinder', 'capsule'):
                    radius = float(shape.get('radius'))
                    half = np.array([radius, radius, float(shape.get('length'))/2 + (radius if shape.tag == 'capsule' else 0.)])
                else:
                    raise ValueError(f'Unsupported collision URDF geometry: {shape.tag}')
                points = box_vertices(np.stack((-half, half))).numpy()
            transform = _origin(collider.find('origin'))
            hull = _convex_vertices(points @ transform[:3, :3].T + transform[:3, 3])
            if hull is None:
                raise ValueError(f'Collision URDF has a zero-volume collider: {name}')
            vertices.append(hull)
            links.append(name)
            poses.append(frames[name])
    return CollisionGeometry(tuple(vertices), tuple(links),
                             Pose.from_matrix(torch.tensor(np.array(poses), dtype=torch.float32))[:])
