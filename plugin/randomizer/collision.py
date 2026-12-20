"""Convex-part overlap refinement for the low-frequency CPU layout sampler."""
import numpy as np
import torch
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


def transform_parts(parts, pose, scale=(1., 1., 1.)):
    matrix = pose.to_transformation_matrix()
    return tuple(None if row is None else tuple(vertices.to(matrix)*torch.as_tensor(scale).to(matrix) @ matrix[env, :3, :3].T
                       + matrix[env, :3, 3] for vertices in row)
                 for env, row in enumerate(parts))


def prism(polygon, height):
    return torch.cat(tuple(torch.cat((polygon, polygon.new_full((len(polygon), 1), z)), -1)
                           for z in height))


def actor_parts(resources, entries):
    geometries = [resources.get_collision_geometry(entry) for entry in entries]
    return tuple(None if geometry is None else geometry.vertices for geometry in geometries)


def include_parts(bbox, parts):
    """A moved link must never escape the broad-phase box used for that row."""
    result = bbox.clone()
    for env, row in enumerate(parts):
        if row is not None:
            vertices = torch.cat(row).to(result)
            result[env, 0] = torch.minimum(result[env, 0], vertices.amin(0))
            result[env, 1] = torch.maximum(result[env, 1], vertices.amax(0))
    return result


def parts_intersect(first, second, clearance=0.):
    """Intersect convex half-spaces; touching counts as collision.

    Horizontal clearance expands the first solid conservatively. No sampling,
    triangle-only intersection or component splitting can miss containment.
    """
    for a in first:
        for b in second:
            low, high = torch.maximum(a.amin(0), b.amin(0)), torch.minimum(a.amax(0), b.amax(0))
            if bool((low[:2] > high[:2] + clearance).any()) or low[2] >= high[2]-1e-6:
                continue
            ha = ConvexHull(a.detach().cpu().double().numpy()).equations
            hb = ConvexHull(b.detach().cpu().double().numpy()).equations
            ha[:, 3] -= clearance*np.linalg.norm(ha[:, :2], axis=1)
            planes = np.concatenate((ha, hb))
            result = linprog(np.zeros(3), A_ub=planes[:, :3], b_ub=-planes[:, 3],
                             bounds=[(None, None)]*3, method='highs')
            if result.status == 4:
                # Nearly parallel faces on rotated meshes can leave HiGHS
                # undecided. Solve the same half-spaces without presolve.
                result = linprog(np.zeros(3), A_ub=planes[:, :3], b_ub=-planes[:, 3],
                                 bounds=[(None, None)]*3, method='highs-ipm',
                                 options={'presolve': False})
            if result.status == 0:
                return True
            if result.status != 2:
                raise RuntimeError(f'Layout collision query failed: {result.message}')
    return False
