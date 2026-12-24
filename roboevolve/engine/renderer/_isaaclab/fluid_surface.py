"""Reconstruct a render-only liquid surface from the common particle frame."""
import torch
import warp as wp


@wp.kernel
def _splat(positions: wp.array(dtype=wp.vec3), lower: wp.vec3, spacing: float,
           radius: float, half: int, field: wp.array(dtype=float, ndim=3)):
    particle, dx, dy, dz = wp.tid()
    center = positions[particle]
    cell = (center - lower) / spacing
    i = int(wp.floor(cell[0])) + dx - half
    j = int(wp.floor(cell[1])) + dy - half
    k = int(wp.floor(cell[2])) + dz - half
    if i >= 0 and j >= 0 and k >= 0 and i < field.shape[0] and j < field.shape[1] and k < field.shape[2]:
        delta = lower + spacing * wp.vec3(float(i), float(j), float(k)) - center
        weight = wp.max(0.0, 1.0 - wp.dot(delta, delta) / (radius * radius))
        wp.atomic_add(field, i, j, k, weight * weight * weight)


def _empty_surface(positions):
    return positions[:0], positions.new_empty((0, 3), dtype=torch.int64), positions[:0]


def liquid_mesh(positions, particle_spacing):
    """Return a smoothed iso-surface; particle positions and physics stay unchanged."""
    if not len(positions):
        return _empty_surface(positions)
    radius = 1.6 * particle_spacing
    lower = positions.amin(0) - radius
    upper = positions.amax(0) + radius
    # Keep work bounded when a few drops spread far from the main volume.
    spacing = max(.5 * particle_spacing, float((upper - lower).max()) / 255.)
    shape = tuple((torch.ceil((upper - lower) / spacing).to(torch.int64) + 1).tolist())
    upper = lower + positions.new_tensor(shape).sub(1) * spacing
    field = wp.zeros(shape, dtype=float, device=str(positions.device))
    half = int(radius / spacing) + 1
    wp.launch(_splat, dim=(len(positions), 2 * half + 1, 2 * half + 1, 2 * half + 1),
              inputs=[wp.from_torch(positions.contiguous(), dtype=wp.vec3), wp.vec3(*lower.tolist()),
                      spacing, radius, half, field], device=field.device)
    surface = wp.MarchingCubes(*shape, domain_bounds_lower_corner=tuple(lower.tolist()),
                               domain_bounds_upper_corner=tuple(upper.tolist()))
    surface.surface(field, .65)
    if not surface.verts.size:
        return _empty_surface(positions)
    vertices = wp.to_torch(surface.verts)
    faces = wp.to_torch(surface.indices).reshape(-1, 3).to(torch.int64)[:, [0, 2, 1]]
    # A positive/negative smoothing pair removes voxel ridges with little shrinkage.
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = torch.cat((edges, edges.flip(1)))
    degree = torch.bincount(edges[:, 0], minlength=len(vertices)).to(vertices).clamp_min(1)[:, None]
    for weight in (.5, -.53):
        neighbors = torch.zeros_like(vertices).index_add_(0, edges[:, 0], vertices[edges[:, 1]])
        vertices = vertices + weight * (neighbors / degree - vertices)
    triangles = vertices[faces]
    face_normals = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = torch.zeros_like(vertices)
    for corner in range(3):
        normals.index_add_(0, faces[:, corner], face_normals)
    normals = torch.nn.functional.normalize(normals, dim=-1)
    return vertices, faces, normals


class LiquidSurfaceWriter:
    def __init__(self, stage, path, particle_spacing, bounds=None):
        from pxr import UsdGeom
        self.mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        self.particle_spacing = particle_spacing
        self.bounds = torch.tensor(list(map(tuple, bounds))) if bounds is not None else None

    def write(self, particles):
        from pxr import Vt, UsdGeom
        if self.bounds is not None:
            self.bounds = self.bounds.to(particles)
            low, high = self.bounds
            particles = particles[((particles >= low) & (particles <= high)).all(dim=1)]
        vertices, faces, normals = liquid_mesh(particles, self.particle_spacing)
        points = Vt.Vec3fArray.FromNumpy(vertices.cpu().numpy())
        self.mesh.GetPointsAttr().Set(points)
        if len(points):
            self.mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
        else:
            self.mesh.GetExtentAttr().Clear()
        self.mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(torch.full((len(faces),), 3, dtype=torch.int32).numpy()))
        self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.to(torch.int32).cpu().numpy().reshape(-1)))
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.cpu().numpy()))
        self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
