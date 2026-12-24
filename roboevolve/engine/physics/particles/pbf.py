"""GPU position-based liquid in independent local scenes with moving mesh boundaries."""

import math

import numpy as np
import torch
import warp as wp

from .mpm import INACTIVE_PARTICLE_Z, WATER_SPACING
from roboevolve.utils.pose import Pose


@wp.struct
class DistanceField:
    origin: wp.vec3
    pitch: float
    sdf: wp.array3d(dtype=float)


@wp.kernel(enable_backward=False)
def _sample_mesh(mesh: wp.uint64, field: DistanceField):
    i, j, k = wp.tid()
    x = field.origin + field.pitch * wp.vec3(float(i), float(j), float(k))
    # The closest normal can flip at equally distant facets of a thin solid.
    q = wp.mesh_query_point_sign_winding_number(mesh, x, 1.0e6)
    d = x - wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    field.sdf[i, j, k] = wp.length(d) * q.sign


@wp.func
def _project(field: DistanceField, p: wp.vec3, radius: float):
    # Differentiate the trilinear interpolant of signed distance in body space.
    u = (p - field.origin) / field.pitch
    s = field.sdf
    if (
        u[0] < 0.0
        or u[1] < 0.0
        or u[2] < 0.0
        or u[0] >= float(s.shape[0] - 1)
        or u[1] >= float(s.shape[1] - 1)
        or u[2] >= float(s.shape[2] - 1)
    ):
        return wp.vec3(0.0)
    i, j, k = int(u[0]), int(u[1]), int(u[2])
    a = s[i, j, k]
    if a > radius + field.pitch * 1.733:
        return wp.vec3(0.0)
    b, c, d = s[i + 1, j, k], s[i, j + 1, k], s[i + 1, j + 1, k]
    e, f, g, h = s[i, j, k + 1], s[i + 1, j, k + 1], s[i, j + 1, k + 1], s[i + 1, j + 1, k + 1]
    x, y, z = u[0] - float(i), u[1] - float(j), u[2] - float(k)
    ab, cd, ef, gh = wp.lerp(a, b, x), wp.lerp(c, d, x), wp.lerp(e, f, x), wp.lerp(g, h, x)
    lo, hi = wp.lerp(ab, cd, y), wp.lerp(ef, gh, y)
    depth = radius - wp.lerp(lo, hi, z)
    if depth <= 0.0:
        return wp.vec3(0.0)
    dx = wp.lerp(wp.lerp(b - a, d - c, y), wp.lerp(f - e, h - g, y), z)
    normal = wp.vec3(dx, wp.lerp(cd - ab, gh - ef, z), hi - lo)
    return wp.normalize(normal) * depth


@wp.kernel(enable_backward=False)
def _interpolate(
    start: wp.array(dtype=wp.transform),
    end: wp.array(dtype=wp.transform),
    alpha: float,
    bodies: wp.array(dtype=wp.transform),
):
    i = wp.tid()
    v = wp.lerp(wp.transform_get_translation(start[i]), wp.transform_get_translation(end[i]), alpha)
    a = wp.transform_get_rotation(start[i])
    b = wp.transform_get_rotation(end[i])
    if wp.dot(a, b) < 0.0:
        b = -b
    bodies[i] = wp.transform(v, wp.normalize(a * (1.0 - alpha) + b * alpha))


@wp.func
def _contact(
    p: wp.vec3, bodies: wp.array(dtype=wp.transform), fields: wp.array(dtype=DistanceField),
    radius: float, base: int,
):
    pos = p
    for i in range(fields.shape[0]):
        t = bodies[base + i]
        local = wp.transform_point(wp.transform_inverse(t), pos)
        delta = _project(fields[i], local, radius)
        pos += wp.transform_vector(t, delta)
    return wp.vec3(pos[0], pos[1], wp.max(radius, pos[2]))


@wp.kernel(enable_backward=False)
def _settle(
    x: wp.array(dtype=wp.vec3),
    bodies: wp.array(dtype=wp.transform),
    fields: wp.array(dtype=DistanceField),
    radius: float,
):
    i = wp.tid()
    p = x[i]
    corrected = _contact(p, bodies, fields, radius, 0)
    # A fill sampled only against the source can overlap a second solid.
    # Resolve intersecting contacts before integration instead of accelerating
    # a trapped particle through a wall on the first substep.
    if (
        wp.length(_contact(corrected, bodies, fields, radius, 0) - corrected) > radius * 0.1
        or wp.length(corrected - p) > radius
    ):
        for k in range(1, 41):
            candidate = p + wp.vec3(0.0, 0.0, radius * float(k))
            if wp.length(_contact(candidate, bodies, fields, radius, 0) - candidate) < radius * 0.01:
                corrected = candidate
                break
    x[i] = corrected


@wp.kernel(enable_backward=False)
def _predict(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    bodies: wp.array(dtype=wp.transform),
    fields: wp.array(dtype=DistanceField),
    dt: float,
    radius: float,
    predicted: wp.array(dtype=wp.vec3),
    previous: wp.array(dtype=wp.transform),
    viscosity: float,
    groups: wp.array(dtype=int),
):
    i = wp.tid()
    base = groups[i] * fields.shape[0]
    velocity = v[i]
    for j in range(fields.shape[0]):
        local = wp.transform_point(wp.transform_inverse(previous[base + j]), x[i])
        offset = _project(fields[j], local, radius * 3.0)
        depth = wp.length(offset)
        if depth > 0.0:
            wall = (wp.transform_point(bodies[base + j], local) - x[i]) / dt
            velocity = wp.lerp(velocity, wall, viscosity * wp.min(1.0, depth / (2.0 * radius)))
    p = x[i] + dt * (velocity + wp.vec3(0.0, 0.0, -9.81 * dt))
    predicted[i] = _contact(p, bodies, fields, radius, base)


@wp.kernel(enable_backward=False)
def _multipliers(
    grid: wp.uint64, points: wp.array(dtype=wp.vec3), spacing: float, rest: float, multiplier: wp.array(dtype=float),
    groups: wp.array(dtype=int),
):
    # Poly6 in units of the original sample pitch. Support radius is two pitches.
    i = wp.hash_grid_point_id(grid, wp.tid())
    p = points[i]
    density = float(1.0)
    norm_sq = float(0.0)
    total = wp.vec3(0.0)
    query = wp.hash_grid_query(grid, p, spacing * 2.0, groups[i])
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if j != i:
            r = (p - points[j]) / spacing
            w = wp.max(0.0, 1.0 - 0.25 * wp.dot(r, r))
            density += w * w * w
            grad = (-1.5 * w * w / rest) * r
            total += grad
            norm_sq += wp.dot(grad, grad)
    # Free surfaces must not attract particles across an air gap.
    error = wp.max(0.0, density / rest - 1.0)
    multiplier[i] = -error / (0.05 + norm_sq + wp.dot(total, total))


@wp.kernel(enable_backward=False)
def _correct(
    grid: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    multiplier: wp.array(dtype=float),
    bodies: wp.array(dtype=wp.transform),
    fields: wp.array(dtype=DistanceField),
    spacing: float,
    rest: float,
    result: wp.array(dtype=wp.vec3),
    groups: wp.array(dtype=int),
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    p = points[i]
    change = wp.vec3(0.0)
    query = wp.hash_grid_query(grid, p, spacing * 2.0, groups[i])
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if j != i:
            r = (p - points[j]) / spacing
            w = wp.max(0.0, 1.0 - 0.25 * wp.dot(r, r))
            length = wp.length(r)
            # Poly6 has zero gradient at the origin. Repel close pairs
            # before they collapse into a single sample.
            separation = 0.45 * wp.max(0.0, 0.72 - length) / wp.max(1.0e-6, length)
            change += (separation - 1.5 * (multiplier[i] + multiplier[j]) * w * w / rest) * r
    change *= spacing * wp.min(0.65, 0.25 / wp.max(1.0e-8, wp.length(change)))
    result[i] = _contact(p + change, bodies, fields, spacing * 0.5, groups[i] * fields.shape[0])


@wp.kernel(enable_backward=False)
def _static_contact(
    mesh: wp.uint64, old: wp.array(dtype=wp.vec3), new: wp.array(dtype=wp.vec3), radius: float
):
    """Sweep against two-sided scene triangles. Open counters have no reliable inside sign."""
    i = wp.tid()
    p = new[i]
    motion = p - old[i]
    distance = wp.length(motion)
    if distance > 1.0e-8:
        direction = motion / distance
        hit = wp.mesh_query_ray(mesh, old[i], direction, distance)
        if hit.result:
            normal = hit.normal
            if wp.dot(normal, direction) > 0.0:
                normal = -normal
            # Retain the tangential component of the predicted displacement.
            p += normal * (radius - wp.dot(normal, motion - direction * hit.t))
    closest = wp.mesh_query_point_no_sign(mesh, p, radius)
    if closest.result:
        surface = wp.mesh_eval_position(mesh, closest.face, closest.u, closest.v)
        delta = p - surface
        if wp.length(delta) > 1.0e-8:
            p = surface + radius * wp.normalize(delta)
    new[i] = p


@wp.kernel(enable_backward=False)
def _integrate(
    grid: wp.uint64,
    old: wp.array(dtype=wp.vec3),
    new: wp.array(dtype=wp.vec3),
    dt: float,
    spacing: float,
    viscosity: float,
    air_drag: float,
    v: wp.array(dtype=wp.vec3),
    invalid: wp.array(dtype=int),
    groups: wp.array(dtype=int),
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    p = new[i]
    delta = p - old[i]
    weight = float(1.0)
    smooth = delta
    query = wp.hash_grid_query(grid, p, spacing * 2.0, groups[i])
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if j != i:
            r = (p - new[j]) / spacing
            w = wp.max(0.0, 1.0 - 0.25 * wp.dot(r, r))
            weight += w * w * w
            smooth += (new[j] - old[j]) * (w * w * w)
    vel = wp.lerp(delta, smooth / weight, viscosity) / dt
    if not wp.isfinite(vel) or not wp.isfinite(p):
        wp.atomic_max(invalid, 0, 2)
        vel = wp.vec3(0.0)
    elif wp.length(vel) > 6.0:
        wp.atomic_max(invalid, 0, 1)
        vel = wp.vec3(0.0)
    elif weight == 1.0:
        # A detached droplet has no neighbours within the smoothing radius.
        # Integrate quadratic drag exactly, after validating the raw velocity.
        vel = vel / (1.0 + dt * air_drag * wp.length(vel))
    v[i] = vel


def _field(mesh, device, pitch):
    vertices = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
    indices = np.asarray(mesh.indices, dtype=np.int32).reshape(-1)
    geometry = wp.Mesh(
        wp.array(vertices, dtype=wp.vec3, device=device),
        wp.array(indices, dtype=int, device=device),
        support_winding_number=True,
    )
    field = DistanceField()
    field.origin = wp.vec3(*(vertices.min(axis=0) - 3 * pitch))
    field.pitch = pitch
    shape = tuple(int(n) for n in np.ceil(np.ptp(vertices, axis=0) / pitch) + 7)
    field.sdf = wp.empty(shape, dtype=float, device=device)
    wp.launch(_sample_mesh, shape, inputs=[geometry.id, field], device=device)
    return field


class ParticleBoundaries:
    """Share immutable vessel fields and a static scene BVH across fills and environments."""

    def __init__(self, vessel_meshes, fixed_meshes, device):
        import newton

        cache = {}
        self.vessels = []
        for source in vessel_meshes.values():
            if source not in cache:
                (mesh,) = source.meshes(newton.Mesh)
                cache[source] = _field(mesh, device, 0.001)
            self.vessels.append(cache[source])
        self.fields = wp.array(self.vessels, dtype=DistanceField, device=device)
        self.static = None
        if fixed_meshes:
            vertices, indices = [], []
            offset = 0
            for source in fixed_meshes:
                for mesh in source.meshes(newton.Mesh):
                    points = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
                    vertices.append(points)
                    indices.append(np.asarray(mesh.indices, dtype=np.int32).reshape(-1) + offset)
                    offset += len(points)
            self.static = wp.Mesh(
                wp.array(np.concatenate(vertices), dtype=wp.vec3, device=device),
                wp.array(np.concatenate(indices), dtype=int, device=device),
            )


class _PBFKernels:
    """Shared device kernels. Each group indexes a contiguous block of vessel poses."""

    def _allocate(self, count, num_bodies):
        self.grid = wp.HashGrid(64, 64, 64, device=self.device)
        self.grid.reserve(count)
        self.bodies = wp.empty(num_bodies, dtype=wp.transform, device=self.device)
        self.prior = wp.empty_like(self.bodies)
        self.multiplier = wp.empty(count, dtype=float, device=self.device)
        self.work = [wp.empty(count, dtype=wp.vec3, device=self.device) for _ in range(2)]
        self.invalid = wp.zeros(1, dtype=int, device=self.device)
        self.invalid_flag = wp.to_torch(self.invalid)

    def _advance(self, dt, steps):
        n, h = self.count, dt / steps
        viscosity = min(0.6, 6.0 * self.kinematic_viscosity * h / self.spacing**2)
        wp.copy(self.prior, self.start)
        for step in range(1, steps + 1):
            wp.launch(_interpolate, len(self.bodies), inputs=[self.start, self.end, step / steps, self.bodies])
            pred, other = self.predicted, self.other
            wp.launch(
                _predict,
                n,
                inputs=[
                    self.x,
                    self.v,
                    self.bodies,
                    self.fields,
                    h,
                    self.spacing * 0.5,
                    pred,
                    self.prior,
                    viscosity,
                    self.groups,
                ],
            )
            self.grid.build(pred, self.spacing * 2.0, groups=self.groups)
            # Warp's HashGrid.build copies a shared host descriptor. Capture
            # only the device kernels so independent grids cannot alias it.
            key = (h, self.iterations)
            if not self.use_step_graph or key != self._graph_key:
                self._constraints(pred, other, h, viscosity)
                self._graph_key, self._step_graph = key, None
            else:
                if self._step_graph is None:
                    with wp.ScopedCapture(stream=self.stream) as capture:
                        self._constraints(pred, other, h, viscosity)
                    self._step_graph = capture.graph
                wp.capture_launch(self._step_graph, stream=self.stream)
            wp.copy(self.prior, self.bodies)

    def _constraints(self, pred, other, h, viscosity):
        n = self.count
        for _ in range(self.iterations):
            wp.launch(_multipliers, n, inputs=[self.grid.id, pred, self.spacing, self.rest, self.multiplier, self.groups])
            wp.launch(
                _correct,
                n,
                inputs=[
                    self.grid.id,
                    pred,
                    self.multiplier,
                    self.bodies,
                    self.fields,
                    self.spacing,
                    self.rest,
                    other,
                    self.groups,
                ],
            )
            pred, other = other, pred
        if self.boundaries.static is not None:
            wp.launch(
                _static_contact, n, inputs=[self.boundaries.static.id, self.x, pred, self.spacing * 0.5]
            )
        wp.launch(
            _integrate, n,
            inputs=[self.grid.id, self.x, pred, h, self.spacing, viscosity, self.air_drag, self.v, self.invalid, self.groups],
        )
        wp.copy(self.x, pred)


class PositionBasedFluid(_PBFKernels):
    """One homogeneous liquid in moving closed shells, in environment coordinates."""

    particle_water = True
    spacing = WATER_SPACING

    def __init__(
        self,
        origins,
        poses,
        vessel_meshes,
        fixed_meshes,
        fills,
        *,
        density,
        viscosity,
        fill_counts=None,
        packing_fraction=None,
        iterations=3,
        step_limit=1 / 600,
        boundaries=None,
    ):
        if len(origins) != 1 or len(fills) != 1:
            raise ValueError("Each PBF system requires one environment and one fill")
        if origins.device.type != "cuda" or origins.dtype != torch.float32:
            raise ValueError("PBF requires CUDA float32 local poses")
        if not all(math.isfinite(value) for value in (density, viscosity, step_limit)):
            raise ValueError("PBF material and timestep must be finite")
        if packing_fraction is not None and not 0.0 < packing_fraction <= 1.0:
            raise ValueError("Invalid PBF packing fraction")
        if density <= 0.0 or viscosity < 0.0 or iterations < 1 or step_limit <= 0.0:
            raise ValueError("Invalid PBF material or timestep")
        self.origins, self.poses = origins, poses
        self.vessels = tuple(vessel_meshes)
        (self.source,) = fills
        self.frame = self.vessels.index(self.source)
        self.fills = {self.source: torch.as_tensor(fills[self.source], device=origins.device, dtype=torch.float32)}
        self.particle_count = n = len(self.fills[self.source])
        self.fill_slices = {self.source: slice(0, n)}
        self.revision = self.retries = self.regrids = 0
        self.failures = {}
        self.step_limit, self.iterations = step_limit, iterations
        self.use_step_graph = True
        self._step_graph = self._graph_key = None
        self.device = wp.get_device(str(origins.device))
        self.stream = wp.Stream(self.device)
        self.torch_stream = wp.stream_to_torch(self.stream)
        self.positions = origins.new_empty((1, n, 3))
        self.velocities = torch.zeros_like(self.positions)
        self.flags = origins.new_zeros((1, n), dtype=torch.int32)
        self.previous_poses = origins.new_empty((1, len(self.vessels), 7))
        self.target = torch.empty_like(self.previous_poses)
        self._rest = None
        self.kinematic_viscosity = viscosity / density
        # Equivalent sphere of one sample volume. Approximate room air at
        # 1.2 kg/m^3 and use a constant sphere drag coefficient of 0.47.
        diameter = self.spacing * (6.0 / math.pi) ** (1.0 / 3.0)
        self.air_drag = 3.0 * 0.47 * 1.2 / (4.0 * density * diameter)
        # Normalize the poly6 kernel against the cubic sampling lattice.
        self.rest = (packing_fraction if packing_fraction is not None else 1.0) * sum(
            (1.0 - (x * x + y * y + z * z) * 0.25) ** 3
            for x in range(-1, 2)
            for y in range(-1, 2)
            for z in range(-1, 2)
        )
        with wp.ScopedStream(self.stream):
            self.boundaries = boundaries or ParticleBoundaries(vessel_meshes, fixed_meshes, self.device)
            self.fields = self.boundaries.fields
            self.start = wp.from_torch(self.previous_poses[0], dtype=wp.transform)
            self.end = wp.from_torch(self.target[0], dtype=wp.transform)
        # A batched fill only needs its own grid when stepped independently
        # or when a failed batch is retried with per-fill subdivision.
        self.grid = None
        torch.cuda.current_stream(self.origins.device).wait_stream(self.torch_stream)
        self.reset(fill_counts=fill_counts or {self.source: [n]})

    def initial_fill_counts(self, name, env_ids=None):
        if name != self.source:
            raise KeyError(name)
        values = self.flags.new_tensor([self.count], dtype=torch.long)
        return values if env_ids is None else values[list(env_ids)]

    def reset(self, env_ids=None, *, fill_counts=None):
        if env_ids is not None and 0 not in env_ids:
            return
        if fill_counts is not None:
            (count,) = fill_counts[self.source]
            if not isinstance(count, (int, np.integer)) or not 0 <= count <= self.particle_count:
                raise ValueError("Invalid PBF fill count")
            self.count = int(count)
            self.flags.zero_()
            self.flags[:, : self.count] = 1
            self._rest = None
            self._step_graph = self._graph_key = None
            if self.count:
                self.x = wp.from_torch(self.positions[0, : self.count], dtype=wp.vec3)
                self.v = wp.from_torch(self.velocities[0, : self.count], dtype=wp.vec3)
        self.target.copy_(self.poses())
        if not self._valid_poses():
            self.failures[0] = "Invalid PBF vessel transform at reset"
            return
        self.previous_poses.copy_(self.target)
        if self._rest is None:
            pose = Pose(self.previous_poses[:, self.frame])
            self.positions.copy_(self.fills[self.source] @ pose.R.transpose(-1, -2) + pose.p[:, None])
            self.positions[:, self.count :] = self.positions.new_tensor([0.0, 0.0, INACTIVE_PARTICLE_Z])
            self.velocities.zero_()
            if self.count:
                # Resolve initial mesh overlap without converting it into launch velocity.
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.origins.device))):
                    wp.launch(_settle, self.count, inputs=[self.x, self.start, self.fields, self.spacing * 0.5])
        else:
            self.positions.copy_(self._rest[0])
            self.velocities.copy_(self._rest[1])
        self.failures.clear()
        self.revision += 1

    def update_reset_state(self, env_ids):
        if 0 in env_ids:
            self._rest = self.positions.clone(), self.velocities.clone()

    def _valid_poses(self):
        norm_sq = self.target[..., 3:].square().sum(-1)
        return bool(self.target.isfinite().all() & ((norm_sq - 1.0).abs() < 0.01).all())

    def step(self, dt):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("Invalid PBF timestep")
        if self.failures or not self.count:
            return
        self.target.copy_(self.poses())
        if not self._valid_poses():
            self.failures[0] = "Invalid PBF vessel transform"
            return
        steps = max(1, math.ceil(dt / self.step_limit - 1.0e-6))
        caller = torch.cuda.current_stream(self.origins.device)
        self.torch_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.stream):
                if self.grid is None:
                    self._allocate(self.particle_count, len(self.vessels))
                    self.group_ids = wp.zeros(self.particle_count, dtype=int, device=self.device)
                    self.backup = torch.empty_like(self.positions), torch.empty_like(self.velocities)
                self.groups = self.group_ids[: self.count]
                self.predicted, self.other = (buffer[: self.count] for buffer in self.work)
                self.backup[0].copy_(self.positions)
                self.backup[1].copy_(self.velocities)
                for factor in (1, 2, 4):
                    self.invalid.zero_()
                    self._advance(dt, steps * factor)
                    failure = int(self.invalid_flag[0])
                    if not failure:
                        self.previous_poses.copy_(self.target)
                        self.revision += 1
                        return
                    self.positions.copy_(self.backup[0])
                    self.velocities.copy_(self.backup[1])
                    self.retries += 1
                reason = "nonfinite particle state" if failure == 2 else "particle speed exceeded 6 m/s"
                self.failures[0] = f"PBF integration failed after subdivision: {reason}"
        finally:
            caller.wait_stream(self.torch_stream)

    def close(self):
        self._step_graph = None
        self.boundaries = self.fields = self.grid = self.work = None
        self.predicted = self.other = self.multiplier = self._rest = self.backup = None


class GroupedPBF(_PBFKernels):
    """Solve independent (environment, fill) groups in one local-coordinate grid.

    The grouped buffers are scratch space. No individual system is mutated
    until validation succeeds, so a failed step can use the original per-fill
    retry path without advancing healthy environments twice.
    """

    def __init__(self, systems, poses, fills_per_env):
        self.systems, self.poses = systems, poses
        first = systems[0]
        self.device, self.stream, self.torch_stream = first.device, first.stream, first.torch_stream
        self.boundaries, self.fields = first.boundaries, first.fields
        self.spacing, self.rest = first.spacing, first.rest
        self.kinematic_viscosity, self.air_drag = first.kinematic_viscosity, first.air_drag
        self.fills_per_env = fills_per_env
        self.counts = None
        self._step_graph = self._graph_key = None
        self.iterations, self.step_limit = first.iterations, first.step_limit
        self.use_step_graph = True
        self.previous = first.previous_poses.new_empty((len(systems), len(first.vessels), 7))
        self.target = torch.empty_like(self.previous)
        self.start = wp.from_torch(self.previous.flatten(0, 1), dtype=wp.transform)
        self.end = wp.from_torch(self.target.flatten(0, 1), dtype=wp.transform)
        with wp.ScopedStream(self.stream):
            capacity = sum(system.particle_count for system in systems)
            self._allocate(capacity, len(self.start))
        self.particles = first.positions.new_empty((capacity, 3))
        self.velocity = torch.empty_like(self.particles)

    def _pack(self, counts):
        # Only active prefixes participate. A partial reset can change offsets
        # even if the total number of particles stays constant.
        self._step_graph = self._graph_key = None
        self.counts = counts
        self.count = sum(counts)
        self.groups = wp.array(np.repeat(np.arange(len(counts), dtype=np.int32), counts),
                               dtype=int, device=self.device)
        self.predicted, self.other = (buffer[: self.count] for buffer in self.work)
        self.x = wp.from_torch(self.particles[: self.count], dtype=wp.vec3)
        self.v = wp.from_torch(self.velocity[: self.count], dtype=wp.vec3)
        self.positions = [s.positions[0, :s.count] for s in self.systems]
        self.velocities = [s.velocities[0, :s.count] for s in self.systems]
        self.starts = [s.previous_poses for s in self.systems]

    def step(self, dt):
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("Invalid PBF timestep")
        if any(s.failures or not s.use_step_graph or s.iterations != self.iterations
               or s.step_limit != self.step_limit for s in self.systems):
            return False
        counts = tuple(s.count for s in self.systems)
        if not any(counts):
            return True
        poses = self.poses()
        if not bool(poses.isfinite().all() & ((poses[..., 3:].square().sum(-1) - 1.0).abs() < 0.01).all()):
            return False
        caller = torch.cuda.current_stream(poses.device)
        self.torch_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.torch_stream), wp.ScopedStream(self.stream):
                if counts != self.counts:
                    self._pack(counts)
                self.target.view(len(poses), self.fills_per_env, -1, 7).copy_(poses[:, None])
                torch.cat(self.starts, out=self.previous)
                torch.cat(self.positions, out=self.particles[: self.count])
                torch.cat(self.velocities, out=self.velocity[: self.count])
                self.invalid.zero_()
                self._advance(dt, max(1, math.ceil(dt / self.step_limit - 1.0e-6)))
                if int(self.invalid_flag[0]):
                    return False
                torch._foreach_copy_(self.positions, self.particles[: self.count].split(counts))
                torch._foreach_copy_(self.velocities, self.velocity[: self.count].split(counts))
                torch._foreach_copy_(self.starts, self.target.split(1))
                for system in self.systems:
                    if system.count:
                        system.revision += 1
                return True
        finally:
            caller.wait_stream(self.torch_stream)
