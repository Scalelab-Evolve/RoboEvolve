"""Apply bounded pressure to crowded liquid particles between MPM solves."""

import warp as wp


@wp.kernel(enable_backward=False)
def select_source_particles(points: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), active_flag: int,
                            particles_per_env: int, bodies: wp.array(dtype=wp.transform), bodies_per_env: int,
                            source_body: int, low: wp.vec3, high: wp.vec3,
                            grid_points: wp.array(dtype=wp.vec3), selected: wp.array(dtype=int)):
    index = wp.tid()
    selected[index] = 0
    grid_points[index] = wp.vec3(0., 0., -1000.)
    if (flags[index] & active_flag) == 0:
        return
    point = points[index]
    if not (wp.isfinite(point[0]) and wp.isfinite(point[1]) and wp.isfinite(point[2])):
        return
    body = bodies[(index // particles_per_env) * bodies_per_env + source_body]
    local = wp.transform_point(wp.transform_inverse(body), point)
    if (low[0] <= local[0] and local[0] <= high[0] and low[1] <= local[1] and local[1] <= high[1]
            and low[2] <= local[2] and local[2] <= high[2]):
        grid_points[index] = point
        selected[index] = active_flag


@wp.func
def density_gradient(offset: wp.vec3, radius_sq: float, rest_density: float):
    weight = wp.max(0., 1. - wp.dot(offset, offset) / radius_sq)
    return (-6. * weight * weight / (radius_sq * rest_density)) * offset


@wp.kernel(enable_backward=False)
def measure_pressure(grid: wp.uint64, points: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int),
                     active_flag: int, particles_per_env: int, spacing: float, support: float,
                     rest_density: float, pressure: wp.array(dtype=float)):
    index = wp.hash_grid_point_id(grid, wp.tid())
    pressure[index] = 0.
    if (flags[index] & active_flag) == 0:
        return
    point = points[index]
    radius_sq = support * support
    env = index // particles_per_env
    density = float(1.)
    gradient_sum = wp.vec3(0.)
    gradient_sq = float(0.)
    neighbors = wp.hash_grid_query(grid, point, support * spacing)
    other = int(0)
    while wp.hash_grid_query_next(neighbors, other):
        if other != index and other // particles_per_env == env and (flags[other] & active_flag) != 0:
            offset = (point - points[other]) / spacing
            weight = wp.max(0., 1. - wp.dot(offset, offset) / radius_sq)
            density += weight * weight * weight
            gradient = density_gradient(offset, radius_sq, rest_density)
            gradient_sum += gradient
            gradient_sq += wp.dot(gradient, gradient)
    excess = wp.max(0., density / rest_density - 1.)
    pressure[index] = -excess / (gradient_sq + wp.dot(gradient_sum, gradient_sum) + .05)


@wp.kernel(enable_backward=False)
def apply_pressure(grid: wp.uint64, points: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int),
                   active_flag: int, particles_per_env: int, spacing: float, support: float,
                   rest_density: float, pressure: wp.array(dtype=float), dt: float,
                   velocities: wp.array(dtype=wp.vec3)):
    index = wp.hash_grid_point_id(grid, wp.tid())
    if (flags[index] & active_flag) == 0:
        return
    point = points[index]
    radius_sq = support * support
    env = index // particles_per_env
    correction = wp.vec3(0.)
    neighbors = wp.hash_grid_query(grid, point, support * spacing)
    other = int(0)
    while wp.hash_grid_query_next(neighbors, other):
        if other != index and other // particles_per_env == env and (flags[other] & active_flag) != 0:
            gradient = density_gradient((point - points[other]) / spacing, radius_sq, rest_density)
            correction += (pressure[index] + pressure[other]) * gradient
    displacement = correction * (.85 * spacing * wp.min(1., .22 / wp.max(1.e-10, wp.length(correction))))
    velocity = displacement * (.40 / dt)
    velocities[index] += velocity * wp.min(1., .16 / wp.max(1.e-10, wp.length(velocity)))


class LiquidDensityPressure:
    def __init__(self, model, particles_per_env, active_flag, spacing, packing_fraction,
                 *, bodies_per_env, source_body, source_points):
        self.grid = wp.HashGrid(64, 64, 64, device=model.device)
        self.pressure = wp.empty(model.particle_count, dtype=float, device=model.device)
        self.grid_points = wp.empty(model.particle_count, dtype=wp.vec3, device=model.device)
        self.selected = wp.empty(model.particle_count, dtype=int, device=model.device)
        self.flags = model.particle_flags
        self.particles_per_env = particles_per_env
        self.bodies_per_env = bodies_per_env
        self.source_body = source_body
        self.active_flag = active_flag
        self.spacing = spacing
        self.support = 2.65
        margin = self.support * spacing
        self.low = wp.vec3(*(source_points.amin(dim=0) - margin).tolist())
        self.high = wp.vec3(*(source_points.amax(dim=0) + margin).tolist())
        # Normalize against the initial cubic sampling lattice.
        self.rest_density = packing_fraction * sum(
            max(0., 1. - (x*x + y*y + z*z) / self.support**2)**3
            for x in range(-2, 3) for y in range(-2, 3) for z in range(-2, 3)
        )

    def apply(self, state, dt):
        # Apply density feedback in the source vessel. Newton handles the stream and receiving vessel.
        wp.launch(select_source_particles, len(state.particle_q), inputs=[state.particle_q, self.flags,
                  self.active_flag, self.particles_per_env, state.body_q, self.bodies_per_env,
                  self.source_body, self.low, self.high, self.grid_points, self.selected])
        self.grid.build(self.grid_points, self.support * self.spacing)
        inputs = [self.grid.id, self.grid_points, self.selected, self.active_flag, self.particles_per_env,
                  self.spacing, self.support, self.rest_density, self.pressure]
        wp.launch(measure_pressure, len(self.grid_points), inputs=inputs)
        wp.launch(apply_pressure, len(self.grid_points), inputs=[*inputs, dt, state.particle_qd])
