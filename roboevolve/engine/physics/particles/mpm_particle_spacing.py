"""Correct unresolved particle crowding before MPM vessel contact projection."""

import warp as wp


@wp.kernel(enable_backward=False)
def separate_particles(
    grid: wp.uint64,
    positions: wp.array(dtype=wp.vec3),
    flags: wp.array(dtype=wp.int32),
    active_flag: int,
    particles_per_env: int,
    spacing: float,
    corrected: wp.array(dtype=wp.vec3),
):
    index = wp.hash_grid_point_id(grid, wp.tid())
    position = positions[index]
    correction = wp.vec3(0.)
    if (flags[index] & active_flag) != 0:
        env = index // particles_per_env
        neighbors = wp.hash_grid_query(grid, position, spacing)
        other = int(0)
        while wp.hash_grid_query_next(neighbors, other):
            if other != index and other // particles_per_env == env and (flags[other] & active_flag) != 0:
                delta = position - positions[other]
                distance = wp.length(delta)
                if 1.e-8 < distance and distance < spacing:
                    correction += delta * ((spacing - distance) / distance)
    # Relax the simultaneous updates so the correction cannot launch a dense cluster.
    correction *= .22
    size = wp.length(correction)
    if size > .3 * spacing:
        correction *= .3 * spacing / size
    corrected[index] = position + correction


class ParticleSpacing:
    def __init__(self, model, particles_per_env, active_flag, spacing):
        self.grid = wp.HashGrid(32, 32, 32, device=model.device)
        self.corrected = wp.empty(model.particle_count, dtype=wp.vec3, device=model.device)
        self.flags = model.particle_flags
        self.particles_per_env = particles_per_env
        self.active_flag = active_flag
        self.spacing = spacing

    def apply(self, positions):
        self.grid.build(positions, self.spacing)
        wp.launch(
            separate_particles,
            dim=len(positions),
            inputs=(self.grid.id, positions, self.flags, self.active_flag, self.particles_per_env, self.spacing),
            outputs=(self.corrected,),
            device=positions.device,
        )
        wp.copy(positions, self.corrected)
