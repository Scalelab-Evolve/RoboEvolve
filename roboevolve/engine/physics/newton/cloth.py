"""Newton VBD cloth as a subsolver; rigid poses come from the primary backend."""
from inspect import signature

import torch


class NewtonCloth:
    def __init__(self, asset, positions, colliders, collider_poses, *, device, options):
        import warp as wp
        import newton

        wp.init()
        self.device = device
        options = dict(options)
        material = dict(tri_ke=1000., tri_ka=1000., tri_kd=1., edge_ke=.01, edge_kd=.01)
        material.update(options.pop('material', {}))
        builder = newton.ModelBuilder()
        # Primary physics owns rigid-rigid contacts; this subsolver only couples particles.
        builder.default_shape_cfg.has_shape_collision = False
        builder.add_cloth_mesh(pos=wp.vec3(), rot=wp.quat_identity(), scale=1., vel=wp.vec3(),
            vertices=asset.points, indices=asset.triangles.reshape(-1), density=1., **material)
        # Author mass/radius are preserved; VBD elastic coefficients are explicit
        # initial values, not an asserted conversion from AlphaCore's constraints.
        builder.particle_mass[:] = asset.masses.tolist()
        builder.particle_radius[:] = asset.radii.tolist()
        for index, mesh in enumerate(colliders):
            body = builder.add_body(is_kinematic=True, label=f'collider_{index}')
            builder.add_shape_mesh(body, mesh=newton.Mesh(mesh.points.numpy(), mesh.triangles.numpy().reshape(-1)))
        builder.color(include_bending=True)
        self.model = builder.finalize(device=device)
        integrated_collision = 'collision_pipeline' in signature(newton.solvers.SolverVBD).parameters
        gap_key = 'soft_contact_gap' if integrated_collision else 'soft_contact_margin'
        self.collision = newton.CollisionPipeline(self.model, broad_phase='nxn', **{gap_key: .003})
        solver_options = dict(iterations=10, particle_enable_self_contact=True,
                              particle_self_contact_margin=.003, particle_self_contact_gap=.002)
        solver_options.update(options)
        if integrated_collision:
            solver_options['collision_pipeline'] = self.collision
            self.contacts = None
        else:
            # Newton 1.5 names interaction distance "radius" and total detection distance "margin".
            gap = solver_options.pop('particle_self_contact_gap')
            if 'particle_self_contact_radius' not in solver_options:
                solver_options['particle_self_contact_radius'] = solver_options['particle_self_contact_margin']
                solver_options['particle_self_contact_margin'] += gap
            self.contacts = self.collision.contacts()
        self.solver = newton.solvers.SolverVBD(self.model, integrate_with_external_rigid_solver=True, **solver_options)
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.mass = wp.to_torch(self.model.particle_mass)
        self.inverse_mass = wp.to_torch(self.model.particle_inv_mass)
        self.rest_mass, self.rest_inverse_mass = self.mass.clone(), self.inverse_mass.clone()
        self._write_colliders(collider_poses, 1.)
        wp.copy(self.state.body_q, self.next_state.body_q)
        self.reset(positions)

    @property
    def positions(self):
        import warp as wp
        return wp.to_torch(self.state.particle_q)

    @property
    def velocities(self):
        import warp as wp
        return wp.to_torch(self.state.particle_qd)

    def _write_colliders(self, matrices, dt):
        import warp as wp
        from .cloth_kernels import write_colliders

        torch.cuda.synchronize(self.device)
        wp.launch(write_colliders, dim=len(matrices),
                  inputs=[wp.from_torch(matrices.contiguous(), dtype=wp.mat44), self.state.body_q, dt],
                  outputs=[self.next_state.body_q, self.next_state.body_qd], device=self.device)

    def set_pins(self, indices):
        self.mass.copy_(self.rest_mass)
        self.inverse_mass.copy_(self.rest_inverse_mass)
        self.mass[indices] = 0.
        self.inverse_mass[indices] = 0.

    def step(self, dt, collider_poses, pins):
        import warp as wp

        self._write_colliders(collider_poses, dt)
        pin_velocities = []
        for ids, targets in pins:
            pin_velocities.append((ids, (targets-self.positions[ids])/dt))
            self.positions[ids] = targets
        torch.cuda.synchronize(self.device)
        self.state.clear_forces()
        if self.contacts is not None:
            self.collision.collide(self.state, self.contacts)
        self.solver.step(self.state, self.next_state, self.control, self.contacts, dt)
        self.state, self.next_state = self.next_state, self.state
        wp.synchronize_device(self.device)
        for ids, velocities in pin_velocities:
            self.velocities[ids] = velocities

    def reset(self, positions):
        import warp as wp

        for state in (self.state, self.next_state):
            wp.to_torch(state.particle_q).copy_(positions)
            wp.to_torch(state.particle_qd).zero_()
            state.clear_forces()
            self.solver.reset(state, flags=0)
        torch.cuda.synchronize(self.device)
        self.solver.rebuild_bvh(self.state)
        wp.synchronize_device(self.device)

    def close(self):
        self.solver = self.model = self.collision = self.contacts = self.state = self.next_state = self.control = None
        self.mass = self.inverse_mass = self.rest_mass = self.rest_inverse_mass = None
