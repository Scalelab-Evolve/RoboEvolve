"""Implicit MPM free-surface calibration with task-authored moving mesh walls."""
from types import SimpleNamespace

import numpy as np

from roboevolve.utils.pose import Pose


class NewtonMPMFluid:
    def __init__(self, positions, containers, collider_poses, *, device, material, options, rigid_feedback=False):
        import newton
        import torch
        import warp as wp
        from newton.solvers import SolverImplicitMPM

        if rigid_feedback:
            raise ValueError('Newton MPM calibration requires prescribed vessel motion')
        opts = dict(options)
        spacing = material['particle_size_m']
        # Match the mass and volume per particle used by the DF-SPH reference.
        volume = .8 * spacing**3
        mass = volume * material['rest_density_kg_m3']
        self.options = SimpleNamespace(particle_volume=volume, particle_mass=mass,
            neighbor_domain_lower=opts.pop('neighbor_domain_lower', (-2., -2., -2.)),
            neighbor_domain_upper=opts.pop('neighbor_domain_upper', (2., 2., 3.)))
        viscosity = opts.pop('dynamic_viscosity_pa_s', .001)
        dx = opts.pop('voxel_size', spacing)
        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)
        for container, pose in zip(containers, Pose.from_matrix(collider_poses)[:].cpu().tolist(), strict=True):
            body = builder.add_body(xform=wp.transform(pose[:3], pose[3:]), is_kinematic=True)
            mesh = newton.Mesh(container.points, container.triangles.reshape(-1), compute_inertia=False, is_solid=False)
            builder.add_shape_mesh(body, mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.))
        points = positions.cpu().numpy()
        builder.add_particles(pos=points, vel=np.zeros_like(points), mass=np.full(len(points), mass),
                              radius=np.full(len(points), volume**(1/3)/2))
        self.model = builder.finalize(device=device)
        self.model.mpm.viscosity.fill_(viscosity)
        self.model.mpm.friction.fill_(0.)
        self.model.mpm.tensile_yield_ratio.fill_(0.)
        config = SolverImplicitMPM.Config(voxel_size=dx, collider_velocity_mode='backward', **opts)
        self.native = SolverImplicitMPM(self.model, config=config)
        self.state = self.model.state()
        self.positions = wp.to_torch(self.state.particle_q)
        self.velocities = wp.to_torch(self.state.particle_qd)
        self.body_poses = wp.to_torch(self.state.body_q)
        self.reaction_impulse = None
        self.first_step = True
        self.warp_stream = wp.Stream(device=device)
        self.stream = torch.cuda.ExternalStream(self.warp_stream.cuda_stream, device=device)

    def step(self, dt, collider_poses, pins):
        import torch
        import warp as wp

        self.stream.wait_stream(torch.cuda.current_stream(self.positions.device))
        with torch.cuda.stream(self.stream), wp.ScopedStream(self.warp_stream):
            self.body_poses.copy_(Pose.from_matrix(collider_poses)[:])
            if self.first_step:
                self.native.reset(self.state)
                self.first_step = False
            self.native.step(self.state, self.state, None, None, dt)
        self.stream.synchronize()

    def reset(self, positions):
        self.positions.copy_(positions)
        self.velocities.zero_()
        self.first_step = True

    def set_pins(self, indices):
        raise TypeError('Fluid particles do not support gripper attachments')

    def close(self):
        self.native = self.state = self.model = None
        self.positions = self.velocities = self.body_poses = None
