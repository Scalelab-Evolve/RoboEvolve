"""LambdaSim DF-SPH on Ektro CUDA with moving, one-way container boundaries."""
from pathlib import Path
from types import SimpleNamespace

import torch

from .arrays import torch_to_ektro
from .dependencies import configure_dependencies
from roboevolve.utils.pose import Pose


class SPHFluid:
    def __init__(self, positions, containers, collider_poses, *, device, material, options):
        configure_dependencies()
        import ektro as ek
        from lambdasim.solvers.sph import SPHEngine, SPHOptions, SPHParticleBindings
        from lambdasim.solvers.sph.boundary.types import SPHBoundary
        from lambdasim.solvers.sph.boundary.compiler import (
            VolumeMapDescriptor, compile_volume_map_artifact, pack_volume_maps)
        from lambdasim.geometry.volume_map import VolumeMapSpec

        self.device = device
        options = dict(options)
        cache = options.pop('boundary_cache', str(Path(__file__).parent/'third_party'/'boundary_cache'))
        resolution = tuple(options.pop('boundary_resolution', (64, 96, 64)))
        defaults = dict(particle_size=material['particle_size_m'], rest_density=material['rest_density_kg_m3'],
            viscosity_method='standard', viscosity=material['viscosity_coefficient'],
            boundary_viscosity=material['viscosity_coefficient'], surface_tension_model='none', surface_tension=0.,
            substeps=8, max_density_error_percent=1., max_divergence_error_percent=.5,
            min_density_solver_iterations=2, max_density_solver_iterations=50,
            min_divergence_solver_iterations=1, max_divergence_solver_iterations=50,
            convergence_check_interval=2, max_cached_neighbors=384, boundary_collision_mode='segment_sweep',
            neighbor_domain_lower=(-2., -2., -2.), neighbor_domain_upper=(2., 2., 3.))
        if {'particle_size', 'rest_density', 'viscosity', 'boundary_viscosity'} & options.keys():
            raise ValueError('Fluid size, density and viscosity belong to the material catalog')
        defaults.update(options)
        self.options = SPHOptions(**defaults)
        self.positions, self.velocities = positions.clone(), torch.zeros_like(positions)
        self.active = torch.ones(len(positions), device=device, dtype=torch.int32)
        self.mass = torch.full((len(positions),), self.options.particle_mass, device=device)
        self.state = SPHParticleBindings(positions=torch_to_ektro(self.positions, dtype=ek.vec3),
            velocities=torch_to_ektro(self.velocities, dtype=ek.vec3), active=torch_to_ektro(self.active, dtype=ek.int32),
            mass=torch_to_ektro(self.mass, dtype=ek.float32),
            radius=ek.full(len(positions), self.options.particle_radius, dtype=ek.float32, device=device))
        maps = []
        for index, container in enumerate(containers):
            mesh = SimpleNamespace(vertices=container.points, indices=container.triangles.reshape(-1))
            volume_map = compile_volume_map_artifact(mesh,
                VolumeMapSpec(support_radius=2*self.options.particle_size, resolution=resolution),
                device=device, cache_dir=cache).volume_map
            maps.append(VolumeMapDescriptor(volume_map, (0., 0., 0., 0., 0., 0., 1.), body_id=index))
        self.body_poses = Pose.from_matrix(collider_poses)[:].contiguous()
        self.previous_poses = self.body_poses.clone()
        self.linear = torch.zeros((len(containers), 3), device=device)
        self.angular = torch.zeros_like(self.linear)
        boundary = SPHBoundary(ek.empty(0, dtype=ek.vec3, device=device),
            ek.empty(0, dtype=ek.float32, device=device), volume_maps=pack_volume_maps(maps),
            body_transforms=torch_to_ektro(self.body_poses, dtype=ek.vec7),
            previous_body_transforms=torch_to_ektro(self.previous_poses, dtype=ek.vec7),
            body_linear_velocities=torch_to_ektro(self.linear, dtype=ek.vec3),
            body_angular_velocities=torch_to_ektro(self.angular, dtype=ek.vec3))
        self.engine = SPHEngine(self.options)
        self.engine.initialize(self.state, boundary)
        self.reset_boundary = False

    def set_pins(self, indices):
        raise TypeError('SPH fluid particles do not support gripper attachments')

    def step(self, dt, collider_poses, pins):
        import ektro as ek

        self.previous_poses.copy_(self.body_poses)
        self.body_poses.copy_(Pose.from_matrix(collider_poses)[:])
        if self.reset_boundary:
            self.previous_poses.copy_(self.body_poses)
            self.reset_boundary = False
        self.linear.copy_((self.body_poses[:, :3]-self.previous_poses[:, :3])/dt)
        previous, current = self.previous_poses[:, 3:], self.body_poses[:, 3:]
        # xyzw quaternion product current * conjugate(previous), shortest arc.
        vector = previous[:, 3:]*current[:, :3]-current[:, 3:]*previous[:, :3]-torch.cross(current[:, :3], previous[:, :3], dim=-1)
        scalar = (previous*current).sum(-1, keepdim=True)
        vector = torch.where(scalar < 0, -vector, vector)
        norm = vector.norm(dim=-1, keepdim=True)
        self.angular.copy_(vector*(2*torch.atan2(norm, scalar.abs())/norm.clamp_min(1e-8))/dt)
        torch.cuda.synchronize(self.device)
        self.report = self.engine.step(self.state, dt)
        ek.synchronize(self.device)

    def reset(self, positions):
        import ektro as ek

        self.engine.reset()
        ek.synchronize(self.device)
        self.positions.copy_(positions)
        self.velocities.zero_()
        self.active.fill_(1)
        self.reset_boundary = True
        torch.cuda.synchronize(self.device)

    def close(self):
        self.engine.close()
        self.engine = self.state = None
        self.positions = self.velocities = self.active = self.mass = None
        self.body_poses = self.previous_poses = self.linear = self.angular = None
