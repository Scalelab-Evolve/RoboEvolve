"""Container-driven particle fluids declared during scene construction."""
import json
import math
from pathlib import Path

import torch

from roboevolve.engine.physics.particles.fluid_assets import FluidContainer, initialize_particles, surface_boundary
from roboevolve.engine.physics.particles.system import ParticleSystem, transform_points
from . import FluidActor


class VesselFluidActor(FluidActor):
    """Bind asset-defined boundaries. Kitchen and lab supply their own systems."""

    @staticmethod
    def _asset_paths(actor):
        return actor.cfg.resource_paths or (Path(actor.cfg.asset_path),)*actor.num_envs

    def initialize(self, prim_paths=None):
        if self.is_initialized:
            return self
        super().initialize(prim_paths)
        if (not math.isfinite(self.cfg.volume_ml) or self.cfg.volume_ml <= 0
                or not math.isfinite(self.cfg.max_dt) or self.cfg.max_dt <= 0):
            raise ValueError('Fluid volume_ml and max_dt must be positive and finite')
        mpm = self.cfg.solver == 'newton_implicit_mpm'
        if mpm:
            from roboevolve.engine.physics.newton.fluid import NewtonMPMFluid as FluidSolver
        elif self.cfg.solver == 'lambdasim_df_sph':
            from roboevolve.engine.physics.alphacore.fluid import SPHFluid as FluidSolver
        else:
            raise ValueError(f'Unknown fluid solver: {self.cfg.solver}')
        if self.cfg.pose is not None:
            raise ValueError('Fluid placement follows its container; declare a pose on the container')
        world = self._owner.world
        self.container = self._owner.get(self.cfg.container)
        sources = tuple(FluidContainer.load(path) for path in self._asset_paths(self.container))
        names = self.cfg.boundary_containers
        if not names:
            names = tuple(actor.name for actor in self._owner.values()
                if actor.cfg.asset_path is not None and 'fluid_container' in
                json.loads(self._asset_paths(actor)[0].with_name('model_data.json').read_text()))
        if self.cfg.container not in names:
            raise ValueError('Fluid boundary_containers must include the source container')
        self.boundaries = tuple(self._owner.get(name) for name in names)
        container_assets = tuple(tuple(FluidContainer.load(path) for path in self._asset_paths(actor))
                                 for actor in self.boundaries)
        catalog_root = world.layout_manager.assets_root/'objects'/'liquid'
        catalog = json.loads((catalog_root/'catalog.json').read_text())['materials']
        if mpm:
            self.material_ids, self.appearance_ids = zip(*(self.cfg.material_ids(source.metadata) for source in sources))
        else:
            self.material_ids = tuple(self.cfg.material or source.metadata['material']['id'] for source in sources)
        materials = tuple(catalog[name] for name in self.material_ids)
        sizes = tuple(row['initial']['particle_size_m'] for row in materials)
        if mpm and self.cfg.support_surface is not None:
            support = self._owner.get(self.cfg.support_surface)
            entries = (world.layout_manager.load_actor(support.cfg.resource_type, path)
                       for path in self._asset_paths(support))
            surfaces = tuple(surface_boundary(entry.metadata['surface'], support.scale, size)
                             for entry, size in zip(entries, sizes, strict=True))
            self.boundaries += (support,)
            container_assets += (surfaces,)
        counts = tuple(round(self.cfg.volume_ml/(size**3*1e6)) for size in sizes)
        if len(set(counts)) != 1 or counts[0] < 1:
            raise ValueError('Fluid batch must have one positive particle count across materials')
        points = (initialize_particles(source, size, count, self.cfg.initialization_mode) if mpm
                  else source.sample(size, count) for source, size, count in zip(sources, sizes, counts))
        self.local_points = torch.stack([torch.tensor(row, device=self.device) for row in points])
        self.geometric_volume_ml = tuple(size**3*1e6 for size in sizes)
        poses = self._collider_poses()
        positions = self._reset_positions()
        solvers = [FluidSolver(positions[env], tuple(batch[env] for batch in container_assets), poses[env],
            device=self.device, material=material['initial'], options=self.cfg.solver_options)
            for env, material in enumerate(materials)]
        from roboevolve.engine.renderer._isaaclab.geometry import create_fluid_points
        geometry_ids = tuple(path+'/particles' for path in self.prim_paths)
        for env, (path, size, material) in enumerate(zip(geometry_ids, sizes, materials)):
            bounds = None
            if mpm:
                material = catalog[self.appearance_ids[env]]
                origin = world.scene.env_origins[env]
                options = solvers[env].options
                bounds = (origin.new_tensor((options.neighbor_domain_lower, options.neighbor_domain_upper)) + origin).tolist()
            create_fluid_points(world.sim.stage, path, count=counts[0], diameter=size, surface_bounds=bounds,
                                material_path=catalog_root/material['usd'], material_prim=material['prim_path'])
        self.system = ParticleSystem(solvers, geometry_ids=geometry_ids, origins=world.scene.env_origins,
            collider_poses=self._collider_poses, max_dt=self.cfg.max_dt, reset_positions=self._reset_positions)
        world.engine.register_particles(self.name, self.system)
        return self

    def _collider_poses(self):
        return torch.stack([actor.get_poses(frame='env').to_transformation_matrix().to(self.device)
                            for actor in self.boundaries], dim=1)

    def _reset_positions(self):
        matrices = self.container.get_poses(frame='env').to_transformation_matrix().to(self.device)
        return torch.stack([transform_points(points, matrix) for points, matrix in zip(self.local_points, matrices)])

    def describe(self):
        return {'type': 'fluid', 'solver': self.cfg.solver, 'container': self.cfg.container,
                'material': self.material_ids, 'particle_count': self.system.positions.shape[1],
                'particle_volume_ml': self.geometric_volume_ml,
                'solver_particle_volume_ml': tuple(solver.options.particle_volume*1e6 for solver in self.system.solvers),
                'particle_mass_kg': tuple(solver.options.particle_mass for solver in self.system.solvers)}
