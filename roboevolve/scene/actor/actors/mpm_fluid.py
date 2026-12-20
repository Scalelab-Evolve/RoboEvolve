"""Bind moving vessel meshes to a Newton MPM or Warp PBF fluid population."""
import json

import numpy as np
import torch

from roboevolve.engine.physics.backend import PhysicsStepError
from roboevolve.engine.physics.particles.mpm import (
    PARTICLE_SPACING,
    WATER_SPACING,
    ImplicitMPM,
    LocalParticleBatch,
)

from roboevolve.utils.indexing import as_tensor

from .base_actor import BaseActor
from .fluid import FluidActor, FluidCfg


class MPMFluidActor(FluidActor):
    def __init__(self, cfg, *, vessel_meshes, fixed_meshes, fills, density, viscosity,
                 fill_counts=None, minimum_spacing=None, particle_color=None, isolate_fills=False,
                 linear_contact_fills=(), packing_fraction=None, project_contacts=False, **kwargs):
        super().__init__(cfg, **kwargs)
        self.vessel_meshes, self.fixed_meshes, self.fills = vessel_meshes, fixed_meshes, fills
        self.density, self.viscosity = density, viscosity
        self.fill_counts = fill_counts
        self.minimum_spacing = minimum_spacing
        self.particle_color = particle_color
        self.isolate_fills = isolate_fills
        self.project_contacts = project_contacts
        self.linear_contact_fills = linear_contact_fills
        self.packing_fraction = packing_fraction

    def initialize(self, prim_paths=None):
        if self.is_initialized:
            return self
        BaseActor.initialize(self, prim_paths)
        world = self._owner.world
        self.boundaries = tuple(self._owner.get(name) for name in self.vessel_meshes)
        self._native_vessels = all(
            actor.native is not None and type(actor).get_poses is BaseActor.get_poses
            and type(actor)._read_poses is BaseActor._read_poses
            and len(actor.present_env_ids) == self.num_envs for actor in self.boundaries
        )
        origins = world.scene.env_origins
        args = (origins, self._read_vessels, self.vessel_meshes, self.fixed_meshes, self.fills)
        options = dict(density=self.density, viscosity=self.viscosity, fill_counts=self.fill_counts,
                       packing_fraction=self.packing_fraction, project_contacts=self.project_contacts)
        if self.cfg.solver == 'warp_pbf' or (self.particle_color is not None and (len(origins) > 1 or self.isolate_fills)):
            self.system = LocalParticleBatch(*args, **options, isolate_fills=self.isolate_fills,
                                             linear_contact_fills=self.linear_contact_fills, solver=self.cfg.solver)
        else:
            self.system = ImplicitMPM(*args, **options, minimum_spacing=self.minimum_spacing,
                                     particle_water=self.particle_color is not None)
        self.system.geometry_ids = tuple(path + '/particles' for path in self.prim_paths)
        if self.particle_color is not None:
            from roboevolve.engine.renderer._isaaclab.mpm_surface import MPMSurface

            active = self.system.flags.cpu().numpy() != 0
            self.particle_widths = [
                create_liquid_points(world.sim.stage, path, positions, active[env], self.particle_color)
                for env, (path, positions) in enumerate(self.system.geometry().items())
            ]
            MPMSurface(world.sim.stage, self.system.geometry_ids, self.system, self.particle_color,
                                 material=self.cfg.material).attach(world.engine)
        else:
            from roboevolve.engine.renderer._isaaclab.geometry import create_fluid_points

            catalog = world.layout_manager.assets_root / 'objects' / 'liquid'
            material = json.loads((catalog / 'catalog.json').read_text())['materials'][self.cfg.material]
            for path in self.system.geometry_ids:
                create_fluid_points(world.sim.stage, path, count=self.system.particle_count,
                                    diameter=PARTICLE_SPACING, material_path=catalog / material['usd'],
                                    material_prim=material['prim_path'])
        world.engine.register_particles(self.name, self.system)
        return self

    def post_physics_step(self, dt):
        super().post_physics_step(dt)
        if failures := self.system.failures:
            raise PhysicsStepError(f"{self.cfg.solver} integration failed for {self.name}: {failures}")

    @property
    def simulation_time(self):
        return self._owner.world.state.simulation_time

    def _read_vessels(self):
        if not self._native_vessels:
            return torch.stack([actor.get_poses(frame='env')[:].to(self.device) for actor in self.boundaries], dim=1)
        # Normalize in one device batch. The solver checks all poses together
        # before touching the grid, including zero or invalid quaternions.
        poses = torch.stack([as_tensor(actor.native.data.root_pose_w) for actor in self.boundaries], dim=1)
        poses[..., :3] -= self._origins[:, None].to(poses)
        q = poses[..., 3:]
        norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        q.copy_(torch.where(norm > 1.e-8, q / norm, 0.))
        return poses

    def reset_fills(self, env_ids, fill_counts):
        self.system.reset(env_ids, fill_counts=fill_counts)
        if self.particle_color is not None:
            from pxr import Vt

            active = self.system.flags.cpu().numpy() != 0
            for env in env_ids:
                widths = active[env].astype(np.float32) * WATER_SPACING
                self.particle_widths[env].Set(Vt.FloatArray.FromNumpy(widths))

    def particles(self, env_ids=None, *, velocities=False):
        system = self.system
        values = system.velocities if velocities else system.positions
        if not velocities and not system.particle_water:
            values = values - system.origins[:, None]
        return values if env_ids is None else values[list(env_ids)]

    def describe(self):
        return {'type': 'fluid', 'solver': self.cfg.solver, 'material': self.cfg.material,
                'particle_count': self.system.particle_count, 'particle_volume_ml': self.system.spacing**3 * 1e6,
                'fill_slices': {name: (part.start, part.stop) for name, part in self.system.fill_slices.items()}}


def create_liquid_points(stage, path, positions, active, color):
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    points = UsdGeom.Points.Define(stage, path)
    points.SetResetXformStack(True)
    points.MakeInvisible()
    points.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(positions.detach().cpu().numpy()))
    widths = active.astype(np.float32) * WATER_SPACING
    points.CreateWidthsAttr(Vt.FloatArray.FromNumpy(widths))
    points.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    color = Gf.Vec3f(*color)
    points.CreateDisplayColorAttr([color])
    material = UsdShade.Material.Define(stage, path.rsplit('/', 1)[0] + '/material')
    shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.1)
    shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(.7)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(points.GetPrim()).Bind(material)
    return points.GetWidthsAttr()


def attach_mpm_liquid(world, *, name, vessel_meshes, fills, fixed_meshes=(), fill_counts=None,
                      material='low_viscosity_blue', density=1000., viscosity=.001, minimum_spacing=None,
                      particle_color=None, isolate_fills=False, linear_contact_fills=(), packing_fraction=None,
                      project_contacts=False, solver='newton_implicit_mpm'):
    """Bind existing vessel actors and publish actor/<name>/particles/env."""
    if solver not in ('newton_implicit_mpm', 'warp_pbf'):
        raise ValueError(f'Unknown mesh liquid solver {solver!r}')
    if solver == 'warp_pbf' and (particle_color is None or minimum_spacing is not None):
        raise ValueError('PBF requires a liquid surface and uses its own spacing constraints')
    paths = tuple(path + '/' + name for path in world.scene.env_prim_paths)
    cfg = FluidCfg(name=name, prim_path='{ENV_REGEX_NS}/' + name, num_envs=len(paths),
                   material=material, solver=solver)
    actor = MPMFluidActor(cfg, prim_paths=paths, env_origins=world.scene.env_origins,
        vessel_meshes=vessel_meshes, fixed_meshes=fixed_meshes, fills=fills, density=density, viscosity=viscosity,
        fill_counts=fill_counts, minimum_spacing=minimum_spacing, particle_color=particle_color,
        isolate_fills=isolate_fills, linear_contact_fills=linear_contact_fills, packing_fraction=packing_fraction,
        project_contacts=project_contacts)
    world.actor_manager.add(actor)
    # The task binds the liquids after the native actors and cameras exist.
    # Rebind camera inputs to the scene layout containing the new particle mesh.
    world.sensor_manager.rebind(sim=world.sim, scene=world.scene)
    return actor
