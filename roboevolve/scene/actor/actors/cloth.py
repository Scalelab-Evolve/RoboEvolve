"""Cloth actor facade; the actor advances particles and the engine owns reset."""
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .base_actor import BaseActor, BaseActorCfg
from roboevolve.engine.physics.particles.assets import ClothAsset
from roboevolve.engine.physics.particles.colliders import CollisionScene
from roboevolve.engine.physics.particles.system import ParticleSystem, transform_points
from roboevolve.utils.pose import Pose


@dataclass
class ClothCfg(BaseActorCfg):
    actor_type: str = 'cloth'
    solver: str = 'verafiber_xpbd'
    solver_options: dict = field(default_factory=dict)
    collider_roots: tuple[str, ...] = ()
    max_dt: float = 1/240


def configure_cloth(prim, stage):
    from pxr import UsdGeom, UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims

    for child in schema_prims(prim, (UsdGeom.BasisCurves, UsdPhysics.CollisionAPI)):
        # Authored constraint curves are solver input, not visual cloth strands.
        if child.IsA(UsdGeom.BasisCurves):
            UsdGeom.Imageable(child).MakeInvisible()
        if child.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)


class ClothActor(BaseActor):
    actor_type = 'cloth'

    @property
    def device(self):
        return self._owner.world.device

    def initialize(self, prim_paths=None):
        if self.is_initialized:
            return self
        super().initialize(prim_paths)
        world = self._owner.world
        paths = self.cfg.resource_paths or (Path(self.cfg.asset_path),)*self.num_envs
        self.assets = tuple(ClothAsset.load(path) for path in paths)
        if len({len(asset.points) for asset in self.assets}) != 1:
            raise ValueError('Cloth variants in a batch must share the particle count/order contract')
        if self.cfg.max_dt <= 0:
            raise ValueError('Cloth max_dt must be positive')
        if not torch.equal(self.scale, torch.ones(3)):
            raise ValueError('Cloth requires canonical metre assets with baked scale')
        self.rest_points = torch.stack([torch.tensor(asset.points, device=self.device) for asset in self.assets])
        self.root_poses = super().get_poses(frame='env')[:].to(self.device)
        origins = world.scene.env_origins.to(self.device)
        self.collisions = CollisionScene(world.sim.stage, tuple(path.rsplit('/', 1)[0] for path in self.prim_paths),
            origins, world.engine.physics.get_scene_data_source(), exclude=self.prim_paths, roots=self.cfg.collider_roots)
        from roboevolve.engine.physics.alphacore.cloth import VeraCloth
        from roboevolve.engine.physics.newton.cloth import NewtonCloth
        from roboevolve.engine.physics.alphacore.cloth_ipc import IPCCloth
        solvers = {'verafiber_xpbd': VeraCloth, 'newton_vbd': NewtonCloth, 'verafiber_ipc': IPCCloth}
        solver_type = solvers[self.cfg.solver]
        matrices = Pose(self.root_poses).to_transformation_matrix()
        poses = self.collisions.poses()
        natives = [solver_type(asset, transform_points(self.rest_points[env], matrices[env]),
            self.collisions.meshes[env], poses[env], device=self.device, options=self.cfg.solver_options)
            for env, asset in enumerate(self.assets)]
        self.system = ParticleSystem(natives,
            geometry_ids=tuple(path+asset.mesh_suffix for path, asset in zip(self.prim_paths, self.assets)),
            origins=origins, collider_poses=self.collisions.poses, max_dt=self.cfg.max_dt)
        world.engine.register_particles(self.name, self.system)
        return self

    def post_physics_step(self, dt: float) -> None:
        self.system.step(dt)

    def get_poses(self, env_ids=None, *, frame='world'):
        ids = self._ids(env_ids)
        values = self.root_poses[list(ids)].clone()
        if frame == 'world':
            values[:, :3] += self._origins.to(values)[list(ids)]
        return Pose(values)

    def set_poses(self, poses, env_ids=None, *, frame='world'):
        ids = self._ids(env_ids)
        values = poses[:].to(self.device).expand(len(ids), -1).clone()
        if frame == 'world':
            values[:, :3] -= self._origins.to(values)[list(ids)]
        self.root_poses[list(ids)] = values
        matrices = Pose(values).to_transformation_matrix()
        points = torch.stack([transform_points(self.rest_points[env], matrix) for env, matrix in zip(ids, matrices)])
        self.system.place(points, ids)

    def particles(self, env_ids=None, *, velocities=False):
        values = self.system.velocities if velocities else self.system.positions
        return values if env_ids is None else values[list(env_ids)]

    def attach(self, interaction):
        world = self._owner.world
        def parent_pose():
            return Pose(world.robot_manager.read_observation(
                f'{interaction.parent}/link/{interaction.parent_link}/pose')).to_transformation_matrix()
        ids = torch.tensor(interaction.particle_ids, dtype=torch.long, device=self.device)
        if ids.numel() and ids.max() >= self.system.positions.shape[1]:
            raise ValueError('Attachment particle IDs are outside the cloth topology')
        self.system.attach(interaction.name, env_ids=self._ids(interaction.env_ids), particle_ids=ids,
            parent_pose=parent_pose, center=torch.tensor(interaction.center, device=self.device), radius=interaction.radius)

    def release(self, interaction):
        self.system.release(interaction.name, self._ids(interaction.env_ids))

    def describe(self):
        return {'type': 'cloth', 'solver': self.cfg.solver,
                'deformable': tuple(asset.metadata['deformable'] for asset in self.assets)}
