"""Fluid actors integrate after each native physical step."""
from dataclasses import dataclass, field

import torch

from ..base_actor import BaseActor, BaseActorCfg
from roboevolve.utils.pose import Pose


@dataclass
class FluidCfg(BaseActorCfg):
    actor_type: str = 'fluid'
    container: str = ''
    volume_ml: float = 200.
    material: str | None = None
    boundary_containers: tuple[str, ...] = ()
    solver: str = 'lambdasim_df_sph'
    solver_options: dict = field(default_factory=dict)
    max_dt: float = 1/240
    support_surface: str | None = None
    appearance_material: str | None = None

    # Preserve the legacy section sampler unless the task selects a mode.
    initialization_mode: str | None = None

    def material_ids(self, container):
        """Resolve the solver preset and optical asset for one source vessel."""
        physical = self.material or container['material']['id']
        appearance = self.appearance_material
        if appearance == 'container':
            appearance = container['material']['id']
        return physical, appearance or physical


class FluidActor(BaseActor):
    """Common clock and pose interface for particle and mesh-plane liquids."""

    has_particles = True
    actor_type = 'fluid'

    @property
    def device(self):
        return self._owner.world.device

    def particles(self, env_ids=None, *, velocities=False):
        values = self.system.velocities if velocities else self.system.positions
        return values if env_ids is None else values[list(env_ids)]

    def post_physics_step(self, dt: float) -> None:
        self.system.step(dt)

    def get_poses(self, env_ids=None, *, frame='world'):
        centers = self.particles(env_ids).mean(dim=1)
        if frame == 'world':
            centers = centers+self._origins.to(centers)[list(self._ids(env_ids))]
        quaternions = torch.zeros((len(centers), 4), device=self.device)
        quaternions[:, 3] = 1.
        return Pose(torch.cat((centers, quaternions), dim=-1))

    def set_poses(self, poses, env_ids=None, *, frame='world'):
        raise TypeError('Fluid has no rigid pose; reset its population through the engine')
