"""Pose-only facade for an authored USD reference, independent of physics type."""
from dataclasses import dataclass

from .base_actor import BaseActor, BaseActorCfg


@dataclass
class PrimActorCfg(BaseActorCfg):
    actor_type: str = 'prim'


class PrimActor(BaseActor):
    """Use USD root transforms only; never bind a rigid/articulated native view."""
    actor_type = 'prim'
    POINTS = {}

    def __init__(self, cfg, **kwargs):
        if kwargs.get('native') is not None:
            raise ValueError('PrimActor cannot bind a physics view')
        super().__init__(cfg, **kwargs)

    def load_points(self, source, *, replace=True):
        if source:
            raise TypeError('PrimActor exposes only pose; semantic points are unsupported')
        self._points = {}

    def get_points(self, *args, **kwargs):
        raise TypeError('PrimActor exposes only pose; semantic points are unsupported')

    def get_mass(self, *args, **kwargs):
        raise TypeError('PrimActor exposes only pose; mass is unsupported')
