"""Per-scene adapter composition; the owning Runtime retains its single clock."""
from __future__ import annotations

from .fabric import SceneDataBridge
from .physics import PhysicsBackend


class EngineContext:
    def __init__(self, physics: PhysicsBackend, *, fabric=None, render_frame=None):
        self.physics = physics
        self.particle_systems = {}
        self.fabric = fabric if fabric is not None else SceneDataBridge(source_factory=self.get_scene_data_source)
        self._render_frame = render_frame
        self._prepare_capture = None
        self._closed = False

    @classmethod
    def from_isaaclab(cls, sim, scene, *, physics_dt: float, decimation: int = 1):
        from .physics._isaaclab import bind_isaaclab_physics

        physics = bind_isaaclab_physics(sim, scene, physics_dt=physics_dt, decimation=decimation)
        context = cls(physics)
        geometry_writer = None
        def prepare_capture(env_ids=None):
            nonlocal geometry_writer
            if context.particle_systems:
                from .renderer._isaaclab.geometry import USDGeometryWriter
                if geometry_writer is None:
                    geometry_writer = USDGeometryWriter(sim.stage)
                frame = context.fabric.read()
                if env_ids is None:
                    geometry_writer.write(frame)
                else:
                    geometry_writer.write(frame, env_ids=env_ids)
        def render_frame():
            prepare_capture()
            return sim.render()
        context._prepare_capture = prepare_capture
        context._render_frame = render_frame
        return context

    def get_scene_data_source(self):
        source = self.physics.get_scene_data_source()
        if not self.particle_systems:
            return source
        from .physics.particles.system import ParticleSceneData
        return ParticleSceneData(source, tuple(self.particle_systems.values()))

    def register_particles(self, name, system):
        """Register during actor initialization, before renderer resources bind."""
        if name in self.particle_systems:
            raise ValueError(f'Particle system already registered: {name}')
        self.particle_systems[name] = system
        self.fabric.rebind(self.get_scene_data_source())

    def connect_renderer(self, renderer):
        """Connect only common endpoint interfaces; renderer owns native conversion."""
        self.fabric.connect(renderer)
        return renderer

    def rebind_scene_data(self):
        """Publish a rebuilt topology; callers must also rebind camera/render resources.

        This is a scene transaction boundary, never an implicit retry in read().
        The existing bridge retains monotonically increasing publication revisions.
        """
        if self._closed:
            raise RuntimeError("Engine context is closed")
        self.fabric.rebind(self.get_scene_data_source())

    def initialize(self):
        if self._closed:
            raise RuntimeError("Engine context is closed")
        self.physics.initialize()
        for system in self.particle_systems.values():
            system.reset()
        return self

    def step(self, *, steps=None, single=False, pre_step=None, post_step=None):
        """The scene supplies actor hooks. Registered geometry is never integrated here."""
        return self.physics.step(steps=steps, single=single, pre_step=pre_step, post_step=post_step)

    def reset(self, env_ids=None, *, state=None):
        result = self.physics.reset(env_ids, state=state)
        for system in self.particle_systems.values():
            system.reset(env_ids)
        return result

    def forward(self):
        self.physics.forward()

    def render(self):
        """Refresh the frontend only; image sampling is an explicit capture."""
        if self._closed:
            raise RuntimeError("Engine context is closed")
        self.physics._require_ready()
        if self._render_frame is not None:
            return self._render_frame()

    def prepare_capture(self, *, env_ids=None):
        """Publish dynamic geometry on the scene thread before taking a snapshot."""
        if self._prepare_capture is not None:
            self._prepare_capture(env_ids=env_ids)

    def capture(self, renderer, requests, *, physics_step_count: int = 0):
        """Sample images without advancing physics or refreshing other frontends."""
        self.prepare_capture()
        return renderer.capture(requests, physics_step_count=physics_step_count)

    def close(self):
        if self._closed:
            return
        try:
            if self.fabric is not None:
                self.fabric.close()
        finally:
            try:
                try:
                    errors = []
                    for system in self.particle_systems.values():
                        try:
                            system.close()
                        except Exception as error:
                            errors.append(error)
                    self.particle_systems.clear()
                    if errors:
                        raise ExceptionGroup('Particle system cleanup failed', errors)
                finally:
                    self.physics.close()
            finally:
                self._render_frame = None
                self._prepare_capture = None
                self._closed = True
