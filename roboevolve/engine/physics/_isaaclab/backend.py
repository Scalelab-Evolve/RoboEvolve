"""Borrow Isaac Lab's SimulationContext and InteractiveScene without restarting them.

    Protocol reference: IsaacLab 961760b, PhysicsManager / ManagerBasedEnv.
    This is delegation code, not a vendored copy of the upstream managers.
"""
from __future__ import annotations

from math import isclose

from ..backend import PhysicsBackend, StepResult


def manager_name(sim) -> str:
    manager = sim.physics_manager
    if isinstance(manager, str):
        return manager.rsplit(":", 1)[-1].lower()
    return (manager.__name__ if isinstance(manager, type) else type(manager).__name__).lower()


class IsaacLabPhysics(PhysicsBackend):
    backend_id = "isaaclab"
    capabilities = frozenset({"isaaclab_assets", "subset_reset", "scene_data"})
    manager_prefix: str | None = None

    def __init__(self, *, sim, scene, physics_dt: float, decimation: int = 1):
        super().__init__(physics_dt=physics_dt, decimation=decimation)
        self.sim = sim
        self.scene = scene

    def _initialize(self) -> None:
        if self.manager_prefix and not manager_name(self.sim).startswith(self.manager_prefix):
            raise ValueError(f"{self.backend_id} cannot wrap {manager_name(self.sim)}")
        if not isclose(float(self.sim.get_physics_dt()), self.physics_dt, rel_tol=1e-12):
            raise ValueError("Adapter physics_dt must match the existing SimulationContext")
        # The launcher/SimulationContext already initialized the manager and model.
        # Reinitializing either here would destroy existing asset and sensor views.
        self.sim.physics_manager.set_decimation(self.decimation)
        self._native_steps = self.decimation

    def _set_native_steps(self, count):
        # Newton invalidates the CUDA graph even when given the same count.
        if count != self._native_steps:
            self.sim.physics_manager.set_decimation(count)
            self._native_steps = count

    def _step(self) -> StepResult:
        return self._step_sequence(self.decimation, None, None)

    def _step_sequence(self, steps, pre_step, post_step):
        hooked = pre_step is not None or post_step is not None
        folded = not hooked and self._native_handles_decimation()
        native_steps = steps if folded else 1
        dt = self.physics_dt * native_steps
        previous = self._native_steps
        if hooked or folded:
            self._set_native_steps(native_steps)
        try:
            for _ in range(steps // native_steps):
                if pre_step is not None:
                    pre_step(self.physics_dt)
                self.scene.write_data_to_sim()
                self.sim.step(render=False)
                if not self.sim.is_playing():
                    raise RuntimeError("Simulation stopped before the control frame completed")
                self._after_native_step()
                self.scene.update(dt=dt)
                if post_step is not None:
                    post_step(self.physics_dt)
        finally:
            # One-off manual steps must leave the preceding native mode intact.
            if steps != self.decimation:
                self._set_native_steps(previous)
        return StepResult(steps, self.physics_dt * steps)

    def _native_handles_decimation(self) -> bool:
        return self.sim.physics_manager.handles_decimation()

    def _after_native_step(self) -> None:
        """Publish solver-specific derived state before refreshing asset caches."""

    def _forward(self) -> None:
        self.scene.write_data_to_sim()
        self.sim.forward()

    def _reset(self, env_ids, *, state):
        if state is None:
            raise ValueError("Isaac Lab reset requires an explicit initial/snapshot state")
        # PhysicsManager.reset is a model lifecycle operation, not an env reset.
        self.scene.reset(env_ids)
        result = self.scene.reset_to(state, env_ids, is_relative=False)
        self._forward()
        return result

    def get_state(self):
        self._require_ready()
        return self.scene.get_state(is_relative=False)

    def get_scene_data_source(self):
        self._require_ready()
        from .scene_data import IsaacLabSceneData
        # The bridge owns this source for one topology generation. Explicit
        # reacquisition after a native rebuild must not retain the old provider
        # or its matrix buffers (the backend may replace either on reset).
        return IsaacLabSceneData(self.sim.get_scene_data_provider,
                                 require_ready=self._require_ready)

    def _close(self) -> None:
        # Borrowed resources: BaseScene/SimulationContext retains teardown ownership.
        self.scene = None
        self.sim = None


def bind_isaaclab_physics(sim, scene, *, physics_dt: float, decimation: int = 1):
    from .. import physics_backends

    name = manager_name(sim)
    key = ("mujoco-autobio" if name.startswith("newtonmjwarpautobio") else
           "mujoco" if name.startswith("newtonmjwarp") else
           "newton" if name.startswith("newton") else
           "physx" if name.startswith("physx") else None)
    cls = physics_backends.resolve(key) if key else IsaacLabPhysics
    return cls(sim=sim, scene=scene, physics_dt=physics_dt, decimation=decimation)
