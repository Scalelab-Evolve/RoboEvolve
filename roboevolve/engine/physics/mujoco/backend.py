"""MuJoCo module backed by Isaac Lab -> Newton -> MuJoCo-Warp.

This module does not implement the standalone CPU MuJoCo/MJCF runtime.
"""
from ..newton import NewtonPhysics


class MuJoCoPhysics(NewtonPhysics):
    backend_id = "mujoco"
    launcher_backend = "newton_mjwarp"
    manager_prefix = "newtonmjwarp"
    implementation = "isaaclab_newton.physics.NewtonMJWarpManager"
    default_integrator = "implicitfast"

    @classmethod
    def make_isaaclab_config(cls, *, solver_options=None, **options):
        return NewtonPhysics.make_isaaclab_config(
            solver="mjwarp",
            solver_options={"integrator": cls.default_integrator, **(solver_options or {})},
            **options,
        )
