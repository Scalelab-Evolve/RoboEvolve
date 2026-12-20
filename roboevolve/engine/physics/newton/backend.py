"""Newton module; retain the upstream builder, asset views and solver managers."""
from importlib import import_module

from ..backend import UnsupportedCapabilityError
from .._isaaclab import IsaacLabPhysics, manager_name


class NewtonPhysics(IsaacLabPhysics):
    backend_id = "newton"
    launcher_backend = "newton_vbd"
    manager_prefix = "newton"
    # Individual solver/asset support still requires native integration checks.
    solver_configs = {
        "vbd": "VBDSolverCfg",
        "xpbd": "XPBDSolverCfg",
        "featherstone": "FeatherstoneSolverCfg",
        "mjwarp": "MJWarpSolverCfg",
        "kamino_padmm": "KaminoPADMMSolverCfg",
        "kamino_dvi": "KaminoDVISolverCfg",
        "mpm": "MPMSolverCfg",
    }

    def _initialize(self) -> None:
        super()._initialize()
        self._coordinate_sync = None
        if manager_name(self.sim) in {"newtonvbdmanager", "newtonxpbdmanager"}:
            # These solvers evolve body_q/body_qd. Isaac Lab 961760b binds free
            # rigid-object root reads to joint_q/joint_qd without refreshing them.
            # General articulations additionally have graph-captured republish
            # callbacks / actuator ordering; do not claim those are repaired here.
            if self.scene.articulations:
                raise UnsupportedCapabilityError(
                    "VBD/XPBD articulation state/actuator republishing is not adapted yet; "
                    "use the MuJoCo-Warp path for articulated tasks"
                )
            from newton import eval_ik

            self._coordinate_sync = eval_ik
            # Publish coordinates after every physical step. An outer Python
            # loop is intentional until publication is integrated into the SDK
            # graph before all of its joint-state consumers.
            self._set_native_steps(1)

    def _set_native_steps(self, count):
        super()._set_native_steps(1 if self._coordinate_sync is not None else count)

    def _native_handles_decimation(self) -> bool:
        return self._coordinate_sync is None and super()._native_handles_decimation()

    def _after_native_step(self) -> None:
        if self._coordinate_sync is not None:
            manager = self.sim.physics_manager
            state = manager.get_state_0()
            self._coordinate_sync(manager.get_model(), state, state.joint_q, state.joint_qd)

    @classmethod
    def make_isaaclab_config(cls, *, solver: str, solver_options=None, **options):
        try:
            config_name = cls.solver_configs[solver]
        except KeyError:
            raise ValueError(f"Unknown Newton solver {solver!r}; choose {tuple(cls.solver_configs)}") from None
        if "solver_cfg" in options:
            raise ValueError("Use solver and solver_options instead of a second solver_cfg")
        physics = import_module("isaaclab_newton.physics")
        solver_cfg = getattr(physics, config_name)(**(solver_options or {}))
        return physics.NewtonCfg(solver_cfg=solver_cfg, **options)
