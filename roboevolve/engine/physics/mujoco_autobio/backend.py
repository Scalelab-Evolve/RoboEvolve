"""Borrow Isaac Lab resources while keeping Autobio solver extensions local."""
from copy import deepcopy

from ..mujoco import MuJoCoPhysics


class MuJoCoAutobioPhysics(MuJoCoPhysics):
    backend_id = "mujoco-autobio"
    manager_prefix = "newtonmjwarpautobio"
    implementation = "roboevolve.engine.physics.mujoco_autobio.manager.NewtonMJWarpAutobioManager"

    @staticmethod
    def make_isaaclab_config(*, solver_options=None, **options):
        # This configuration is constructed before Kit starts. Importing Newton
        # here loads USD through newton_usd_schemas and conflicts with Kit's USD.
        # The manager import boundary installs the actuator compatibility alias
        # after Kit owns the native libraries.
        from isaaclab_newton.physics import NewtonCfg, NewtonShapeCfg

        from .config import MuJoCoAutobioSolverCfg

        if "solver_cfg" in options:
            raise ValueError("Use solver_options instead of a second solver_cfg")
        if options.get("deterministic_mode", "not_guaranteed") != "not_guaranteed":
            raise ValueError("Autobio's custom kernels do not provide a determinism guarantee")
        options.setdefault("default_shape_cfg", NewtonShapeCfg(ke=10000., kd=1000., mu=1.))
        return NewtonCfg(solver_cfg=MuJoCoAutobioSolverCfg(**(solver_options or {})), **options)

    # The SDK must not replace the custom solver during its configuration scan.
    launcher_backend = None

    @classmethod
    def launch_config(cls, base_cfg):
        if base_cfg is None:
            return cls.make_isaaclab_config()
        from isaaclab.physics import PhysicsCfg
        from isaaclab_newton.physics import NewtonCfg
        from .config import MuJoCoAutobioSolverCfg

        result = deepcopy(base_cfg)
        # Runtime accepts either a PhysicsCfg or its scene configuration tree.
        # Discriminate the declared input types once at this launch boundary.
        tree = not isinstance(result, PhysicsCfg)
        physics = result.sim.physics if tree else result
        if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MuJoCoAutobioSolverCfg):
            selected = cls.make_isaaclab_config()
            # Preserve shared physics settings, but install this backend's solver.
            for name in vars(selected).keys() & vars(physics).keys() - {"solver_cfg", "class_type"}:
                setattr(selected, name, deepcopy(getattr(physics, name)))
            physics = selected
        if tree:
            result.sim.physics = physics
            return result
        return physics

    def _initialize(self) -> None:
        super()._initialize()
        from .solver import _get_mujoco_solver_class

        if not isinstance(self.sim.physics_manager._solver, _get_mujoco_solver_class()):
            raise ValueError("mujoco-autobio requires its own configured solver before sim.reset()")

    def get_mechanism_state(self, name, *, env_id=0):
        """Optional native port; common physics state remains the Isaac Lab scene state."""
        self._require_ready()
        return self.sim.physics_manager._solver.extensions.state(name, env_id=env_id)

    def get_contact_pair_counts(self, key, *, env_id=0):
        self._require_ready()
        return self.sim.physics_manager._solver.extensions.pair_contacts(key, env_id=env_id)
