"""Isaac Lab solver-construction hook; upstream owns assets, stepping and publication."""
from copy import deepcopy

from ..newton.compat import patch_articulation_view, patch_rigid_layouts

# Manager implementations load after Kit startup, before articulation adapters.
patch_articulation_view()
patch_rigid_layouts()

from isaaclab_newton.physics import NewtonMJWarpManager
from newton.solvers import SolverMuJoCo

from .mechanisms import MuJoCoExtensions
from .solver import _get_mujoco_solver_class


class NewtonMJWarpAutobioManager(NewtonMJWarpManager):
    @classmethod
    def start_simulation(cls):
        from isaaclab.sim import SimulationContext
        from isaaclab_newton.physics.newton_manager_cfg import NewtonBuilderCfg

        sim = SimulationContext.instance()
        builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        # Prestartup USD edits disable eager physics replication. Newton still
        # needs the clone plan imported before finalization and asset binding.
        if sim.get_clone_plan() is not None and not builder.body_count and not builder.shape_count:
            cls.instantiate_builder_from_stage()
        super().start_simulation()

    @classmethod
    def create_builder(cls, up_axis=None, *, physics_cfg=None, **kwargs):
        from isaaclab.physics import PhysicsManager

        cfg = PhysicsManager._cfg if physics_cfg is None else physics_cfg
        builder = super().create_builder(up_axis, physics_cfg=cfg, **kwargs)
        builder.default_joint_cfg.armature = cfg.solver_cfg.joint_armature
        return builder

    @classmethod
    def _create_solver(cls, model, solver_cfg):
        from pxr import Usd, UsdGeom
        from isaaclab.sim import get_current_stage

        specs = deepcopy(solver_cfg.mechanisms)
        from .assets import stage_declarations
        authored, pairs = stage_declarations(get_current_stage(), model)
        if specs.keys() & authored.keys() or solver_cfg.contact_pairs.keys() & pairs.keys():
            raise ValueError('Mechanisms/contact pairs must be declared either on assets or in solver options')
        specs.update(authored)
        pairs = {**deepcopy(solver_cfg.contact_pairs), **pairs}
        # USD transforms are row-vector matrices; the mechanism contract uses columns.
        for spec in specs.values():
            if spec.get("buttons"):
                stage = get_current_stage()
                import numpy as np
                matrices = []
                for path in spec.get('world_paths', [spec['prim_path']]):
                    prim = stage.GetPrimAtPath(path)
                    if not prim:
                        raise ValueError(f'Missing button owner {path!r}')
                    matrices.append(np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                        Usd.TimeCode.Default())).T.copy())
                spec['world_matrix'], spec['world_matrices'] = matrices[0], matrices
        kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
        kwargs.pop("ls_parallel", None)
        if any(spec.get('buttons') for spec in specs.values()):
            kwargs['disable_sensors'] = False
        return _get_mujoco_solver_class()(
            model, extensions=MuJoCoExtensions(specs, pairs),
            noslip_iterations=solver_cfg.noslip_iterations, native_ccd=solver_cfg.native_ccd,
            implicit_free_bodies=solver_cfg.implicit_free_bodies, arena_bytes=solver_cfg.arena_bytes,
            step_dt=cls.get_solver_dt(), **kwargs,
        )
