"""MuJoCo-Warp solver construction and step extensions, selected by the Newton bridge."""
from __future__ import annotations

from functools import lru_cache

from .noslip import Noslip


@lru_cache(maxsize=1)
def _get_mujoco_solver_class():
    """RoboEvolve's MuJoCo solver; defined once the runtime has selected its Newton SDK."""
    import newton

    class MuJoCoSolver(newton.solvers.SolverMuJoCo):
        """The SDK's MuJoCo-Warp solver plus what MuJoCo scenes need and it or Newton's conversion lacks.

        Newton builds the MuJoCo spec from its own model and compiles it inside
        one conversion routine. This class lets ``extensions`` edit that spec
        just before it is compiled and run its mechanisms around every step;
        state mapping, contacts and control stay the SDK's.

        ``noslip_iterations`` adds MuJoCo's noslip pass, which MuJoCo-Warp does
        not implement: after the constraint solver, friction forces are solved
        again without the regularization that lets soft contacts creep.
        ``native_ccd=False`` sends box-box pairs through MuJoCo-Warp's primitive
        routine, which returns the multi-point manifolds of MuJoCo; its convex
        routine reports a single point for an edge resting on a face.
        """

        def __init__(self, model, *, extensions=None, noslip_iterations=2, native_ccd=False,
                     implicit_free_bodies=False, arena_bytes=None, step_dt=0.002, **options):
            from math import isfinite
            from .mechanisms import MuJoCoExtensions
            from .options import validate_options

            options.setdefault("cone", "elliptic")
            options.setdefault("integrator", "implicitfast")
            options.setdefault("impratio", 10.0)
            options.setdefault("enable_multiccd", True)
            validate_options(noslip_iterations, native_ccd, options)
            if isinstance(step_dt, bool) or not isfinite(step_dt) or step_dt <= 0:
                raise ValueError("step_dt must be finite and positive")
            mujoco, mjw = type(self).import_mujoco()
            versions = [tuple(str(module.__version__).split(".")[:2]) for module in (mujoco, mjw)]
            if versions[0] != versions[1] or versions[0] not in (("3", "11"), ("3", "12")):
                raise RuntimeError("mujoco-autobio requires matching MuJoCo/MuJoCo-Warp 3.11.x or 3.12.x")
            extensions = extensions if extensions is not None else MuJoCoExtensions({})
            extensions.validate(model, options)
            # USD joint frames and limits already use Newton's zero coordinate.
            # Keep MuJoCo in that coordinate too: the SDK adds native ref to
            # state, but its dynamic limit updates do not apply that offset.
            # Authored springref is already a position in these normalized
            # coordinates (e.g. an open centrifuge lid), so preserve it.
            native = getattr(model, 'mujoco', None)
            reference = getattr(native, 'dof_ref', None)
            if reference is not None:
                reference.zero_()
            self.extensions = extensions
            self.noslip_iterations, self.native_ccd = noslip_iterations, native_ccd
            self.arena_bytes = arena_bytes
            self.step_dt = float(step_dt)
            if self.noslip_iterations:
                # MuJoCo-Warp AUTO switches to sparse above 32 DOFs, including co-resident environments.
                # The noslip pass indexes dense J; select its layout before allocating native buffers.
                # The SDK's own dense size limit remains enforced; this is not an unbounded-parallel path.
                options["jacobian"] = "dense"
            super().__init__(model, **options)
            extensions.attach(self, model)
            if self.noslip_iterations:
                self._prepare_noslip()
            self._free_body_implicit = None
            if noslip_iterations or implicit_free_bodies:
                from .integrator import FreeBodyImplicit

                self._free_body_implicit = FreeBodyImplicit(self)

        def _convert_to_mjc(self, model, *args, **options):
            mujoco, mujoco_warp = type(self).import_mujoco()
            extensions, edits = self.extensions, []

            class Spec:
                """The real MjSpec, except that compile() applies the extensions first."""

                def __init__(self):
                    object.__setattr__(self, "_spec", mujoco.MjSpec())

                def __getattr__(self, name):
                    return getattr(self._spec, name)

                def __setattr__(self, name, value):
                    setattr(self._spec, name, value)

                def compile(spec):
                    spec._spec.option.timestep = self.step_dt
                    if self.arena_bytes is not None:
                        spec._spec.memory = self.arena_bytes
                    # Newton locks kinematic bodies with large armature. Their
                    # contacts with other immovable bodies have no physical
                    # response and can overwhelm small dynamic contacts.
                    immovable = {str(name).replace('/', '_') for name, flags in
                                 zip(model.body_label, model.body_flags.numpy())
                                 if int(flags) & int(newton.BodyFlags.KINEMATIC)}
                    immovable.add('world')
                    for body in spec._spec.bodies[1:]:
                        if not body.joints and body.parent.name in immovable:
                            immovable.add(body.name)
                    names = [body.name for body in spec._spec.bodies if body.name in immovable]
                    excluded = {frozenset((pair.bodyname1, pair.bodyname2)) for pair in spec._spec.excludes}
                    for i, first in enumerate(names):
                        for second in names[:i]:
                            if frozenset((first, second)) not in excluded:
                                spec._spec.add_exclude(bodyname1=first, bodyname2=second)
                    # Newton leaves rigid joint mimics at MuJoCo's soft 20 ms
                    # default. Light virtual gripper drivers then lose closing
                    # force under load. Use the native two-step stability bound;
                    # authored mechanism locks are added afterwards unchanged.
                    for equality in spec._spec.equalities:
                        if equality.type == mujoco.mjtEq.mjEQ_JOINT and equality.name2:
                            equality.solref = [2.0 * self.step_dt, 1.0]
                    extensions.edit_spec(mujoco, spec._spec, model)
                    if not self.native_ccd:
                        spec._spec.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
                    edits.append(spec._spec)
                    return spec._spec.compile()

            class Module:
                MjSpec = Spec

                def __getattr__(self, name):
                    return getattr(mujoco, name)

            # The conversion asks the instance for its mujoco module; hand it one whose spec has the hook.
            self.import_mujoco = lambda: (Module(), mujoco_warp)
            try:
                result = super()._convert_to_mjc(model, *args, **options)
            finally:
                del self.import_mujoco
            if len(edits) != 1:
                raise RuntimeError("The SDK's MuJoCo conversion no longer compiles its spec through MjSpec.compile()")
            return result

        def step(self, state_in, state_out, control, contacts, dt):
            if self.extensions.button_keys and dt != self.step_dt:
                raise ValueError("Button repeat periods require the configured fixed step_dt")
            self.extensions.apply(state_in, control)
            super().step(state_in, state_out, control, contacts, dt)
            # MuJoCo's xpos describes the pre-integration pose; publish the accepted
            # joint coordinates and derived bodies at the same time to asset views.
            newton.eval_fk(self.model, state_out.joint_q, state_out.joint_qd, state_out)
            self.extensions.observe()

        def reset(self, state, world_mask=None, flags=None):
            super().reset(state, world_mask=world_mask, flags=flags)
            self.extensions.reset(world_mask)

        def _prepare_noslip(self):
            """Check that the step below matches this model and allocate the pass's work arrays."""
            import warp as wp
            mujoco, _ = type(self).import_mujoco()
            m, d, options = self.mjw_model, self.mjw_data, self.mj_model.opt
            if (options.cone != mujoco.mjtCone.mjCONE_ELLIPTIC or m.is_sparse or m.callback.control is not None
                    or options.integrator not in (mujoco.mjtIntegrator.mjINT_EULER, mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
                    or options.enableflags & (mujoco.mjtEnableBit.mjENBL_ENERGY | mujoco.mjtEnableBit.mjENBL_SLEEP)):
                raise ValueError("Noslip needs elliptic cones, a dense constraint Jacobian, "
                                 "the Euler or implicitfast integrator, and no energy, sleep or control callback")
            device = self.model.device
            nv = int(self.mj_model.nv)
            self._noslip = Noslip(m, d)
            self._noslip_qacc = wp.zeros((d.nworld, nv), dtype=float, device=device)
            self._noslip_euler = options.integrator == mujoco.mjtIntegrator.mjINT_EULER

        def _mujoco_warp_step(self):
            guard = self.extensions.terminal_guard
            if guard is None:
                return self._integrate()
            guard.apply(True)
            try:
                result = self._integrate()
                if self.extensions.thread_guide is not None:
                    self.extensions.thread_guide.project(self.extensions.reset_revision)
                return result
            finally:
                guard.apply(False)

        def _integrate(self):
            if not self.noslip_iterations:
                if self._free_body_implicit is not None and self._free_body_implicit.enabled:
                    self._mujoco_warp.forward(self.mjw_model, self.mjw_data)
                    self._free_body_implicit.step(self)
                    return
                return super()._mujoco_warp_step()
            import warp as wp
            mjw, m, d = self._mujoco_warp, self.mjw_model, self.mjw_data
            # mujoco_warp.step(), with the noslip pass between the constraint solver and what uses its result.
            mjw.fwd_position(m, d, factorize=False)
            d.sensordata.zero_()
            mjw.sensor_pos(m, d)
            d.energy.zero_()
            mjw.fwd_velocity(m, d)
            mjw.sensor_vel(m, d)
            mjw.fwd_actuation(m, d)
            mjw.fwd_acceleration(m, d, factorize=True)
            mjw.solve(m, d)
            # MuJoCo warm-starts the next solve from the acceleration before the noslip pass.
            wp.copy(self._noslip_qacc, d.qacc)
            self._noslip.apply(m, d, self.noslip_iterations, float(self.mj_model.opt.noslip_tolerance))
            mjw.sensor_acc(m, d)
            if self._noslip_euler:
                mjw.euler(m, d)
            elif self._free_body_implicit.enabled:
                self._free_body_implicit.step(self)
            else:
                mjw.implicit(m, d)
            wp.copy(d.qacc_warmstart, self._noslip_qacc)

    return MuJoCoSolver
