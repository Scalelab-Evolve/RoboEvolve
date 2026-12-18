"""MuJoCo's local free-body implicit solve, adapted for Warp 3.11/3.12."""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _free_body_kernel():
    import warp as wp

    mat66 = wp.types.matrix((6, 6), wp.float64)
    vec6 = wp.types.vector(6, wp.float64)

    @wp.kernel
    def correct(
        bodies: wp.array[int], qstarts: wp.array[int], dstarts: wp.array[int],
        timestep: wp.array[float], body_mass: wp.array2d[float], body_com: wp.array2d[wp.vec3],
        armature: wp.array2d[float], rowadr: wp.array[int], col: wp.array[int], madr: wp.array[int],
        mass: wp.array2d[float], smooth: wp.array2d[float],
        qpos: wp.array2d[float], qvel: wp.array2d[float], force: wp.array2d[float],
        acceleration: wp.array2d[float],
    ):
        world, index = wp.tid()
        body, qi, vi = bodies[index], qstarts[index], dstarts[index]
        dt = wp.float64(timestep[world % timestep.shape[0]])
        m = wp.float64(body_mass[world % body_mass.shape[0], body])
        r = wp.vec3d(body_com[world % body_com.shape[0], body])
        w = wp.vec3d(wp.vec3(qvel[world, vi + 3], qvel[world, vi + 4], qvel[world, vi + 5]))
        rotation = wp.quat_to_matrix(wp.quatd(wp.quat(
            qpos[world, qi + 4], qpos[world, qi + 5], qpos[world, qi + 6], qpos[world, qi + 3])))
        block = mat66()
        inertia = wp.mat33d()
        for i in range(6):
            for k in range(rowadr[vi + i], rowadr[vi + i + 1]):
                j = col[k] - vi
                if j >= 0 and j < 6:
                    block[i, j] = wp.float64(smooth[world, madr[k]])
                    if i >= 3 and j >= 3:
                        inertia[i - 3, j - 3] = wp.float64(mass[world, madr[k]])
        for i in range(3):
            inertia[i, i] -= wp.float64(armature[world % armature.shape[0], vi + 3 + i])

        # Derivative of the centrifugal force and w x (I_origin w), in the
        # free joint's mixed world-linear / body-angular velocity coordinates.
        linear = m * rotation * (wp.dot(w, r) * wp.identity(3, dtype=wp.float64)
                                 + wp.outer(w, r) - wp.float64(2.0) * wp.outer(r, w))
        angular = wp.skew(w) * inertia - wp.skew(inertia * w)
        for i in range(3):
            for j in range(3):
                block[i, j + 3] += dt * linear[i, j]
                block[i + 3, j + 3] += dt * angular[i, j]

        # The velocity derivative is not symmetric; use a pivoted local LU
        # solve, not the Cholesky factor used for the articulated trees.
        rhs = vec6()
        for i in range(6):
            rhs[i] = wp.float64(force[world, vi + i])
        for k in range(6):
            pivot = k
            for i in range(k + 1, 6):
                if wp.abs(block[i, k]) > wp.abs(block[pivot, k]):
                    pivot = i
            if pivot != k:
                for j in range(6):
                    value = block[k, j]
                    block[k, j] = block[pivot, j]
                    block[pivot, j] = value
                value = rhs[k]
                rhs[k] = rhs[pivot]
                rhs[pivot] = value
            for i in range(k + 1, 6):
                scale = block[i, k] / block[k, k]
                for j in range(k + 1, 6):
                    block[i, j] -= scale * block[k, j]
                rhs[i] -= scale * rhs[k]
        answer = vec6()
        for back in range(6):
            i = 5 - back
            value = rhs[i]
            for j in range(i + 1, 6):
                value -= block[i, j] * answer[j]
            answer[i] = value / block[i, i]
        for i in range(6):
            acceleration[world, vi + i] = wp.float32(answer[i])

    return correct


class FreeBodyImplicit:
    """Keep native implicitfast for trees; include free-body bias derivatives.

    No mass, damping, contact, timestep or velocity limits are changed. This
    matches the standalone-body treatment in CPU MuJoCo 3.11. Fluid derivatives
    and massive fixed descendants need separate treatment and are left native.
    """

    def __init__(self, solver):
        import mujoco
        import numpy as np
        import warp as wp

        m, d, cpu = solver.mjw_model, solver.mjw_data, solver.mj_model
        self.enabled = False
        if (cpu.opt.integrator != mujoco.mjtIntegrator.mjINT_IMPLICITFAST
                or cpu.opt.density or cpu.opt.viscosity):
            return
        joints = [j for j in range(cpu.njnt)
                  if cpu.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                  and cpu.body_mass[cpu.jnt_bodyid[j]] == cpu.body_subtreemass[cpu.jnt_bodyid[j]]]
        if not joints:
            return
        if tuple(str(solver._mujoco_warp.__version__).split(".")[:2]) not in (("3", "11"), ("3", "12")):
            raise RuntimeError("The free-body implicit solve requires mujoco_warp 3.11.x or 3.12.x")
        self.enabled = True
        device = solver.model.device
        self.indices = [wp.array(np.asarray(values, dtype=np.int32), dtype=int, device=device)
                        for values in (cpu.jnt_bodyid[joints], cpu.jnt_qposadr[joints], cpu.jnt_dofadr[joints])]
        self.smooth = wp.empty_like(d.M)
        self.factor = wp.empty_like(d.qLD)
        self.diagonal = wp.empty_like(d.qLDiagInv)
        self.acceleration = wp.empty_like(d.qacc)

    def step(self, solver):
        import warp as wp
        from mujoco_warp._src import derivative, forward, smooth
        from mujoco_warp._src.types import DisableBit

        m, d = solver.mjw_model, solver.mjw_data
        # Same smooth-force derivative and factorization as Warp implicitfast.
        disabled = m.opt.disableflags
        flags = DisableBit.ACTUATION | DisableBit.SPRING | DisableBit.DAMPER
        if disabled & flags != flags:
            derivative.deriv_smooth_vel(m, d, self.smooth)
            smooth.factor_solve_i(m, d, self.smooth, self.factor, self.diagonal, self.acceleration, d.efc.Ma)
        else:
            wp.copy(self.smooth, d.M)
            wp.copy(self.acceleration, d.qacc)
        wp.launch(_free_body_kernel(), dim=(d.nworld, len(self.indices[0])), device=solver.model.device,
                  inputs=[*self.indices, m.opt.timestep, m.body_mass, m.body_ipos, m.dof_armature,
                          m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr, d.M, self.smooth,
                          d.qpos, d.qvel, d.efc.Ma], outputs=[self.acceleration])
        forward._advance(m, d, self.acceleration)
