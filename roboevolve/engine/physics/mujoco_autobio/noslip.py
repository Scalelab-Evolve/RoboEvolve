"""Dense elliptic-cone noslip pass. SDK capacity restrictions remain unchanged."""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _get_noslip_kernels():
    """MuJoCo's noslip pass for elliptic friction cones; parallel row solves and ordered world-local sweeps.

    A projected Gauss-Seidel sweep over joint friction losses and the friction rows of
    contacts, with the normal forces fixed and without regularization. It works on
    ``qacc = qacc_smooth + M^-1 J' force`` and the columns ``M^-1 J'`` of the swept rows.
    """
    import mujoco
    import warp as wp

    # Annotations are evaluated by name in each function's own scope, so the fixed-size types are
    # spelled out where a body does not also construct them.
    friction_dof = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
    friction_tendon = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)
    vec5 = wp.types.vector(5, wp.float64)
    mat55 = wp.types.matrix((5, 5), wp.float64)
    smallest = wp.float64(1.0e-15)  # mjMINVAL
    threshold = wp.float64(1.0e-10)

    @wp.func
    def solve(factor: wp.array3d[float], world: int, nv: int, rows: wp.array3d[float], row: int):
        """In place: ``rows[world, row] <- M^-1 rows[world, row]`` with the Cholesky factor of M."""
        for i in range(nv):
            value = wp.float32(rows[world, row, i])
            for k in range(i):
                value -= factor[world, i, k] * rows[world, row, k]
            rows[world, row, i] = value / factor[world, i, i]
        for back in range(nv):
            i = nv - 1 - back
            value = rows[world, row, i]
            for k in range(i + 1, nv):
                value -= factor[world, k, i] * rows[world, row, k]
            rows[world, row, i] = value / factor[world, i, i]

    @wp.func
    def cholesky_solve(lower: wp.types.matrix((5, 5), wp.float64), right: vec5, n: int):
        result = vec5()
        for i in range(n):
            value = wp.float64(right[i])
            for k in range(i):
                value -= lower[i, k] * result[k]
            result[i] = value / lower[i, i]
        for back in range(n):
            i = n - 1 - back
            value = result[i]
            for k in range(i + 1, n):
                value -= lower[k, i] * result[k]
            result[i] = value / lower[i, i]
        return result

    @wp.func
    def friction_in_cone(A: mat55, b: vec5, mu: vec5, radius: wp.float64, n: int):
        """mju_QCQP: minimize ``x'Ax/2 + b'x`` with ``sum((x_i / mu_i)^2) <= radius^2``; also whether the bound is active."""
        scaled = mat55()
        right = vec5()
        for i in range(n):
            right[i] = b[i] * mu[i]
            for j in range(n):
                scaled[i, j] = A[i, j] * mu[i] * mu[j]
        multiplier = wp.float64(0.0)
        result = vec5()
        for _ in range(20):
            lower = mat55()
            determinant = wp.float64(1.0)
            deficient = bool(False)
            for j in range(n):
                value = scaled[j, j] + multiplier
                for k in range(j):
                    value -= lower[j, k] * lower[j, k]
                if value < threshold:
                    deficient = True
                    value = threshold
                determinant *= value
                lower[j, j] = wp.sqrt(value)
                for i in range(j + 1, n):
                    value = scaled[i, j]
                    for k in range(j):
                        value -= lower[i, k] * lower[j, k]
                    lower[i, j] = value / lower[j, j]
            # Two and three friction dimensions test the determinant, more test every pivot.
            if (n <= 3 and determinant < threshold) or (n > 3 and deficient):
                return vec5(), False
            result = -cholesky_solve(lower, right, n)
            excess = -radius * radius
            for i in range(n):
                excess += result[i] * result[i]
            if excess < threshold:
                break
            direction = cholesky_solve(lower, result, n)
            slope = wp.float64(0.0)
            for i in range(n):
                slope -= wp.float64(2.0) * result[i] * direction[i]
            step = -excess / slope
            if step < threshold:
                break
            multiplier += step
        for i in range(n):
            result[i] = result[i] * mu[i]
        return result, multiplier != wp.float64(0.0)

    @wp.kernel
    def factorize(
        nv: int, mass_rowadr: wp.array[int], mass_col: wp.array[int], mass_adr: wp.array[int],
        mass: wp.array2d[float], nacon: wp.array[int], contact_world: wp.array[int],
        contact_dim: wp.array[int], contact_row: wp.array2d[int],
        factor: wp.array3d[float], contacts: wp.array2d[int], counts: wp.array[int],
    ):
        world = wp.tid()
        # Dense mass matrix and its Cholesky factor (lower triangle).
        for i in range(nv):
            for j in range(nv):
                factor[world, i, j] = 0.0
            for k in range(mass_rowadr[i], mass_rowadr[i + 1]):
                factor[world, i, mass_col[k]] = mass[world, mass_adr[k]]
        for j in range(nv):
            value = factor[world, j, j]
            for k in range(j):
                value -= factor[world, j, k] * factor[world, j, k]
            diagonal = wp.sqrt(value)
            factor[world, j, j] = diagonal
            for i in range(j + 1, nv):
                value = factor[world, i, j]
                for k in range(j):
                    value -= factor[world, i, k] * factor[world, j, k]
                factor[world, i, j] = value / diagonal

        # Compact once, preserving the original contact order for Gauss-Seidel.
        count = int(0)
        for contact in range(nacon[0]):
            if contact_world[contact] == world and contact_dim[contact] > 1 and contact_row[contact, 0] >= 0:
                contacts[world, count] = contact
                count += 1
        counts[world] = count

    @wp.kernel
    def prepare_rows(
        nv: int, nefc: wp.array[int], efc_J: wp.array3d[float], efc_force: wp.array2d[float],
        qacc_smooth: wp.array2d[float], factor: wp.array3d[float], work: wp.array3d[float],
    ):
        world, row = wp.tid()
        running = work.shape[1] - 2
        if row < nefc[world]:
            for i in range(nv):
                work[world, row, i] = efc_J[world, row, i]
            solve(factor, world, nv, work, row)
        elif row == running:
            for i in range(nv):
                value = float(0.0)
                for k in range(nefc[world]):
                    value += efc_J[world, k, i] * efc_force[world, k]
                work[world, running, i] = value
            solve(factor, world, nv, work, running)
            for i in range(nv):
                work[world, running, i] += qacc_smooth[world, i]

    @wp.kernel
    def noslip(
        nv: int, iterations: int, tolerance: float, meaninertia: wp.array[float],
        qacc_smooth: wp.array2d[float], qfrc_smooth: wp.array2d[float],
        nefc: wp.array[int], efc_type: wp.array2d[int], efc_J: wp.array3d[float], efc_aref: wp.array2d[float],
        efc_D: wp.array2d[float], efc_frictionloss: wp.array2d[float],
        contacts: wp.array2d[int], counts: wp.array[int], contact_dim: wp.array[int],
        contact_friction: wp.array[wp.types.vector(5, wp.float32)], contact_row: wp.array2d[int],
        factor: wp.array3d[float], work: wp.array3d[float],
        efc_force: wp.array2d[float], qfrc_constraint: wp.array2d[float], qacc: wp.array2d[float],
        efc_Ma: wp.array2d[float],
    ):
        world = wp.tid()
        rows = nefc[world]
        running = work.shape[1] - 2

        scale = wp.float64(1.0) / (wp.float64(meaninertia[world % meaninertia.shape[0]]) * wp.float64(wp.max(1, nv)))
        for iteration in range(iterations):
            improvement = wp.float64(0.0)
            if iteration == 0:
                for k in range(rows):
                    improvement += wp.float64(0.5) * wp.float64(efc_force[world, k]) * wp.float64(efc_force[world, k]) / wp.float64(efc_D[world, k])

            for k in range(rows):
                if efc_type[world, k] == friction_dof or efc_type[world, k] == friction_tendon:
                    residual = -wp.float64(efc_aref[world, k])
                    inertia = wp.float64(0.0)
                    for i in range(nv):
                        residual += wp.float64(efc_J[world, k, i]) * wp.float64(work[world, running, i])
                        inertia += wp.float64(efc_J[world, k, i]) * wp.float64(work[world, k, i])
                    old = wp.float64(efc_force[world, k])
                    limit = wp.float64(efc_frictionloss[world, k])
                    delta = wp.clamp(old - residual / wp.max(smallest, inertia), -limit, limit) - old
                    change = wp.float64(0.5) * delta * delta * inertia + delta * residual
                    # A step that raises the cost is not taken.
                    if change <= threshold:
                        efc_force[world, k] = wp.float32(old + delta)
                        for i in range(nv):
                            work[world, running, i] += wp.float32(delta) * work[world, k, i]
                        improvement -= change

            for index in range(counts[world]):
                contact = contacts[world, index]
                n = contact_dim[contact] - 1
                normal = wp.float64(efc_force[world, contact_row[contact, 0]])
                residuals = vec5()
                before = vec5()
                mu = vec5()
                block = mat55()
                for a in range(n):
                    ka = contact_row[contact, a + 1]
                    total = -wp.float64(efc_aref[world, ka])
                    for i in range(nv):
                        total += wp.float64(efc_J[world, ka, i]) * wp.float64(work[world, running, i])
                    residuals[a] = total
                    before[a] = wp.float64(efc_force[world, ka])
                    mu[a] = wp.float64(contact_friction[contact][a])
                    for b in range(n):
                        kb = contact_row[contact, b + 1]
                        total = wp.float64(0.0)
                        for i in range(nv):
                            total += wp.float64(efc_J[world, ka, i]) * wp.float64(work[world, kb, i])
                        block[a, b] = total
                linear = vec5()
                for a in range(n):
                    linear[a] = residuals[a]
                    for b in range(n):
                        linear[a] -= block[a, b] * before[b]
                after = vec5()
                if normal >= smallest:
                    after, active = friction_in_cone(block, linear, mu, normal, n)
                    if active:
                        # Put the result exactly on the cone.
                        length = wp.float64(0.0)
                        for a in range(n):
                            length += after[a] * after[a] / (mu[a] * mu[a])
                        length = wp.sqrt(normal * normal / wp.max(smallest, length))
                        for a in range(n):
                            after[a] = after[a] * length
                change = wp.float64(0.0)
                for a in range(n):
                    change += (after[a] - before[a]) * residuals[a]
                    for b in range(n):
                        change += wp.float64(0.5) * (after[a] - before[a]) * block[a, b] * (after[b] - before[b])
                if change <= threshold:
                    for a in range(n):
                        ka = contact_row[contact, a + 1]
                        efc_force[world, ka] = wp.float32(after[a])
                        for i in range(nv):
                            work[world, running, i] += wp.float32(after[a] - before[a]) * work[world, ka, i]
                    improvement -= change

            if improvement * scale < wp.float64(tolerance):
                break

        # Constraint forces in joint space, the acceleration they give, and M qacc for the implicit integrator.
        for i in range(nv):
            value = float(0.0)
            for k in range(rows):
                value += efc_J[world, k, i] * efc_force[world, k]
            qfrc_constraint[world, i] = value
            work[world, running + 1, i] = value
        solve(factor, world, nv, work, running + 1)
        for i in range(nv):
            qacc[world, i] = qacc_smooth[world, i] + work[world, running + 1, i]
            efc_Ma[world, i] = qfrc_smooth[world, i] + qfrc_constraint[world, i]

    return factorize, prepare_rows, noslip


class Noslip:
    """Persistent device scratch and graph-capturable launches for the dense noslip pass."""

    def __init__(self, model, data):
        import warp as wp
        self.nv = int(model.nv)
        device = data.qacc.device
        self.factor = wp.zeros((data.nworld, self.nv, self.nv), dtype=float, device=device)
        self.work = wp.zeros((data.nworld, data.njmax + 2, self.nv), dtype=float, device=device)
        # Each selected contact owns at least two constraint rows, so njmax bounds this list.
        self.contacts = wp.empty((data.nworld, data.njmax), dtype=int, device=device)
        self.counts = wp.zeros(data.nworld, dtype=int, device=device)

    def apply(self, model, data, iterations, tolerance):
        import warp as wp
        m, d = model, data
        factorize, prepare_rows, sweep = _get_noslip_kernels()
        # Independent worlds must not share a warp's divergent sequential contact loop.
        wp.launch(factorize, dim=d.nworld, block_dim=1, device=d.qacc.device, inputs=[
            self.nv, m.M_mulm_rowadr, m.M_mulm_col, m.M_mulm_madr, d.M,
            d.nacon, d.contact.worldid, d.contact.dim, d.contact.efc_address],
            outputs=[self.factor, self.contacts, self.counts])
        wp.launch(prepare_rows, dim=(d.nworld, d.njmax + 1), device=d.qacc.device, inputs=[
            self.nv, d.nefc, d.efc.J, d.efc.force, d.qacc_smooth, self.factor], outputs=[self.work])
        wp.launch(sweep, dim=d.nworld, block_dim=1, device=d.qacc.device, inputs=[
            self.nv, iterations, tolerance, m.stat.meaninertia, d.qacc_smooth, d.qfrc_smooth,
            d.nefc, d.efc.type, d.efc.J, d.efc.aref, d.efc.D, d.efc.frictionloss,
            self.contacts, self.counts, d.contact.dim, d.contact.friction, d.contact.efc_address,
            self.factor, self.work], outputs=[d.efc.force, d.qfrc_constraint, d.qacc, d.efc.Ma])
