"""Keep a terminal thread assembly out of subsequent batched physics solves."""
import warp as wp


@wp.kernel
def _terminal_rows(
    prepare: bool, first: int, second: int, limit_sq: float,
    q0: wp.array2d[float], q: wp.array2d[float], v: wp.array2d[float],
    a: wp.array2d[float], warm: wp.array2d[float],
    saved: wp.array2d[float], terminal: wp.array[int],
):
    row = wp.tid()
    if prepare:
        delta = wp.vec3(q[row, first] - q[row, second], q[row, first+1] - q[row, second+1],
                        q[row, first+2] - q[row, second+2])
        terminal[row] = int(wp.dot(delta, delta) > limit_sq)
    if terminal[row] == 0:
        return
    # All worlds share a solve. Give the lost row a finite scratch pose for it,
    # then publish its original terminal pose with zero motion. Reset supplies a
    # fresh pose; the next prepare recomputes the row mask from that pose.
    for j in range(q.shape[1]):
        if prepare:
            saved[row, j] = q[row, j]
            q[row, j] = q0[row % q0.shape[0], j]
        else:
            q[row, j] = saved[row, j]
    for j in range(v.shape[1]):
        v[row, j] = 0.0
        a[row, j] = 0.0
        warm[row, j] = 0.0


class ThreadSeparationGuard:
    def __init__(self, solver, first_geom, second_geom, distance):
        import mujoco
        model, data = solver.mj_model, solver.mjw_data

        def position_address(geom):
            body = model.geom(geom).bodyid.item()
            joint = model.body_jntadr[body]
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Thread separation guard requires a free body for {geom}")
            return int(model.jnt_qposadr[joint])

        self.args = [position_address(first_geom), position_address(second_geom), distance ** 2,
                     solver.mjw_model.qpos0, data.qpos, data.qvel, data.qacc, data.qacc_warmstart,
                     wp.empty_like(data.qpos), wp.empty(data.nworld, dtype=int, device=data.qpos.device)]
        self.nworld, self.device = data.nworld, data.qpos.device

    def apply(self, prepare):
        wp.launch(_terminal_rows, dim=self.nworld, inputs=[prepare, *self.args], device=self.device)
