"""Prevent tooth skipping in a seated AutoBio screw after native contact resolution."""
import math

import warp as wp


@wp.func
def _xyz(a: wp.array2d[float], i: int, j: int):
    return wp.vec3(a[i, j], a[i, j + 1], a[i, j + 2])


@wp.func
def _quat(q: wp.array2d[float], i: int, j: int):
    return wp.quat(q[i, j + 4], q[i, j + 5], q[i, j + 6], q[i, j + 3])


@wp.kernel
def _project(t: int, c: int, tv: int, cv: int, pitch: float, release: float, seat: float, clearance: float,
             q: wp.array2d[float], v: wp.array2d[float], turns: wp.array[float],
             free: wp.array[int], revision: wp.array[int], seen: wp.array[int]):
    i = wp.tid()
    if revision[i] != seen[i]:
        seen[i] = revision[i]
        turns[i] = 0.0
        free[i] = 0
    previous = turns[i]
    if free[i] != 0:
        return

    # The tube already carries the reaction from the SDF and the rack.
    # Respect that solution and project only the cap onto its remaining DOF.
    rt = _quat(q, i, t)
    delta = wp.quat_inverse(rt) * _quat(q, i, c)
    phase = wp.atan2(delta[2], delta[3]) / wp.pi
    # Unwrap the relative twist against the last step, even if the quaternion changes sign.
    turn = wp.max(0.0, phase + wp.round(previous - phase))
    center = seat + pitch * turn
    z = wp.vec3(0.0, 0.0, 1.0)
    axis = wp.quat_rotate(rt, z)
    # Retain the native preload range so the SDF carries the axial load and friction.
    displacement = _xyz(q, i, c) - _xyz(q, i, t)
    height = wp.dot(displacement, axis)
    play = wp.abs(seat)
    lift = wp.clamp(height, center - play, center + play)
    # Once the last tooth passes, allow axial sliding. The sleeve still
    # surrounds the neck until its lower edge passes the lip.
    # At the entrance reverse twist re-engages the last tooth. Do not
    # snap an already raised cap back down when the wrist turns in air.
    entrance = seat + pitch * release
    sliding = previous >= release and (turn >= release or height > entrance + play)
    if sliding:
        lift = wp.max(height, entrance - play)
        if lift >= clearance:
            free[i] = 1
    else:
        turns[i] = turn
    twist = wp.quat_from_axis_angle(z, 2.0 * wp.pi * turn)
    rc = rt * twist

    # Free joint linear velocity is global, angular velocity is body-local.
    omega = _xyz(v, i, tv + 3)
    spin = v[i, cv + 5] - omega[2]
    if turn == 0.0:
        spin = wp.max(0.0, spin)
    angular = wp.quat_rotate_inv(twist, omega) + spin * z
    linear = _xyz(v, i, cv) - _xyz(v, i, tv)
    speed = wp.dot(linear, axis)
    if lift != height:
        speed = 0.0 if sliding else pitch * spin / (2.0 * wp.pi)
    velocity = wp.cross(wp.quat_rotate(rt, omega), lift * axis) + speed * axis
    q[i, c + 3] = rc[3]
    for k in range(3):
        q[i, c + k] = q[i, t + k] + lift * axis[k]
        q[i, c + 4 + k] = rc[k]
        v[i, cv + k] = v[i, tv + k] + velocity[k]
        v[i, cv + 3 + k] = angular[k]


def thread_state(extensions, owner, mask, *, device):
    guide = extensions.thread_guide
    current = wp.to_torch(guide.seen) == wp.to_torch(extensions.reset_revision)
    released = wp.to_torch(guide.turns) >= guide.release
    return {"thread_released": (current & released)[:, None]}


class ThreadGuide:
    def __init__(self, solver, tube, cap, bolt, nut, clearance):
        model, data = solver.mj_model, solver.mjw_data
        t, c = (model.body_jntadr[model.geom(name).bodyid.item()] for name in (tube, cap))
        pitch = bolt['pitch']
        seat = bolt['position'][2] + pitch / 2 - nut['position'][2]
        # The 50 ml cap thread is flipped about X. Its high endpoint faces
        # the bolt's high endpoint. Include the chord between rounded tips.
        tips = (bolt['gauge'] + nut['gauge']) / (2 * bolt['radius'])
        self.release = bolt['high'] + nut['high'] - 1 + math.asin(tips) / math.pi
        self.turns = wp.zeros(data.nworld, dtype=float, device=data.qpos.device)
        self.n, self.device = data.nworld, data.qpos.device
        self.args = [int(model.jnt_qposadr[t]), int(model.jnt_qposadr[c]),
                     int(model.jnt_dofadr[t]), int(model.jnt_dofadr[c]),
                     pitch, self.release, seat, clearance, data.qpos, data.qvel, self.turns,
                     wp.zeros(self.n, dtype=int, device=self.device)]
        self.seen = wp.full(self.n, -1, dtype=int, device=self.device)

    def project(self, revision):
        wp.launch(_project, dim=self.n, device=self.device, inputs=[*self.args, revision, self.seen])
