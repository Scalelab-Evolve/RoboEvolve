"""Device-side spherical pendulum dynamics for small constant-volume cavities.

The native mesh clipper supplies the inclination-dependent pendulum length at
setup and the exact volume-conserving cut at publication. No host read or
scalar tensor test is needed between the rigid solves of a control frame.
"""
import math

import numpy as np
import torch
import warp as wp

from roboevolve.engine.physics.backend import PhysicsStepError

D = wp.float64
_POLAR = 180
_AZIMUTH = 72


def _distance(plane, volume, guess):
    # The native early-out is coarse for a microlitre-scale cavity. Use its
    # analytic cut area to refine only steps that reduce the volume residual.
    distance = plane.solve_plane_distance(volume, guess)
    actual, area = plane.calculate_volume(distance)
    for _ in range(3):
        if area <= 0 or abs(actual-volume) <= volume*1.e-9:
            break
        proposal = distance + (volume-actual) / area
        value, slope = plane.calculate_volume(proposal)
        if abs(value-volume) >= abs(actual-volume):
            break
        distance, actual, area = proposal, value, slope
    return distance


def length_table(state, key):
    mesh, volume = state.geometry[key]
    plane = state.native.MeshPlane(mesh)
    lengths = np.empty((_POLAR + 1, _AZIMUTH), dtype=np.float64)
    angles = np.arange(_AZIMUTH) * (2 * math.pi / _AZIMUTH)
    directions = list(zip(np.cos(angles), np.sin(angles)))
    for i in range(_POLAR + 1):
        theta = i * (math.pi / _POLAR)
        r, z = math.sin(theta), -math.cos(theta)
        for j, (x, y) in enumerate(directions):
            plane.set_plane_normal(r*x, r*y, z)
            low, high, _ = plane.get_plane_distance_range()
            distance = _distance(plane, volume, (low + high) / 2)
            cut = plane.calculate_plane(distance)
            lengths[i, j] = 3 * math.sqrt(cut.half_width * cut.half_height)
    if not np.isfinite(lengths).all() or lengths.min() <= 0:
        raise ValueError("A liquid cavity has a degenerate cross section")
    return lengths


@wp.func
def _length(table: wp.array3d(dtype=D), k: int, phi: D, theta: D):
    pi = D(3.141592653589793)
    tau = D(2.0) * pi
    # Angles may cross either pole during sloshing.
    t = theta - tau * wp.floor(theta / tau)
    p = phi
    if t > pi:
        t = tau - t
        p = p + pi
    row = t * D(_POLAR) / pi
    col = (p / tau - wp.floor(p / tau)) * D(_AZIMUTH)
    i = wp.clamp(int(row), 0, wp.static(_POLAR - 1))
    j = int(col) % wp.static(_AZIMUTH)
    nxt = (j + 1) % wp.static(_AZIMUTH)
    a, b = row - D(i), col - wp.floor(col)
    lo = wp.lerp(table[k, i, j], table[k, i, nxt], b)
    hi = wp.lerp(table[k, i+1, j], table[k, i+1, nxt], b)
    return wp.lerp(lo, hi, a)


@wp.func
def _derivative(s: wp.vec4d, g: wp.vec3d, damping: D):
    # n = (sin(theta) cos(phi), sin(theta) sin(phi), -cos(theta)).
    # Preserve the native polar regularization and damping in both coordinates.
    x, y = wp.cos(s[0]), wp.sin(s[0])
    r, z = wp.sin(s[1]), wp.cos(s[1])
    u, v = s[2], s[3]
    du = (r * (x*g[1] - y*g[0] - D(2.0)*z*u*v) - damping*u) / wp.max(r*r, D(0.0001))
    dv = z*(x*g[0] + y*g[1] + r*u*u) + r*g[2] - damping*v
    return wp.vec4d(u, v, du, dv)


@wp.func
def _integrate(initial: wp.vec4d, g: wp.vec3d, damping: D, dt: D):
    # Explicit RK4. Near the poles the azimuth damping can be very stiff.
    s = initial
    remaining = dt
    count = int(0)
    while remaining > D(0.0) and count < 2048:
        r = wp.sin(s[1])
        rate = damping / wp.max(r*r, D(0.0001)) + wp.abs(s[2]) + D(100.0)*wp.abs(s[3])
        h = wp.min(remaining, D(0.5) / wp.max(rate, D(500.0)))
        half = h * D(0.5)
        a = _derivative(s, g, damping)
        b = _derivative(s + a*half, g, damping)
        c = _derivative(s + b*half, g, damping)
        d = _derivative(s + c*h, g, damping)
        s = s + (a + (b+c)*D(2.0) + d) * (h / D(6.0))
        remaining = remaining - h
        count += 1
    return s, remaining


@wp.kernel(enable_backward=False)
def _advance(motion: wp.array2d(dtype=wp.float32), offsets: wp.array(dtype=wp.vec3d),
             basis: wp.mat33d, lengths: wp.array3d(dtype=D), damping: wp.array(dtype=D),
             states: wp.array(dtype=wp.vec4d), previous: wp.array(dtype=wp.vec3d),
             status: wp.array(dtype=wp.int32), dt: D):
    k = wp.tid()
    if status[k] < 0:
        return
    raw = wp.quatd(D(motion[k, 0]), D(motion[k, 1]), D(motion[k, 2]), D(motion[k, 3]))
    q = wp.normalize(raw)
    v = wp.vec3d(D(motion[k, 4]), D(motion[k, 5]), D(motion[k, 6]))
    w = wp.vec3d(D(motion[k, 7]), D(motion[k, 8]), D(motion[k, 9]))
    velocity = v + wp.cross(w, wp.quat_rotate(q, offsets[k]))
    if not wp.isfinite(velocity) or not wp.isfinite(raw) or wp.length(raw) <= D(1.e-8):
        status[k] = -1
        return
    if status[k] > 0:
        s = states[k]
        length = _length(lengths, k, s[0], s[1])
        world = (velocity - previous[k]) / dt + wp.vec3d(D(0.0), D(0.0), D(9.81))
        g = wp.transpose(basis) * wp.quat_rotate_inv(q, world) / length
        drag = D(2.0) * damping[k] * wp.sqrt(wp.length(g))
        updated, left = _integrate(s, g, drag, dt)
        if not wp.isfinite(updated) or left > D(0.0):
            status[k] = -2
            return
        states[k] = updated
    previous[k] = velocity
    status[k] = status[k] + 1


class DeviceSurfaces:
    """One persistent row per (environment, vessel). The CPU copy is read-only between resets."""

    def __init__(self, rows, offsets, rotation, device):
        self.rows = rows
        self.count = len(rows[0].identities)
        n = self.count * len(rows)
        self.device = torch.device(device)
        self.motion = torch.empty((n, 10), dtype=torch.float32, device=device)
        self.state = torch.zeros((n, 4), dtype=torch.float64, device=device)
        self.status = torch.zeros(n, dtype=torch.int32, device=device)
        self.previous = torch.zeros((n, 3), dtype=torch.float64, device=device)
        self.basis = wp.mat33d(*np.asarray(rotation).ravel().tolist())
        offsets = np.broadcast_to(offsets, (len(rows), self.count, 3)).reshape(n, 3).copy()
        self.offsets = wp.from_torch(torch.as_tensor(offsets, device=device), dtype=wp.vec3d)
        cache = {}
        tables = []
        for row in rows:
            for key in row.identities:
                mesh, volume = row.geometry[key]
                tag = (id(mesh), volume)
                if tag not in cache:
                    cache[tag] = length_table(row, key)
                tables.append(cache[tag])
        self.lengths = wp.from_torch(torch.as_tensor(np.stack(tables), device=device))
        self.damping = wp.from_torch(torch.as_tensor(np.repeat([row.damping for row in rows], self.count),
                                                    device=device, dtype=torch.float64))
        self.args = [wp.from_torch(self.motion), self.offsets, self.basis, self.lengths, self.damping,
                     wp.from_torch(self.state, dtype=wp.vec4d), wp.from_torch(self.previous, dtype=wp.vec3d),
                     wp.from_torch(self.status)]
        self.dirty = False

    def reset(self, env_ids):
        for env in env_ids:
            sl = slice(env*self.count, (env+1)*self.count)
            initial = [d.state for _, d, _, _ in self.rows[env].surfaces.values()]
            self.state[sl].copy_(torch.from_numpy(np.stack(initial)))
            self.status[sl].zero_()
            self.previous[sl].zero_()

    def step(self, dt):
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if self.device.type == "cuda" else None
        wp.launch(_advance, dim=len(self.state), inputs=[*self.args, dt], device=str(self.device),
                  stream=stream, record_tape=False)
        self.dirty = True

    def publish(self):
        if not self.dirty:
            return
        snapshot = torch.cat((self.state, self.status[:, None]), dim=1).cpu().numpy()
        for env, row in enumerate(self.rows):
            for i, key in enumerate(row.identities):
                values = snapshot[env*self.count+i]
                if values[4] < 0:
                    reason = "invalid vessel motion" if values[4] == -1 else "surface integration failed"
                    row.failure = (key, reason)
                    raise PhysicsStepError(f"Liquid integration failed in env {env}, vessel {key}: {reason}")
                plane, dynamics, volume, distance = row.surfaces[key]
                dynamics.state = values[:4].copy()
                plane.set_plane_normal(*dynamics.normal)
                distance = _distance(plane, volume, distance)
                row.surfaces[key] = plane, dynamics, volume, distance
                row.physics_steps = int(values[4])
        self.dirty = False
