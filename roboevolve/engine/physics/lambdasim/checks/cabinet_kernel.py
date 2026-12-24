"""One thread per environment. Inputs are in the local physics frame."""

import ektro as ek


@ek.func
def _rotation(body: ek.array3d[ek.float32], row: int, link: int) -> ek.quat:
    x = body[row, link, 3]
    y = body[row, link, 4]
    z = body[row, link, 5]
    w = body[row, link, 6]
    inv = 1.0 / ek.math.sqrt(x * x + y * y + z * z + w * w)
    return ek.quat(x * inv, y * inv, z * inv, w * inv)


@ek.func
def _drawer_axis(
    floor_inv: ek.array3d[ek.float32],
    row: int,
    axis: int,
    drawer_rot: ek.quat,
) -> ek.vec3:
    f = ek.vec3(
        floor_inv[row, axis, 0],
        floor_inv[row, axis, 1],
        floor_inv[row, axis, 2],
    )
    return ek.math.quat_rotate(drawer_rot, f)


@ek.kernel
def cabinet_check(
    body: ek.array3d[ek.float32],
    qpos: ek.array2d[ek.float32],
    links: ek.array[ek.int32],
    joints: ek.array[ek.int32],
    points: ek.array3d[ek.float32],
    counts: ek.array2d[ek.int32],
    floor_inv: ek.array3d[ek.float32],
    limits: ek.array3d[ek.float32],
    bounds: ek.array2d[ek.float32],
    item1_offset: int,
    lower_joint: int,
    lower_tolerance: float,
    require_upper_closed: int,
    guard: float,
    result: ek.array2d[ek.int32],
):
    row = ek.tid()
    # Invalid native poses must reach RLinf's per-row fault isolation.
    for i in range(3):
        link = links[i]
        norm2 = ek.float32(0.0)
        for col in range(7):
            value = body[row, link, col]
            if not ek.math.isfinite(value):
                result[row, 0] = -1
                result[row, 1] = -1
                return
            if col >= 3:
                norm2 = norm2 + value * value
        if not ek.math.isfinite(norm2) or norm2 <= 1.0e-16:
            result[row, 0] = -1
            result[row, 1] = -1
            return

    drawer = links[0]
    rotation = _rotation(body, row, drawer)
    origin = ek.vec3(body[row, drawer, 0], body[row, drawer, 1], body[row, drawer, 2])
    n0 = _drawer_axis(floor_inv, row, 0, rotation)
    n1 = _drawer_axis(floor_inv, row, 1, rotation)
    n2 = _drawer_axis(floor_inv, row, 2, rotation)
    margin = ek.float32(1.0e10)
    closed = ek.int32(1)
    for item in range(2):
        link = links[1 + item]
        obj = _rotation(body, row, link)
        obj_inv = ek.quat(-obj[0], -obj[1], -obj[2], obj[3])
        delta = (
            ek.vec3(body[row, link, 0], body[row, link, 1], body[row, link, 2]) - origin
        )
        # Project each item's vertex set (collider vertices for rigid items,
        # eight bbox corners for the articulated stapler) into the drawer frame.
        a0 = ek.math.quat_rotate(obj_inv, n0)
        a1 = ek.math.quat_rotate(obj_inv, n1)
        a2 = ek.math.quat_rotate(obj_inv, n2)
        low_x = ek.float32(1.0e10)
        high_x = ek.float32(-1.0e10)
        low_y = ek.float32(1.0e10)
        high_y = ek.float32(-1.0e10)
        low_z = ek.float32(1.0e10)
        high_z = ek.float32(-1.0e10)
        start = item * item1_offset
        for v in range(counts[row, item]):
            j = start + v
            p = ek.vec3(points[row, j, 0], points[row, j, 1], points[row, j, 2])
            px = ek.math.dot(a0, p)
            py = ek.math.dot(a1, p)
            pz = ek.math.dot(a2, p)
            low_x = ek.math.min(low_x, px)
            high_x = ek.math.max(high_x, px)
            low_y = ek.math.min(low_y, py)
            high_y = ek.math.max(high_y, py)
            low_z = ek.math.min(low_z, pz)
            high_z = ek.math.max(high_z, pz)
        tx = ek.math.dot(n0, delta) + floor_inv[row, 0, 3]
        ty = ek.math.dot(n1, delta) + floor_inv[row, 1, 3]
        tz = ek.math.dot(n2, delta) + floor_inv[row, 2, 3]
        margin = ek.math.min(margin, (low_x + tx) - bounds[0, 0])
        margin = ek.math.min(margin, bounds[1, 0] - (high_x + tx))
        margin = ek.math.min(margin, (low_y + ty) - bounds[0, 1])
        margin = ek.math.min(margin, bounds[1, 1] - (high_y + ty))
        margin = ek.math.min(margin, 0.008 - ek.math.abs(low_z + tz))
        margin = ek.math.min(margin, bounds[1, 2] - (high_z + tz))

        # Mirror LambdaActor.get_qpos soft-stop clamping before comparing gaps.
        q = qpos[row, joints[item]]
        if not ek.math.isfinite(q):
            result[row, 0] = -1
            result[row, 1] = -1
            return
        lo = limits[row, item, 0]
        hi = limits[row, item, 1]
        if q < lo and lo - q <= 0.05:
            q = lo
        if q > hi and q - hi <= 0.05:
            q = hi
        tol = ek.float32(0.003)
        if item == lower_joint:
            tol = ek.float32(lower_tolerance)
        # Version 5 only requires the lower drawer to be closed.
        if (item == lower_joint or require_upper_closed != 0) and ek.math.abs(q - lo) > tol:
            closed = 0

    # 2 requests the publisher's original predicate; guard never relaxes a threshold.
    inside = ek.int32(margin >= 0.0)
    if ek.math.abs(margin) <= guard:
        inside = 2
    result[row, 0] = inside
    result[row, 1] = closed
