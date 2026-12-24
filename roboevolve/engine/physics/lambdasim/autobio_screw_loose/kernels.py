"""LambdaSim-only helical profiles. The round path matches mujoco_autobio."""
import ektro as ek
from mujoco_ektro._src.types import vec128
TWO_PI = 6.283185307179586

@ek.func
def thread(p: ek.vec3, pitch: float, radius: float, low: float, high: float, gauge: float) -> tuple[ek.float32,ek.vec3]:
    rise = pitch / TWO_PI
    rho = ek.math.max(ek.math.sqrt(p[0] * p[0] + p[1] * p[1]), 1.0e-9)
    theta = ek.math.atan2(p[1], p[0])
    turn = ek.math.round((p[2] / rise - theta) / TWO_PI)
    first = ek.math.ceil((TWO_PI * low - theta) / TWO_PI)
    last = ek.math.floor((TWO_PI * high - theta) / TWO_PI)
    end_angle = TWO_PI * low
    beyond = False
    if first > turn:
        turn = first
        beyond = True
    elif turn > last:
        turn = last
        end_angle = TWO_PI * high
        beyond = True
    radial = rho - radius
    axial = p[2] - (turn * TWO_PI + theta) * rise
    ridge = ek.math.max(ek.math.sqrt(radial * radial + axial * axial), 1.0e-9)
    # d(theta)/dp is (-y, x, 0) / rho^2; the ridge height at this azimuth rises with theta.
    slope = axial * rise / (rho * rho)
    normal = ek.vec3(radial * p[0] / rho + slope * p[1], radial * p[1] / rho - slope * p[0], axial) / ridge
    distance = ridge
    if beyond:
        to_end = p - ek.vec3(radius * ek.math.cos(end_angle), radius * ek.math.sin(end_angle), end_angle * rise)
        length = ek.math.max(ek.math.length(to_end), 1.0e-9)
        if length < ridge:
            distance = length
            normal = to_end / length
    return distance - gauge, normal


@ek.func
def flat_v_thread(p: ek.vec3, attr: vec128) -> tuple[ek.float32, ek.vec3]:
    """Finite 60-degree V with flat crests; no extra root web."""
    pitch, radius, low, high, gauge, side = attr[0], attr[1], attr[2], attr[3], attr[4], attr[5]
    rho = ek.math.max(1.0e-8, ek.math.sqrt(p[0] * p[0] + p[1] * p[1]))
    lead = pitch / TWO_PI
    phase = p[2] - lead * ek.math.atan2(p[1], p[0])
    axial = phase - pitch * ek.math.round(phase / pitch)
    sign = 1.0
    if axial < 0.0:
        sign = -1.0
    radial = side * (rho - radius)
    dr = ek.vec3(side * p[0] / rho, side * p[1] / rho, 0.0)
    du = ek.vec3(sign * lead * p[1] / (rho * rho), -sign * lead * p[0] / (rho * rho), sign)

    # Half-width at the pitch radius is 0.75 mm for the 3 mm AutoBio pitch.
    slope = 1.7320508075688772
    distance = (radial + slope * (ek.math.abs(axial) - 0.25 * pitch)) * 0.5
    normal = (dr + du * slope) * 0.5
    if radial - gauge > distance:
        distance = radial - gauge
        normal = dr
    if -radial - gauge > distance:
        distance = -radial - gauge
        normal = -dr
    if p[2] - high * pitch > distance:
        distance = p[2] - high * pitch
        normal = ek.vec3(0.0, 0.0, 1.0)
    if low * pitch - p[2] > distance:
        distance = low * pitch - p[2]
        normal = ek.vec3(0.0, 0.0, -1.0)
    return distance, normal


@ek.func
def thread_profile(p: ek.vec3, attr: vec128) -> tuple[ek.float32, ek.vec3]:
    # Slot 5 is private to this backend. Zero preserves the authored round profile.
    if attr[5] != 0.0:
        distance, normal = flat_v_thread(p, attr)
    else:
        distance, normal = thread(p, attr[0], attr[1], attr[2], attr[3], attr[4])
    return distance, normal


@ek.func
def user_sdf(p: ek.vec3, attr: vec128, sdf_type: int) -> ek.float32:
    distance, _ = thread_profile(p, attr)
    return distance


@ek.func
def user_sdf_grad(p: ek.vec3, attr: vec128, sdf_type: int) -> ek.vec3:
    _, normal = thread_profile(p, attr)
    return normal


@ek.kernel
def count_pairs(n: ek.array[ek.int32], worlds: ek.array[ek.int32], geoms: ek.array[ek.vec2i],
                columns: ek.array2d[ek.int32], out: ek.array2d[ek.int32]):
    i = ek.tid()
    if i >= n[0]:
        return
    pair = geoms[i]
    column = columns[pair[0], pair[1]]
    if column >= 0:
        ek.intrinsic.atomic_add(out, worlds[i], column, 1)


@ek.kernel
def collect_sdf_pairs(
    n: ek.array[ek.int32], geom_type: ek.array[ek.int32], sdf_type: int,
    pairs: ek.array[ek.vec2i], pair_ids: ek.array[ek.vec2i], worlds: ek.array[ek.int32],
    count: ek.array[ek.int32], out_pairs: ek.array[ek.vec2i],
    out_ids: ek.array[ek.vec2i], out_worlds: ek.array[ek.int32],
):
    i = ek.tid()
    if i >= n[0] or geom_type[pairs[i][1]] != sdf_type:
        return
    j = ek.intrinsic.atomic_add(count, 0, 1)
    if j < out_pairs.shape[0]:
        out_pairs[j] = pairs[i]
        out_ids[j] = pair_ids[i]
        out_worlds[j] = worlds[i]
