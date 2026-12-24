"""Recover a real thread intersection missed by the generic volume search.

Only examine an active broadphase pair if no nut/bolt contact was emitted.
Sample the finite nut centerline, project toward the bolt and require the
same witness to be strictly inside both analytical SDFs. At most one extra
contact per world, with the original pair parameters and solver conventions.
"""
import ektro as ek
from mujoco_ektro._src.types import vec128, vec5
from mujoco_ektro._src.collision_core import write_contact
from mujoco_ektro._src.math import make_frame
from .kernels import thread, TWO_PI


@ek.kernel
def present(
    n: ek.array[ek.int32],
    pairs: ek.array[ek.vec2i],
    worlds: ek.array[ek.int32],
    first: int,
    second: int,
    marks: ek.array[ek.int32],
):
    j = ek.tid()
    if j >= n[0]:
        return
    p = pairs[j]
    if (p[0] == first and p[1] == second) or (p[1] == first and p[0] == second):
        ek.intrinsic.atomic_add(marks, worlds[j], 1)


@ek.kernel
def sweep(
    marks: ek.array[ek.int32],
    candidate: ek.array[ek.vec2i],
    worlds: ek.array[ek.int32],
    count: ek.array[ek.int32],
    nut: int,
    bolt: int,
    attrs: ek.array[vec128],
    slots: ek.array[ek.int32],
    pos: ek.array2d[ek.vec3],
    rot: ek.array2d[ek.mat33],
    depth: ek.array2d[ek.float32],
    sites: ek.array2d[ek.vec3],
    normals: ek.array2d[ek.vec3],
):
    j, i = ek.tid()
    if j >= count[0]:
        return
    g = candidate[j]
    if not ((g[0] == nut and g[1] == bolt) or (g[0] == bolt and g[1] == nut)):
        return
    w = worlds[j]
    if marks[w] > 0:
        return
    a = attrs[slots[nut]]
    b = attrs[slots[bolt]]
    t = a[2] + (a[3] - a[2]) * float(i) / float(depth.shape[1] - 1)
    x = ek.vec3(a[1] * ek.math.cos(t * TWO_PI), a[1] * ek.math.sin(t * TWO_PI), a[0] * t)
    mat = ek.math.transpose(rot[w, bolt]) @ rot[w, nut]
    off = ek.math.transpose(rot[w, bolt]) @ (pos[w, nut] - pos[w, bolt])
    y = mat @ x + off
    dist, grad = thread(y, b[0], b[1], b[2], b[3], b[4])
    depth[w, i] = 0.0
    if dist >= a[4] or dist <= -b[4] + 1.0e-8:
        return
    # Walk from the nut ridge toward the bolt to the equal-depth surface.
    y = y - grad * (0.5 * (a[4] + dist))
    u = ek.math.transpose(mat) @ (y - off)
    d1, g1 = thread(u, a[0], a[1], a[2], a[3], a[4])
    d2, g2 = thread(y, b[0], b[1], b[2], b[3], b[4])
    d = ek.math.max(d1, d2)
    axis = mat @ g1 - g2
    if d < 0.0 and ek.math.dot(axis, axis) > 1.0e-10:
        normal = rot[w, bolt] @ ek.math.normalize(axis)
        depth[w, i] = d
        sites[w, i] = rot[w, bolt] @ y + pos[w, bolt] - normal * (0.5 * d)
        normals[w, i] = normal


@ek.kernel
def append_missing(
    marks: ek.array[ek.int32],
    candidate: ek.array[ek.vec2i],
    worlds: ek.array[ek.int32],
    count: ek.array[ek.int32],
    nut: int,
    bolt: int,
    depth: ek.array2d[ek.float32],
    sites: ek.array2d[ek.vec3],
    normals: ek.array2d[ek.vec3],
    ids: ek.array[ek.vec2i],
    dims: ek.array[ek.int32],
    fr: ek.array2d[vec5],
    ref: ek.array2d[ek.vec2],
    fre: ek.array2d[ek.vec2],
    imp: ek.array2d[vec5],
    margin: ek.array2d[ek.float32],
    gap: ek.array2d[ek.float32],
    cd: ek.array[ek.float32],
    cp: ek.array[ek.vec3],
    cf: ek.array[ek.mat33],
    cm: ek.array[ek.float32],
    cfr: ek.array[vec5],
    cr: ek.array[ek.vec2],
    cfre: ek.array[ek.vec2],
    ci: ek.array[vec5],
    cdi: ek.array[ek.int32],
    cg: ek.array[ek.vec2i],
    ce: ek.array2d[ek.int32],
    cw: ek.array[ek.int32],
    ct: ek.array[ek.int32],
    cgc: ek.array[ek.int32],
    n: ek.array[ek.int32],
):
    j = ek.tid()
    if j >= count[0]:
        return
    g = candidate[j]
    if not ((g[0] == nut and g[1] == bolt) or (g[0] == bolt and g[1] == nut)):
        return
    w = worlds[j]
    if marks[w] > 0:
        return
    best = ek.float32(0.0)
    k = ek.int32(0)
    for i in range(depth.shape[1]):
        if depth[w, i] < best:
            k = i
            best = depth[w, i]
    if best >= 0.0:
        return
    pair = ids[j][0]
    if pair < 0:
        return
    direction = normals[w, k]
    if g[0] != nut:
        direction = -direction
    # This mechanism requires an explicit authored pair; its ID was checked at bind time.
    write_contact(
        cd.shape[0],
        0,
        best,
        sites[w, k],
        make_frame(direction),
        margin[w % margin.shape[0], pair],
        gap[w % gap.shape[0], pair],
        dims[pair],
        fr[w % fr.shape[0], pair],
        ref[w % ref.shape[0], pair],
        fre[w % fre.shape[0], pair],
        imp[w % imp.shape[0], pair],
        g,
        ids[j],
        w,
        cd,
        cp,
        cf,
        cm,
        cfr,
        cr,
        cfre,
        ci,
        cdi,
        cg,
        ce,
        cw,
        ct,
        cgc,
        n,
    )


def ensure_contact(m, d, ctx, count, nut, bolt, buf):
    """Buffers are owned by this solver and allocated before graph capture."""
    dev = d.qpos.device
    if not buf:
        # 144 intervals cover the 2.2-turn nut with at most 5.5 degrees between samples.
        buf.extend(
            [ek.zeros(d.nworld, dtype=ek.int32, device=dev)]
            + [ek.zeros((d.nworld, 145), dtype=tp, device=dev) for tp in (ek.float32, ek.vec3, ek.vec3)]
        )
    mark, depth, site, normal = buf
    ek.fill(mark, 0)
    c = d.contact
    ek.launch(present, dim=d.naconmax, device=dev, args=[d.nacon, c.geom, c.worldid, nut, bolt, mark])
    a = [mark, ctx.collision_pair, ctx.collision_worldid, count, nut, bolt]
    ek.launch(
        sweep,
        dim=(ctx.collision_pair.shape[0], depth.shape[1]),
        device=dev,
        args=a + [m.plugin_attr, m.geom_plugin_index, d.geom_xpos, d.geom_xmat, depth, site, normal],
    )
    ek.launch(
        append_missing,
        dim=ctx.collision_pair.shape[0],
        device=dev,
        args=a
        + [
            depth,
            site,
            normal,
            ctx.collision_pairid,
            m.pair_dim,
            m.pair_friction,
            m.pair_solref,
            m.pair_solreffriction,
            m.pair_solimp,
            m.pair_margin,
            m.pair_gap,
            c.dist,
            c.pos,
            c.frame,
            c.includemargin,
            c.friction,
            c.solref,
            c.solreffriction,
            c.solimp,
            c.dim,
            c.geom,
            c.efc_address,
            c.worldid,
            c.type,
            c.geomcollisionid,
            d.nacon,
        ],
    )
