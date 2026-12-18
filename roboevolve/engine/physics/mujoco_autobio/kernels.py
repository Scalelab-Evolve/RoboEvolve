"""Lazy MuJoCo mechanism and thread-SDF kernels; no persistent model ownership."""
from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _get_thread_sdf():
    """Signed distance and gradient of a helical ridge, for MuJoCo-Warp's user SDF hook.

    AutoBio's ``mjlab.sdf.thread`` plugin: the ridge is a tube of radius ``gauge`` around a helix of
    radius ``radius`` and pitch ``pitch`` that runs from turn ``low`` to turn ``high``. At a point's
    own azimuth the nearest turn is taken in the axial half-plane; beyond the two ends the distance
    is to the end point. Plugin attributes: pitch, radius, low, high, gauge.
    """
    import warp as wp
    from mujoco_warp._src.types import vec_pluginattr

    TWO_PI = 6.283185307179586

    @wp.func
    def thread(p: wp.vec3, pitch: float, radius: float, low: float, high: float, gauge: float):
        rise = pitch / TWO_PI
        rho = wp.max(wp.sqrt(p[0] * p[0] + p[1] * p[1]), 1.0e-9)
        theta = wp.atan2(p[1], p[0])
        turn = wp.round((p[2] / rise - theta) / TWO_PI)
        first = wp.ceil((TWO_PI * low - theta) / TWO_PI)
        last = wp.floor((TWO_PI * high - theta) / TWO_PI)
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
        ridge = wp.max(wp.sqrt(radial * radial + axial * axial), 1.0e-9)
        # d(theta)/dp is (-y, x, 0) / rho^2; the ridge height at this azimuth rises with theta.
        slope = axial * rise / (rho * rho)
        normal = wp.vec3(radial * p[0] / rho + slope * p[1], radial * p[1] / rho - slope * p[0], axial) / ridge
        distance = ridge
        if beyond:
            to_end = p - wp.vec3(radius * wp.cos(end_angle), radius * wp.sin(end_angle), end_angle * rise)
            length = wp.max(wp.length(to_end), 1.0e-9)
            if length < ridge:
                distance = length
                normal = to_end / length
        return distance - gauge, normal

    def user_sdf(p, attr, sdf_type):
        distance, normal = thread(p, attr[0], attr[1], attr[2], attr[3], attr[4])
        return distance

    def user_sdf_grad(p, attr, sdf_type):
        distance, normal = thread(p, attr[0], attr[1], attr[2], attr[3], attr[4])
        return normal

    # The hook's argument type is MuJoCo-Warp's own vector class; name it without a string annotation.
    user_sdf.__annotations__ = {"p": wp.vec3, "attr": vec_pluginattr, "sdf_type": int, "return": float}
    user_sdf_grad.__annotations__ = {"p": wp.vec3, "attr": vec_pluginattr, "sdf_type": int, "return": wp.vec3}
    return wp.func(user_sdf), wp.func(user_sdf_grad)


@lru_cache(maxsize=1)
def _get_mechanism_kernels():
    """One world per row; joint inputs use Newton's native coordinate maps."""
    import warp as wp

    @wp.kernel
    def detent_forces(
        q_index: wp.array2d[int], dof_index: wp.array2d[int], lower: wp.array[float],
        step: wp.array[float], last: wp.array[float], stiffness: wp.array[float],
        spring_reference: wp.array[float], joint_q: wp.array[float], joint_f: wp.array[float],
        position: wp.array2d[int],
    ):
        world, i = wp.tid()
        notch = wp.clamp(wp.round((joint_q[q_index[world, i]] - lower[i]) / step[i]), 0.0, last[i])
        joint_f[dof_index[world, i]] = stiffness[i] * (lower[i] + step[i] * notch - spring_reference[i])
        position[world, i] = int(notch)

    @wp.kernel
    def lid_locks(
        lid_q: wp.array2d[int], closed: wp.array[float], direction: wp.array[float], tolerance: wp.array[float],
        release_q: wp.array2d[int], release_lower: wp.array[float], release_step: wp.array[float],
        release_last: wp.array[float], release_position: wp.array[float], equality: wp.array[int],
        joint_q: wp.array[float], blocked: wp.array2d[int], engaged: wp.array2d[int], active: wp.array2d[wp.bool],
    ):
        world, i = wp.tid()
        released = False
        if release_q[world, i] >= 0:
            notch = wp.clamp(wp.round((joint_q[release_q[world, i]] - release_lower[i]) / release_step[i]),
                             0.0, release_last[i])
            released = notch == release_position[i]
        if released:
            blocked[world, i] = 0
            engaged[world, i] = 0
        else:
            opening = (joint_q[lid_q[world, i]] - closed[i]) * direction[i]
            if opening > tolerance[i]:
                blocked[world, i] = 1
            else:
                if release_q[world, i] < 0:
                    blocked[world, i] = 0
                if blocked[world, i] == 0:
                    engaged[world, i] = 1
        active[world, equality[i]] = engaged[world, i] != 0

    @wp.kernel
    def button_presses(
        address: wp.array[int], threshold: wp.array[float], repeat: wp.array[int],
        site: wp.array[int], body: wp.array[int], radius: wp.array[float],
        sensor_data: wp.array2d[float], site_pos: wp.array2d[wp.vec3],
        ncontact: wp.array[int], contact_world: wp.array[int], contact_geom: wp.array[wp.vec2i],
        contact_pos: wp.array[wp.vec3], contact_address: wp.array2d[int], contact_dim: wp.array[int],
        geom_body: wp.array[int], constraint_force: wp.array2d[float], pyramidal: bool,
        held: wp.array2d[int], force: wp.array2d[float],
        events: wp.array2d[int], count: wp.array[int], totals: wp.array2d[int],
    ):
        world = wp.tid()
        # Keep simultaneous button firings ordered within each independent world.
        for i in range(address.shape[0]):
            value = sensor_data[world, address[i]]
            if site[i] >= 0:
                # A housing can have contacts far from its control panel.
                # Native touch projects their force rays into the site. A link
                # button only counts contact forces applied at the key itself.
                value = float(0.0)
                center = site_pos[world, site[i]]
                for k in range(ncontact[0]):
                    if contact_world[k] != world or contact_address[k, 0] < 0:
                        continue
                    offset = contact_pos[k] - center
                    if wp.dot(offset, offset) > radius[i] * radius[i]:
                        continue
                    pair = contact_geom[k]
                    if pair[0] < 0 or pair[1] < 0:
                        continue
                    if geom_body[pair[0]] != body[i] and geom_body[pair[1]] != body[i]:
                        continue
                    normal_force = constraint_force[world, contact_address[k, 0]]
                    if pyramidal:
                        for axis in range(1, 2 * (contact_dim[k] - 1)):
                            normal_force += constraint_force[world, contact_address[k, axis]]
                    value += wp.max(0.0, normal_force)
            force[world, i] = value
            if value > threshold[i]:
                held[world, i] += 1
                if held[world, i] >= repeat[i]:
                    held[world, i] = 0
                    slot = count[world]
                    count[world] += 1
                    totals[world, i] += 1
                    if slot < events.shape[1]:
                        events[world, slot] = i
            else:
                held[world, i] = 0

    return detent_forces, lid_locks, button_presses


@lru_cache(maxsize=1)
def _get_reset_kernel():
    import warp as wp

    @wp.kernel
    def reset(
        world_mask: wp.array[wp.bool], equalities: wp.array[int],
        detents: wp.array2d[int], blocked: wp.array2d[int], engaged: wp.array2d[int], active: wp.array2d[wp.bool],
        held: wp.array2d[int], force: wp.array2d[float], events: wp.array2d[int], count: wp.array[int],
        totals: wp.array2d[int], revision: wp.array[int], contact_valid: wp.array[wp.bool],
    ):
        world = wp.tid()
        if world_mask and not world_mask[world]:
            return
        for i in range(detents.shape[1]):
            detents[world, i] = 0
        for i in range(blocked.shape[1]):
            blocked[world, i] = 0
            engaged[world, i] = 0
            active[world, equalities[i]] = False
        for i in range(held.shape[1]):
            held[world, i] = 0
            force[world, i] = 0.0
            totals[world, i] = 0
        for i in range(events.shape[1]):
            events[world, i] = 0
        count[world] = 0
        revision[world] += 1
        contact_valid[world] = False

    return reset


@lru_cache(maxsize=1)
def _get_contact_count_kernel():
    import warp as wp

    @wp.kernel
    def count_contacts(
        count: wp.array[int], worlds: wp.array[int], geoms: wp.array[wp.vec2i],
        pairs: wp.array[wp.vec2i], valid: wp.array[wp.bool], output: wp.array2d[int],
    ):
        index = wp.tid()
        if index >= count[0]:
            return
        world = worlds[index]
        if world < 0 or world >= output.shape[0]:
            return
        if not valid[world]:
            return
        a, b = geoms[index][0], geoms[index][1]
        for pair in range(pairs.shape[0]):
            x, y = pairs[pair][0], pairs[pair][1]
            if (a == x and b == y) or (a == y and b == x):
                wp.atomic_add(output, world, pair, 1)

    return count_contacts
