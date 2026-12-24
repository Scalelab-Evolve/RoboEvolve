"""Particle contacts and joint-planned cloth manipulation in env coordinates."""
import math

import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_euler_xyz

from roboevolve.utils.pose import Pose, quaternion_slerp
from plugin.skill.bimanual import merge_grippers
from plugin.skill.common import skill, register_tools, plan_targets


def cloth_contact_pose(particles, particle_ids, frame_pose, *, relative_orientation=(0., 0., 0.), mirror=False):
    """Resolve a live patch centroid with an explicit, stable cloth frame."""
    frame = Pose(frame_pose).to_transformation_matrix().clone()
    contact = frame[:, :3, (2, 0, 1)].clone()  # Normal, longitudinal tangent, transverse tangent.
    if mirror:
        contact[:, :, 1:] *= -1
    angles = particles.new_tensor(relative_orientation) * (math.pi / 180.)
    rotation = matrix_from_quat(quat_from_euler_xyz(*angles.unbind(-1)))
    frame[:, :3, :3] = (contact @ rotation) * particles.new_tensor((-1., 1., -1.))
    frame[:, :3, 3] = particles[:, particle_ids].mean(1)
    return Pose.from_matrix(frame)[:]


def fold_waypoints(source, target, *, waypoints, curve='parabola', epsilon=.05,
                   height_direction=(0., 0., 1.), clearance=0.):
    """Batched contact curves retaining the original fold profiles and endpoints."""
    if waypoints < 1 or epsilon <= 0:
        raise ValueError('waypoints and epsilon must be positive')
    height = source.new_tensor(height_direction)
    height = height / height.norm()
    progress = torch.linspace(1 / waypoints, 1., waypoints, device=source.device, dtype=source.dtype)[None]
    smooth = progress.square() * (3 - 2 * progress)
    delta = target - source
    dz = (delta * height).sum(-1, keepdim=True)
    travel = delta - dz * height
    distance = travel.norm(dim=-1, keepdim=True)
    forward, retained_height = {
        'linear': (progress, 1 - progress),
        'parabola': (smooth, 1 - smooth.square()),
        'reciprocal': (smooth, (1 - smooth) / (1 + smooth * distance / epsilon)),
    }[curve]
    return (source[:, None] + forward[..., None] * travel[:, None]
            + ((1 - retained_height) * dz + 4 * clearance * progress * (1 - progress))[..., None] * height)


@skill(signals=('frame_pose',), positional=('actor',), calculation=True)
def get_cloth_grasp_pose(ctx, actor, particle_ids, frame_pose, *, relative_orientation=(0., 0., 0.),
                         mirror=False, pre_dis=0., contact_frame='fingertip'):
    """Compute a calibrated TCP at a live cloth patch; does not plan or execute."""
    particles = ctx.read(f'actor/{actor}/particles/env')
    contact = cloth_contact_pose(particles, particle_ids, ctx.signal(frame_pose, (7,), name='frame_pose'),
                                 relative_orientation=relative_orientation, mirror=mirror)
    pose = Pose(contact)
    contact[:, :3] -= pre_dis * pose.R[:, :, 0]
    return ctx.compute('get_tcp_pose', reference_pose=contact, source_frame=contact_frame)


@skill(signals=('frame_pose',), positional=('actor',))
def grasp_cloth(ctx, actor, grasps, frame_pose, *, pre_grasp_dis=.08, grasp_dis=0., capture_radius=.02):
    """Approach and close one or more arms, then attach particles at their contacts."""
    for distance in (pre_grasp_dis, grasp_dis):
        targets = {arm: ctx.compute('get_cloth_grasp_pose', actor=actor, arm=arm, frame_pose=frame_pose,
                                   pre_dis=distance, **grasp) for arm, grasp in grasps.items()}
        yield from ctx.command(plan_targets(ctx, targets))
    yield from ctx.command(merge_grippers([ctx.compute('close_gripper', arm=arm) for arm in grasps]))
    from roboevolve.interface import AttachParticles
    robot = ctx.common['robot']
    for arm, grasp in grasps.items():
        calibration = ctx.description['arms'][arm]
        fingertip_to_ee = ctx.qpos.new_tensor(calibration['fingertip2ee'])
        center = torch.linalg.inv(fingertip_to_ee)[:3, 3].tolist()
        yield from ctx.command(AttachParticles(actor, name=f'{robot}/{arm}', parent=robot,
            parent_link=calibration['ee_link'], particle_ids=grasp['particle_ids'],
            center=center, radius=capture_radius, env_ids=ctx.envs))
    return True


@skill(signals=('targets.left', 'targets.right', 'orientations.left', 'orientations.right'), positional=('actor',))
def move_cloth(ctx, actor, contacts, targets, *, waypoints=3, curve='parabola', epsilon=.05,
               height_direction=(0., 0., 1.), clearance=0., orientations=None, continuous=False):
    """Move held patches along joint-planned curves, preserving measured grip offsets."""
    particles = ctx.read(f'actor/{actor}/particles/env')
    paths = {}
    for arm, particle_ids in contacts.items():
        tcp = Pose(ctx.compute('get_tcp_pose', arm=arm))
        source = particles[:, particle_ids].mean(1)
        target = ctx.signal(targets[arm], (3,), name=f'targets.{arm}')
        positions = fold_waypoints(source, target, waypoints=waypoints, curve=curve, epsilon=epsilon,
                                   height_direction=height_direction, clearance=clearance)
        end = tcp.q if orientations is None else ctx.signal(orientations[arm], (4,), name=f'orientations.{arm}')
        fraction = torch.linspace(1 / waypoints, 1., waypoints, device=particles.device, dtype=particles.dtype)
        quaternions = quaternion_slerp(tcp.q[:, None], end[:, None], fraction[None, :, None])
        offset = torch.einsum('nji,nj->ni', tcp.R, source - tcp.p)
        positions -= torch.einsum('nkij,nj->nki', matrix_from_quat(quaternions), offset)
        paths[arm] = torch.cat((positions, quaternions), dim=-1)
    if continuous:
        yield from ctx.command(plan_targets(ctx, {arm: path[:, -1] for arm, path in paths.items()},
            path={ctx.description['arms'][arm]['ee_link']: path for arm, path in paths.items()},
            max_skipped_waypoints=0))
    else:
        for index in range(waypoints):
            yield from ctx.command(plan_targets(ctx, {arm: path[:, index] for arm, path in paths.items()}))
    return True


@skill(positional=('actor',))
def release_cloth(ctx, actor, arms=('left', 'right')):
    """Release the selected particle attachments and open the corresponding grippers."""
    from roboevolve.interface import ReleaseParticles
    for arm in arms:
        yield from ctx.command(ReleaseParticles(actor, name=f"{ctx.common['robot']}/{arm}", env_ids=ctx.envs))
    yield from ctx.command(merge_grippers([ctx.compute('open_gripper', arm=arm) for arm in arms]))
    return True


def register(manager):
    register_tools(manager, (get_cloth_grasp_pose, grasp_cloth, move_cloth, release_cloth),
                   dependencies=('skill.motion', 'skill.gripper', 'skill.bimanual'))
