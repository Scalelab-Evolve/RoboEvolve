"""Container-relative pouring geometry; fluid stepping belongs to the engine."""
import math

import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_angle_axis

from roboevolve.utils.pose import Pose
from plugin.skill.common import skill, register_tools


def pour_vessel_pose(reference_pose, receiver_pose, source_geometry, receiver_geometry, *,
                     tilt_degrees, mouth_depth_fraction, rim_clearance):
    """Tilt the source from its reference pose with its mouth above the receiver."""
    source, receiver = Pose(reference_pose), Pose(receiver_pose)
    reference = source.to_transformation_matrix()
    normal = receiver.p.new_tensor(receiver_geometry['opening_normal_local'])
    up = receiver.R @ normal
    center = receiver.p + receiver.R @ receiver.p.new_tensor(receiver_geometry['center_local_m'])
    direction = center - source.p
    direction -= (direction * up).sum(-1, keepdim=True) * up
    direction /= direction.norm(dim=-1, keepdim=True)
    axis = torch.linalg.cross(source.R[:, :, 2], direction)
    axis /= axis.norm(dim=-1, keepdim=True)
    angle = source.p.new_full((len(source.p),), tilt_degrees * math.pi / 180.)
    turn = matrix_from_quat(quat_from_angle_axis(angle, axis))
    reference[:, :3, :3] = turn @ source.R
    mouth = receiver.p + receiver.R @ receiver.p.new_tensor(receiver_geometry['opening_center_local_m'])
    mouth += rim_clearance * up - mouth_depth_fraction * receiver_geometry['opening_radius_m'] * direction
    reference[:, :3, 3] = mouth - reference[:, :3, :3] @ source.p.new_tensor(source_geometry['opening_center_local_m'])
    return Pose.from_matrix(reference)[:]


@skill(signals=('reference_pose',), positional=('actor', 'receiver'), calculation=True)
def get_pour_pose(ctx, actor, receiver, source_geometry, receiver_geometry, reference_pose, *,
                  tilt_degrees, mouth_depth_fraction, rim_clearance, target_frame="tcp"):
    """Return the vessel goal or calibrated TCP for a pour stage using the live vessel-to-TCP transform."""
    target = pour_vessel_pose(ctx.signal(reference_pose, (7,), name='reference_pose'),
                             ctx.read(f'actor/{receiver}/pose'), source_geometry, receiver_geometry,
                             tilt_degrees=tilt_degrees, mouth_depth_fraction=mouth_depth_fraction,
                             rim_clearance=rim_clearance)
    if target_frame == 'actor':
        return target
    if target_frame != 'tcp':
        raise ValueError("target_frame must be actor or tcp")
    return ctx.compute('get_place_pose', actor=actor, target_pose=target,
                       functional_point_id=None, constrain='frame', pre_dis=0.)


def register(manager):
    register_tools(manager, (get_pour_pose,), dependencies=('skill.pick_place',))
