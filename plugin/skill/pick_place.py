"""Single-arm grasp/place skills, object geometry and container entry selection."""
from dataclasses import dataclass, replace
import math
import torch
from isaaclab.utils.math import pose_inv
from roboevolve.interface import ActionCommand
from plugin.tool.planner.common.results import PlanningFailure
from roboevolve.utils.pose import Pose
from roboevolve.observation.utils.values import point_rows, index_points
from .common import Context, skill, register_tools, value, displacement, plan_candidates
from .transforms import _align_vectors, pose_candidate_costs
from .motion import local_mode

@dataclass(frozen=True)
class GraspSelection:
    contact_id: int
    angle: float
    candidates: int
    valid_grasps: int


@dataclass(frozen=True)
class PlaceGeometry:
    aligned_start: Pose
    target_actor: Pose
    target_tcp: Pose
    approach_direction: torch.Tensor
    alignment_branch: str

    def __getitem__(self, index):
        index = (index if isinstance(index, tuple) else (index,)) + (slice(None),)
        direction = self.approach_direction.expand_as(self.target_tcp.p)[index]
        if direction.shape == (1, 3):
            direction = direction[0]
        return PlaceGeometry(Pose(self.aligned_start[index]), Pose(self.target_actor[index]),
                             Pose(self.target_tcp[index]), direction, self.alignment_branch)

    def at_distance(self, distance: float) -> Pose:
        return self.target_tcp.add_bias(-float(distance) * self.approach_direction, coord="world")


_DEFAULT_LIFT = object()
_CONCURRENT_SIGNALS = tuple('concurrent.args.' + key for key in
    ('target_pose', 'x', 'y', 'z', 'quat', 'pos', 'command', 'degrees', 'gripper_pos', 'lift', 'retreat'))
_CONTINUATION_SIGNALS = ('continuation.lift', 'continuation.place.target_pose')


def _contact_to_grasp_pose(contact: Pose, *, pre_dis: float = 0.0) -> Pose:
    """Map contact axes to the grasp TCP: X=-contact.Y, Y=-contact.Z, Z=contact.X.

    TCP +X approaches the object; +Y is the fingers' opening/closing axis.
    This matches the source task calibration and the ALOHA URDF joint axes.
    """
    calibration = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=contact.p.dtype,
        device=contact.p.device,
    )
    grasp_matrix = contact.to_transformation_matrix() @ calibration
    grasp_matrix[..., :3, 3] += grasp_matrix[..., :3, :3] @ torch.tensor(
        [-float(pre_dis), 0.0, 0.0],
        dtype=contact.p.dtype,
        device=contact.p.device,
    )
    return Pose.from_matrix(grasp_matrix)


def _rotate_about_target_y(pose: Pose, center: Pose, angle: float) -> Pose:
    """Rotate broadcast batches around each tool's +Y axis through its contact."""
    angle = torch.as_tensor(angle, dtype=pose.p.dtype, device=pose.p.device)
    shape = torch.broadcast_shapes(pose.p.shape[:-1], center.p.shape[:-1], angle.shape)
    matrix = pose.to_transformation_matrix().expand(*shape, 4, 4).clone()
    original = matrix[..., :3, :3].clone()
    axis = torch.nn.functional.normalize(original[..., :, 1], dim=-1, eps=1e-8)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*shape, 3, 3)
    c, s = angle.cos()[..., None, None], angle.sin()[..., None, None]
    rotation = c * torch.eye(3, device=matrix.device, dtype=matrix.dtype) + s * skew + (1 - c) * axis[..., :, None] * axis[..., None, :]
    matrix[..., :3, 3] = (rotation @ (pose.p - center.p)[..., None]).squeeze(-1) + center.p
    matrix[..., :3, :3] = rotation @ original
    return Pose.from_matrix(matrix)


@skill(signals=_CONTINUATION_SIGNALS, positional=('actor',), calculation=True)
def select_grasp(ctx, actor, contact_point_id=None, pre_grasp_dis=.1, grasp_dis=0.,
                 grasp_mode='auto', rotate_num=10, verify_approach=False, continuation=None, annotation=None):
    """Rank feasible grasps by projection/orientation, then preflight lift/place.

    continuation uses pick's lift and place's geometry arguments. The object
    is assumed rigidly held for this prediction; execution remeasures it.
    """
    if grasp_mode not in ('auto', 'top_down', 'side'):
        raise ValueError('grasp_mode must be auto, top_down or side')
    if type(rotate_num) is not int or rotate_num < 1:
        raise ValueError('rotate_num must be a positive integer')
    continuation = dict(continuation or {})
    if set(continuation) - {'lift', 'place'}:
        raise ValueError('continuation supports lift and place')
    arm = ctx.arm  # Validate the named arm before reading actor geometry.
    packed_contacts = grasp_contacts(ctx, actor, annotation)
    rows = point_rows(packed_contacts)
    if len({len(row) for row in rows}) > 1:
        selections = []
        def select_signal(value, row):
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == len(ctx.envs):
                return value[row:row+1]
            if isinstance(value, dict):
                return {key: select_signal(item, row) for key, item in value.items()}
            return value
        for row, env in enumerate(ctx.envs):
            child = Context(ctx.manager, ctx.observation, (env,), ctx.common)
            result = select_grasp.function(child, actor, contact_point_id=contact_point_id,
                pre_grasp_dis=pre_grasp_dis, grasp_dis=grasp_dis, grasp_mode=grasp_mode,
                rotate_num=rotate_num, verify_approach=verify_approach,
                continuation=select_signal(continuation, row), annotation=annotation)
            if isinstance(result, PlanningFailure):
                return result
            selections.extend(result)
        return tuple(selections)
    contact_rows = torch.stack(rows)
    ids = tuple(range(contact_rows.shape[1])) if contact_point_id is None else (
        (contact_point_id,) if type(contact_point_id) is int else tuple(contact_point_id))
    if not ids or any(type(i) is not int or not 0 <= i < contact_rows.shape[1] for i in ids):
        raise ValueError('contact_point_id must select existing contact points')
    # [env, contact, inclination] stays on the device throughout geometry generation.
    contacts = Pose(contact_rows[:, ids, None, :])
    # Bound the sampled range before planning, without duplicating clipped candidates.
    low, high = (max(-math.pi/4, min(math.pi/4, bound))
                 for bound in arm.get('rotate_lim', (0., 1.)))
    angles = low + (high - low) * torch.arange(rotate_num, device=contact_rows.device, dtype=torch.float64) / rotate_num
    original = _contact_to_grasp_pose(contacts, pre_dis=pre_grasp_dis)
    pre = _rotate_about_target_y(original, contacts, angles)
    angles = torch.where(pre.R[..., 1, 0] < 0, -angles, angles)
    pre = _rotate_about_target_y(original, contacts, angles)[:].flatten(1, 2)
    env_count, candidate_count = pre.shape[:2]
    candidate_envs = tuple(env for env in ctx.envs for _ in range(candidate_count))
    plans = plan_candidates(ctx, ctx.common['arm'], candidate_envs, pre.flatten(0, 1))
    valid = torch.tensor([isinstance(result, ActionCommand) for result in plans], device=pre.device).reshape(env_count, candidate_count)
    if not valid.any(-1).all():
        row = int((~valid.any(-1)).nonzero()[0, 0])
        failed = plans[row * candidate_count:(row + 1) * candidate_count]
        return PlanningFailure(tuple(f for result in failed for f in result.failures),
                               frames=tuple(f for result in failed for f in result.frames))
    verify = continuation or (verify_approach and abs(pre_grasp_dis - grasp_dis) > 1e-8)
    if not verify:
        durations = pre.new_tensor([result.duration if isinstance(result, ActionCommand) else 0. for result in plans]).reshape_as(valid)
        costs = pose_candidate_costs(pre, durations, arm=ctx.common['arm'], grasp_mode=grasp_mode,
            directions=arm.get('grasp_mode_directions'), valid=valid)
        choice = costs.argmin(-1)
    else:
        final = _rotate_about_target_y(_contact_to_grasp_pose(contacts, pre_dis=grasp_dis), contacts, angles)
        final = Pose(final[:].flatten(1, 2))
        stages = [pre, final[:]]
        held_tcp = final
        actor_pose = functional = None
        if continuation.get('place') is not None:
            actor_pose = Pose(ctx.read(f'actor/{actor}/pose')[:, None, :])
            placement = dict(continuation['place'])
            goal = Pose(ctx.signal(placement.pop('target_pose'), (7,), name='continuation.place.target_pose')[:, None, :])
            fp = placement.pop('functional_point_id', None)
            if fp is not None:
                points = ctx.read(f'actor/{actor}/point/functional/env')
                if type(fp) is not int or any(not 0 <= fp < len(row) for row in point_rows(points)):
                    raise ValueError('functional_point_id outside semantic points')
                functional = Pose(index_points(points, (slice(None), fp))[:, None])
            pre_distance, distance = placement.pop('pre_dis', .1), placement.pop('dis', .02)
            for key in ('is_open', 'retreat', 'concurrent', 'grasp_mode'):
                placement.pop(key, None)
            local_mode(placement.pop('mode', 'local'))
        if continuation.get('lift') is not None:
            lift = displacement(continuation['lift'])
            if set(lift) - {'x', 'y', 'z', 'move_axis'}:
                raise ValueError('Grasp continuation lift supports translation only')
            delta = torch.stack((ctx.signal(lift.get('x'), name='continuation.lift.x', default=0.),
                               ctx.signal(lift.get('y'), name='continuation.lift.y', default=0.),
                               ctx.signal(lift.get('z'), name='continuation.lift.z', default=0.)), -1)[:, None]
            if lift.get('move_axis', 'world') == 'arm':
                delta = torch.cat((delta[..., :2], torch.zeros_like(delta[..., 2:])), dim=-1) - delta[..., 2:] * final.R[..., :, 0]
            elif lift.get('move_axis', 'world') != 'world':
                raise ValueError('move_axis must be world or arm')
            held_tcp = final.add_bias(delta, coord='world')
            stages.append(held_tcp[:])
            if actor_pose is not None:
                actor_pose = actor_pose.add_bias(delta, coord='world')
                functional = None if functional is None else functional.add_bias(delta, coord='world')
        paths = torch.stack(stages, dim=2)
        alternatives = 1
        if actor_pose is not None:
            geometry = place_geometry_candidates(actor_pose, held_tcp, goal, functional_pose=functional,
                arm_tag=ctx.common['arm'], **placement)
            delivery = geometry.at_distance(pre_distance)[:].unsqueeze(-2)
            if abs(pre_distance - distance) > 1e-8:
                delivery = torch.cat((delivery, geometry.at_distance(distance)[:].unsqueeze(-2)), dim=-2)
            alternatives = delivery.shape[2]
            paths = torch.cat((paths[:, :, None].expand(-1, -1, alternatives, -1, -1), delivery), dim=-2).flatten(1, 2)
        path_mask = valid[:, :, None].expand(-1, -1, alternatives).flatten(1, 2)
        chosen = ctx.compute('select_path', candidates=paths, candidate_mask=path_mask, grasp_mode=grasp_mode, return_indices=True)
        if isinstance(chosen, PlanningFailure):
            return chosen
        choice = chosen[1] // alternatives
    contact_ids = torch.tensor(ids, device=pre.device)[choice // rotate_num].tolist()
    selected_angles = angles.flatten(1, 2).gather(1, choice[:, None]).squeeze(1).tolist()
    counts = valid.sum(-1).tolist()
    # Public selections are Python records; all candidate math/scoring above is batched.
    return tuple(GraspSelection(contact, angle, candidate_count, count)
                 for contact, angle, count in zip(contact_ids, selected_angles, counts))


@skill(signals=('quat',), positional=('actor',), calculation=True)
def get_grasp_pose(ctx, actor, contact_point_id=0, pre_dis=0., rotate_num=10, plan=True, grasp_mode='auto',
                   *, point_type='contact', quat=None, contact_frame='tcp', target_frame='tcp'):
    """Select a reachable grasp, or with plan=False calculate a TCP at a live point.

    Direct contact mode applies the shared contact-to-TCP calibration. An
    explicit quat sets the contact_frame orientation, including at functional
    points; pre_dis offsets along that frame's -X. The calibrated target_frame
    pose is returned. Neither direct mode checks reachability.
    """
    arm = ctx.arm  # Validate the named arm before reading actor geometry.
    if point_type not in ('contact', 'functional'):
        raise ValueError('point_type must be contact or functional')
    if (point_type != 'contact' or quat is not None or contact_frame != 'tcp' or target_frame != 'tcp') and plan:
        raise ValueError('Explicit point type, orientation or frame conversion requires plan=False')
    if point_type == 'functional' and quat is None:
        raise ValueError('Functional points require an explicit TCP orientation')
    contact_rows = ctx.read(f'actor/{actor}/point/{point_type}/env')
    if type(contact_point_id) is not int or any(not 0 <= contact_point_id < len(row) for row in point_rows(contact_rows)):
        raise ValueError(f'contact_point_id outside semantic {point_type} points')
    if type(plan) is not bool:
        raise TypeError('plan must be bool')
    if not plan:
        if quat is not None:
            target = index_points(contact_rows, (slice(None), contact_point_id)).clone()
            target[:, 3:] = ctx.signal(quat, (4,), name='quat')
            target = Pose(target).add_bias([-float(pre_dis), 0., 0.], coord='local')[:]
        else:
            target = _contact_to_grasp_pose(Pose(index_points(contact_rows, (slice(None), contact_point_id))), pre_dis=pre_dis)[:]
        return ctx.compute('get_tcp_pose', reference_pose=target, source_frame=contact_frame, target_frame=target_frame)
    selection = ctx.compute('select_grasp', actor=actor, contact_point_id=contact_point_id,
        pre_grasp_dis=pre_dis, grasp_dis=pre_dis, rotate_num=rotate_num, grasp_mode=grasp_mode)
    if isinstance(selection, PlanningFailure):
        return selection
    return grasp_targets(ctx, actor, selection, pre_dis)


@skill(positional=('actor',), items=('selection',))
def approach(ctx, actor, selection, distance=.03, annotation=None):
    return ctx.compute('move_to_pose', target_pose=grasp_targets(ctx, actor, selection, distance, annotation))


def grasp_contacts(ctx, actor, annotation=None):
    if annotation is None:
        return ctx.read(f'actor/{actor}/point/contact/env')
    return ctx.manager.invoke('interaction.grasp_points',
        {'actor': actor, 'name': annotation, 'env_ids': ctx.envs}, ctx.observation)


def grasp_targets(ctx, actor, selection, distance, annotation=None):
    if (not isinstance(selection, tuple) or len(selection) != len(ctx.envs)
            or any(not isinstance(item, GraspSelection) for item in selection)):
        raise ValueError('approach requires one GraspSelection per batch row')
    contacts = grasp_contacts(ctx, actor, annotation)
    rows = point_rows(contacts)
    ids = [item.contact_id for item in selection]
    if any(not 0 <= index < len(row) for row, index in zip(rows, ids)):
        raise ValueError('contact_point_id outside semantic contacts')
    values = torch.stack([row[index] for row, index in zip(rows, ids)])
    angles = values.new_tensor([item.angle for item in selection])
    contact = Pose(values)
    return _rotate_about_target_y(_contact_to_grasp_pose(contact, pre_dis=distance), contact, angles)[:]


@skill(signals=('gripper_pos', *_CONTINUATION_SIGNALS), positional=('actor',))
def grasp_actor(ctx, actor, pre_grasp_dis=.1, grasp_dis=0., gripper_pos=None,
                contact_point_id=None, grasp_mode='auto', rotate_num=10, verify_approach=False, continuation=None, annotation=None):
    selection = ctx.compute('select_grasp', actor=actor, contact_point_id=contact_point_id,
                            pre_grasp_dis=pre_grasp_dis, grasp_dis=grasp_dis, grasp_mode=grasp_mode,
                            rotate_num=rotate_num, verify_approach=verify_approach, continuation=continuation, annotation=annotation)
    if isinstance(selection, PlanningFailure):
        return selection
    # Capture geometry once, as in the source plan; each solve still uses the latest Observation.
    pre = grasp_targets(ctx, actor, selection, pre_grasp_dis, annotation)
    final = grasp_targets(ctx, actor, selection, grasp_dis, annotation) if abs(pre_grasp_dis-grasp_dis) > 1e-8 else None
    yield from ctx.run('move_to_pose', target_pose=pre)
    if final is not None:
        yield from ctx.run('move_to_pose', target_pose=final)
    yield from ctx.run('close_gripper', pos=gripper_pos)
    return True


def get_place_geometry(
    actor_pose: Pose,
    tcp_pose: Pose,
    target_pose: Pose,
    *,
    functional_pose: Pose | None = None,
    arm_tag: str = "left",
    constrain: str = "auto",
    align_axis=None,
    actor_axis=(1., 0., 0.),
    actor_axis_type: str = "actor",
    pre_dis_axis="grasp",
) -> PlaceGeometry:
    """Compute placement using live actor/functional/TCP poses, never EE poses.

    All inputs and outputs are env-relative, xyzw. The target defines a point
    and alignment axes; auto/free alignment does not copy its full rotation.
    frame maps the complete actor/functional frame to the given target frame.
    """
    if constrain not in {"auto", "align", "free", "frame"}:
        raise ValueError("constrain must be auto, align, free or frame")
    if arm_tag not in {"left", "right"}:
        raise ValueError("arm_tag must be left or right")
    start = actor_pose if functional_pose is None else functional_pose
    matrix, target, actor, tcp = torch.broadcast_tensors(start.to_transformation_matrix(),
        target_pose.to_transformation_matrix(), actor_pose.to_transformation_matrix(), tcp_pose.to_transformation_matrix())
    matrix = matrix.clone()
    branch = constrain
    if constrain == "frame":
        matrix = target.clone()
    else:
        normal_rotation = _align_vectors(matrix[..., :3, 2], target[..., :3, 2])
        if constrain == "auto":
            approach = (normal_rotation @ tcp[..., :3, 0, None]).squeeze(-1)
            side = (approach * target[..., :3, 2]).sum(-1).abs() <= math.sqrt(.5)
            actor_axis = torch.where(side[..., None], tcp[..., :3, 0], tcp[..., :3, 2])
            side_axis = matrix.new_tensor((1. if arm_tag == 'left' else -1., 1., 0.))
            align_axis = torch.where(side[..., None], side_axis, matrix.new_tensor((0., 1., 0.)))[..., None, :]
            branch = ('auto_side' if bool(side) else 'auto_camera') if side.numel() == 1 else 'auto'
            actor_axis_type, constrain = "world", "align"
        matrix[..., :3, :3] = normal_rotation @ matrix[..., :3, :3]
        matrix[..., :3, 3] = target[..., :3, 3]
        if constrain == "align":
            axes = target[..., None, :3, 0] if align_axis is None else torch.as_tensor(align_axis, dtype=matrix.dtype, device=matrix.device)
            if axes.ndim < 1 or axes.shape[-1] != 3:
                raise ValueError("align_axis must contain 3-vectors")
            if axes.ndim == 1:
                axes = axes[None]
            norms = axes.norm(dim=-1, keepdim=True)
            if not torch.isfinite(axes).all() or not (norms.squeeze(-1) > 1e-8).any(dim=-1).all():
                raise ValueError("align_axis requires finite nonzero directions")
            axes = axes / norms.clamp_min(1e-8)
            direction = torch.as_tensor(actor_axis, dtype=matrix.dtype, device=matrix.device)
            if actor_axis_type == "actor":
                direction = (matrix[..., :3, :3] @ direction[..., None]).squeeze(-1)
            elif actor_axis_type == "world":
                direction = (normal_rotation @ direction[..., None]).squeeze(-1)
            else:
                raise ValueError("actor_axis_type must be actor or world")
            scores = (direction[..., None, :] * axes).sum(-1).masked_fill(norms.squeeze(-1) <= 1e-8, -torch.inf)
            axes = axes.expand(*scores.shape, 3)
            chosen = axes.gather(-2, scores.argmax(-1)[..., None, None].expand(*scores.shape[:-1], 1, 3)).squeeze(-2)
            projection = target[..., :3, :2] @ target[..., :3, :2].transpose(-1, -2)
            direction = (projection @ direction[..., None]).squeeze(-1)
            chosen = (projection @ chosen[..., None]).squeeze(-1)
            norm = direction.norm(dim=-1) * chosen.norm(dim=-1)
            opposite = (norm > 1e-8) & ((direction * chosen).sum(-1) / norm.clamp_min(1e-8) < -1 + 1e-8)
            normal = target[..., :3, 2]
            flip = 2 * normal[..., :, None] * normal[..., None, :] - torch.eye(3, device=matrix.device, dtype=matrix.dtype)
            rotation = torch.where(opposite[..., None, None], flip, _align_vectors(direction, chosen))
            matrix[..., :3, :3] = rotation @ matrix[..., :3, :3]
    delta = matrix @ pose_inv(start.to_transformation_matrix())
    target_actor, target_tcp = delta @ actor, delta @ tcp
    if isinstance(pre_dis_axis, str) and pre_dis_axis == "grasp":
        offset = target_actor[..., :3, 3] - target_tcp[..., :3, 3]
        offset = torch.where((offset.norm(dim=-1, keepdim=True) <= 1e-8), target_tcp[..., :3, 0], offset)
    else:
        axis = (0., 0., 1.) if isinstance(pre_dis_axis, str) and pre_dis_axis == "fp" else pre_dis_axis
        offset = (target[..., :3, :3] @ torch.as_tensor(axis, dtype=matrix.dtype, device=matrix.device).reshape(3, 1)).squeeze(-1)
    norm = offset.norm(dim=-1, keepdim=True)
    offset = offset / torch.where(norm > 1e-8, norm, 1.)
    if offset.shape == (1, 3):
        offset = offset[0]  # Preserve the single-pose helper's public shape.
    return PlaceGeometry(Pose.from_matrix(matrix), Pose.from_matrix(target_actor), Pose.from_matrix(target_tcp), offset, branch)


def place_geometry_candidates(actor_pose, tcp_pose, target_pose, *, rotate_num=8, **options):
    """Batched yaw/axis alternatives preserving the measured rigid attachment.

    Returns one PlaceGeometry with the candidate axis immediately before
    the pose components, including when there is only one env or candidate.
    """
    if type(rotate_num) is not int or rotate_num < 1:
        raise ValueError('rotate_num must be a positive integer')
    constrain = options.get('constrain', 'auto')
    actor = Pose(actor_pose[:][..., None, :])
    tcp = Pose(tcp_pose[:][..., None, :])
    expanded = dict(options)
    if options.get('functional_pose') is not None:
        expanded['functional_pose'] = Pose(options['functional_pose'][:][..., None, :])
    axes = options.get('align_axis')
    if constrain == 'align' and axes is not None:
        axes = torch.as_tensor(axes, device=tcp.p.device, dtype=tcp.p.dtype)
        if axes.ndim == 2:
            if axes.shape[-1] != 3 or not torch.isfinite(axes).all():
                raise ValueError('align_axis must contain finite 3-vectors')
            axes = axes[axes.norm(dim=-1) > 1e-8]
            if not len(axes):
                raise ValueError('align_axis requires nonzero directions')
            expanded['align_axis'] = axes[:, None, :]
            target = Pose(target_pose[:][..., None, :].expand(*target_pose.p.shape[:-1], len(axes), 7))
            geometry = get_place_geometry(actor, tcp, target, **expanded)
        else:
            geometry = get_place_geometry(actor, tcp, Pose(target_pose[:][..., None, :]), **expanded)
    elif constrain == 'auto':
        base = get_place_geometry(actor_pose, tcp_pose, target_pose, **options)
        angle = torch.arange(rotate_num, device=tcp.p.device, dtype=torch.float64) * (2 * math.pi / rotate_num)
        c, s = angle.cos().to(tcp.p.dtype), angle.sin().to(tcp.p.dtype)
        zero, one = torch.zeros_like(c), torch.ones_like(c)
        turns = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 3, 3)
        frame = base.aligned_start.to_transformation_matrix()[..., None, :, :].expand(*base.aligned_start.p.shape[:-1], rotate_num, 4, 4).clone()
        frame[..., :3, :3] = frame[..., :3, :3] @ turns
        geometry = get_place_geometry(actor, tcp, Pose.from_matrix(frame), **{**expanded, 'constrain': 'frame'})
        axis = options.get('pre_dis_axis', 'grasp')
        if not (isinstance(axis, str) and axis == 'grasp'):
            direction = base.approach_direction.expand_as(base.target_tcp.p)
            geometry = replace(geometry, approach_direction=direction[..., None, :].expand_as(geometry.target_tcp.p))
    else:
        geometry = get_place_geometry(actor, tcp, Pose(target_pose[:][..., None, :]), **expanded)
    return geometry


@skill(signals=('target_pose',), positional=('actor', 'target_pose'), calculation=True)
def get_place_pose(ctx, actor, target_pose, functional_point_id=None, pre_dis=.1, mode='local',
                   constrain='auto', align_axis=None, actor_axis=(1., 0., 0.),
                   actor_axis_type='actor', pre_dis_axis='grasp'):
    """Map a selected live actor/functional frame to a target TCP pose.

    constrain='frame' copies the complete desired frame; auto/align/free keep
    normal/yaw alignment policies. This geometry-only calculation does not
    search or plan; place_actor ranks allowed alternatives before execution.
    """
    geometries = _place_geometries(ctx, actor, target_pose, functional_point_id, mode,
        constrain=constrain, align_axis=align_axis, actor_axis=actor_axis,
        actor_axis_type=actor_axis_type, pre_dis_axis=pre_dis_axis)
    return geometries.at_distance(pre_dis)[:]


def _place_geometries(ctx, actor, target_pose, functional_point_id, mode, *,
                      grasp_mode=None, pre_dis=.1, dis=.02, rotate_num=8, **options):
    """Share one live geometry read between calculation and staged placement."""
    local_mode(mode)
    target = ctx.signal(value(target_pose), (7,), name='target_pose')
    actors, tcp = ctx.read(f'actor/{actor}/pose'), ctx.tcp
    functional = None
    if functional_point_id is not None:
        points = ctx.read(f'actor/{actor}/point/functional/env')
        if type(functional_point_id) is not int or any(not 0 <= functional_point_id < len(row) for row in point_rows(points)):
            raise ValueError('functional_point_id outside semantic points')
        functional = index_points(points, (slice(None), functional_point_id))
    if grasp_mode not in (None, 'auto', 'top_down', 'side'):
        raise ValueError('grasp_mode must be auto, top_down, side or None')
    args = dict(functional_pose=None if functional is None else Pose(functional), arm_tag=ctx.common['arm'], **options)
    poses = (Pose(actors), Pose(tcp), Pose(target))
    if grasp_mode is None:
        return get_place_geometry(*poses, **args)
    candidates = place_geometry_candidates(*poses, rotate_num=rotate_num, **args)
    if candidates.target_tcp.p.shape[1] == 1:
        return candidates[:, 0]
    paths = torch.stack((candidates.at_distance(pre_dis)[:], candidates.at_distance(dis)[:]), dim=2)
    chosen = ctx.compute('select_path', candidates=paths, grasp_mode=grasp_mode, return_indices=True)
    if isinstance(chosen, PlanningFailure):
        return chosen
    return candidates[torch.arange(len(ctx.envs), device=tcp.device), chosen[1]]


def container_entry_candidates(receiver, tcp, actor, bbox, bounds, *,
                               yaw_angles, lateral_preference="low", edge_margin=.003,
                               object_margin=.01,
                               approach_clearance=.02, release_clearance=.01, front_bias=0.,
                               tcp_tilt_degrees=None):
    """Rotate all held-object corners and entry candidates in one tensor batch.

    Inputs are receiver [N,4,4], tcp/actor [N,7], bbox/bounds [N,2,3].
    Returns [N,C,2,7] poses plus an [N,C] fit mask, including when N=1.
    Masked candidates never enter the planner. Robot collisions remain there.
    """
    to_receiver = pose_inv(receiver)
    wrist = to_receiver @ Pose(tcp).to_transformation_matrix()
    obj = to_receiver @ Pose(actor).to_transformation_matrix()
    pivot = obj[:, :3, 3]
    bits = torch.tensor(((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                         (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)), device=tcp.device, dtype=torch.bool)
    corners = torch.where(bits[None], bbox[:, None, 1], bbox[:, None, 0])
    corners = corners @ obj[:, :3, :3].transpose(-1, -2) + pivot[:, None]
    low, high = bounds.unbind(1)
    entry_low, entry_high = low[:, :2] + edge_margin, high[:, :2] - edge_margin
    yaw = tcp.new_tensor(yaw_angles)
    c, s, zero, one = yaw.cos(), yaw.sin(), torch.zeros_like(yaw), torch.ones_like(yaw)
    rotation = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(1, -1, 3, 3)
    if tcp_tilt_degrees is not None:
        angle = math.radians(tcp_tilt_degrees)
        tilt = tcp.new_tensor(((0., -1., 0.), (math.sin(angle), 0., math.cos(angle)),
                               (-math.cos(angle), 0., math.sin(angle))))
        rotation = rotation @ tilt @ wrist[:, None, :3, :3].transpose(-1, -2)
    points = (corners - pivot[:, None])[:, None] @ rotation.transpose(-1, -2) + pivot[:, None, None]
    minimum, maximum = points.amin(-2), points.amax(-2)
    size = maximum - minimum
    fit = ((size[..., :2] + 2 * object_margin <= (entry_high - entry_low)[:, None]).all(-1)
           & (size[..., 2] + release_clearance <= (high[:, 2] - low[:, 2])[:, None]))
    center = ((entry_low + entry_high) / 2)[:, None].expand(-1, len(yaw_angles), -1).clone()
    center[..., 1] = torch.maximum(entry_low[:, None, 1] + size[..., 1] / 2 + object_margin, center[..., 1] - front_bias)
    shift_low = entry_low[:, None] + object_margin - minimum[..., :2]
    shift_high = entry_high[:, None] - object_margin - maximum[..., :2]
    fit &= (shift_low <= shift_high).all(-1)
    shift = torch.minimum(torch.maximum(center - (minimum + maximum)[..., :2] / 2, shift_low), shift_high)
    shifts = shift[:, :, None].expand(-1, -1, 3, -1).clone()
    sides = (shift_low, shift_high) if lateral_preference == 'low' else (shift_high, shift_low)
    shifts[:, :, 1, 0], shifts[:, :, 2, 0] = sides[0][..., 0], sides[1][..., 0]
    # Preserve the original center/near-side/far-side ordering and allclose deduplication.
    same_center = torch.isclose(shifts, shifts[:, :, :1], rtol=1e-5, atol=1e-8).all(-1)
    same_side = torch.isclose(shifts[:, :, 2], shifts[:, :, 1], rtol=1e-5, atol=1e-8).all(-1)
    valid = fit[:, :, None].expand(-1, -1, 3).clone()
    valid[:, :, 1] &= ~same_center[:, :, 1]
    valid[:, :, 2] &= ~same_center[:, :, 2] & (same_center[:, :, 1] | ~same_side)
    goals = wrist[:, None, None, None].expand(-1, len(yaw_angles), 3, 2, -1, -1).clone()
    goals[..., :3, :3] = (rotation @ wrist[:, None, :3, :3])[:, :, None, None]
    goals[..., :3, 3] = ((rotation @ (wrist[:, :3, 3] - pivot)[:, None, :, None]).squeeze(-1) + pivot[:, None])[:, :, None, None]
    goals[..., :2, 3] += shifts[:, :, :, None]
    heights = torch.stack((high[:, 2] + approach_clearance, low[:, 2] + release_clearance), -1)
    goals[..., 2, 3] += heights[:, None, None] - minimum[:, :, None, None, 2]
    paths = Pose.from_matrix(receiver[:, None, None, None] @ goals)[:].reshape(len(tcp), -1, 2, 7)
    valid = valid.flatten(1)
    return paths, valid


@skill(signals=('receiver_pose', 'object_bbox', 'bounds'), positional=('actor',), calculation=True)
def select_container_entry(ctx, actor, receiver_pose, object_bbox, bounds, *,
                           lateral_preference='low', grasp_mode='auto',
                           yaw_angles=(0., math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2,
                                       3 * math.pi / 4, -3 * math.pi / 4, math.pi),
                           edge_margin=.003, object_margin=.01,
                           approach_clearance=.02, release_clearance=.01, front_bias=0.,
                           tcp_tilt_degrees=None):
    """Select a feasible two-stage top entry into a rectangular container.

    receiver_pose [N,7] is env-local; object_bbox [N,2,3] is actor-local and
    bounds [N,2,3] describe the current opening in receiver coordinates.
    tcp_tilt_degrees optionally tilts the measured held assembly from down;
    yaw_angles then specify absolute receiver-frame headings.
    Uses live actor/TCP poses and skill.select_path. Returns [N,2,7] or
    PlanningFailure, without execution. Robot collision geometry is supplied
    by the embodiment's planner configuration, not a camera-specific filter.
    """
    if lateral_preference not in ('low', 'high'):
        raise ValueError('lateral_preference must be low/high')
    yaw_angles = tuple(yaw_angles)
    if not yaw_angles or any(isinstance(a, bool) or not math.isfinite(a) for a in yaw_angles):
        raise ValueError('yaw_angles must contain finite angles in radians')
    if tcp_tilt_degrees is not None and (isinstance(tcp_tilt_degrees, bool)
            or not math.isfinite(tcp_tilt_degrees) or not 0. <= tcp_tilt_degrees <= 90.):
        raise ValueError('tcp_tilt_degrees must be None or a finite angle in [0, 90]')
    options = dict(edge_margin=edge_margin, object_margin=object_margin,
                   approach_clearance=approach_clearance,
                   release_clearance=release_clearance, front_bias=front_bias)
    if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in options.values()):
        raise ValueError('Entry clearances and margins must be finite nonnegative metres')
    receiver = ctx.signal(receiver_pose, (7,), name='receiver_pose')
    bbox = ctx.signal(object_bbox, (2, 3), name='object_bbox')
    opening = ctx.signal(bounds, (2, 3), name='bounds')
    if not (bbox[:, 1] > bbox[:, 0]).all():
        raise ValueError('object_bbox must have positive extents')
    actors, tcp = ctx.read(f'actor/{actor}/pose'), ctx.tcp
    frames = Pose(receiver).to_transformation_matrix()
    candidates, valid = container_entry_candidates(frames, tcp, actors, bbox, opening, yaw_angles=yaw_angles,
        lateral_preference=lateral_preference, tcp_tilt_degrees=tcp_tilt_degrees, **options)
    if not valid.any(-1).all():
        row = int((~valid.any(-1)).nonzero()[0, 0])
        return PlanningFailure(({'env_id': ctx.envs[row], 'status': 'no_container_entry', 'actor': actor},))
    return ctx.compute('select_path', candidates=candidates, candidate_mask=valid, grasp_mode=grasp_mode)


@skill(signals=('target_pose',), positional=('actor', 'target_pose'))
def place_actor(ctx, actor, target_pose, functional_point_id=None, pre_dis=.1, dis=.02,
                is_open=True, mode='local', constrain='auto', align_axis=None,
                actor_axis=(1., 0., 0.), actor_axis_type='actor', pre_dis_axis='grasp',
                grasp_mode='auto', rotate_num=8):
    geometries = _place_geometries(ctx, actor, target_pose, functional_point_id, mode,
        constrain=constrain, align_axis=align_axis, actor_axis=actor_axis,
        actor_axis_type=actor_axis_type, pre_dis_axis=pre_dis_axis,
        grasp_mode=grasp_mode, pre_dis=pre_dis, dis=dis, rotate_num=rotate_num)
    if isinstance(geometries, PlanningFailure):
        return geometries
    pre = geometries.at_distance(pre_dis)[:]
    # Freeze the chosen functional/actor goal, including release clearance.
    # After approach, remeasure the held transform without choosing a new yaw.
    final = geometries.aligned_start.add_bias(-float(dis) * geometries.approach_direction, coord='world')[:]
    yield from ctx.run('move_to_pose', target_pose=pre)
    if abs(pre_dis - dis) > 1e-8:
        target = ctx.compute('get_place_pose', actor=actor, target_pose=final,
            functional_point_id=functional_point_id, mode=mode, constrain='frame', pre_dis=0.)
        yield from ctx.run('move_to_pose', target_pose=target)
    if is_open:
        yield from ctx.run('open_gripper')
    return True


@skill(signals=('gripper_pos', 'lift', *_CONCURRENT_SIGNALS, *_CONTINUATION_SIGNALS), positional=('actor',))
def pick(ctx, actor, pre_grasp_dis=.1, grasp_dis=0., gripper_pos=None, contact_point_id=None,
         grasp_mode='auto', lift=None, concurrent=None, verify_approach=False, continuation=None, rotate_num=10):
    continuation = dict(continuation or {})
    if verify_approach and lift is not None:
        continuation.setdefault('lift', lift)
    options = dict(actor=actor, pre_grasp_dis=pre_grasp_dis, grasp_dis=grasp_dis,
                   gripper_pos=gripper_pos, contact_point_id=contact_point_id, grasp_mode=grasp_mode,
                   verify_approach=verify_approach, continuation=continuation or None, rotate_num=rotate_num)
    if concurrent is None:
        yield from ctx.run('grasp_actor', **options)
    else:
        from .bimanual import concurrent_stage
        yield from concurrent_stage(ctx, 'grasp_actor', options, concurrent)
    if lift is not None:
        yield from ctx.run('move_by_displacement', **displacement(lift))
    return True


@skill(signals=('target_pose', 'retreat', *_CONCURRENT_SIGNALS), positional=('actor', 'target_pose'))
def place(ctx, actor, target_pose, functional_point_id=None, pre_dis=.1, dis=.02, is_open=True,
          mode='local', retreat=None, concurrent=None, constrain='auto', align_axis=None,
          actor_axis=(1., 0., 0.), actor_axis_type='actor', pre_dis_axis='grasp',
          grasp_mode='auto', rotate_num=8):
    options = dict(actor=actor, target_pose=value(target_pose), functional_point_id=functional_point_id,
                   pre_dis=pre_dis, dis=dis, is_open=is_open, mode=mode, constrain=constrain,
                   align_axis=align_axis, actor_axis=actor_axis, actor_axis_type=actor_axis_type,
                   pre_dis_axis=pre_dis_axis, grasp_mode=grasp_mode, rotate_num=rotate_num)
    if concurrent is None:
        yield from ctx.run('place_actor', **options)
    else:
        from .bimanual import concurrent_stage
        yield from concurrent_stage(ctx, 'place_actor', options, concurrent)
    if retreat is not None:
        yield from ctx.run('move_by_displacement', **displacement(retreat))
    return True


@skill(signals=('target_pose', 'lift', 'retreat', 'grasp.gripper_pos', *_CONCURRENT_SIGNALS,
               *(f'grasp.{key}' for key in _CONTINUATION_SIGNALS)), positional=('actor', 'target_pose'))
def pick_and_place(ctx, actor, target_pose, grasp=None, lift=_DEFAULT_LIFT, place=None, retreat=None, concurrent=None):
    # Source default lift=.1; construct explicit rows internally for the default only.
    lift = ctx.signal(None, name='lift', default=.1) if lift is _DEFAULT_LIFT else lift
    grasp = dict(grasp or {})
    if grasp.get('verify_approach'):
        grasp.setdefault('continuation', {'lift': lift, 'place': {'target_pose': target_pose, **(place or {})}})
    yield from ctx.run('pick', actor=actor, lift=lift, concurrent=concurrent, **grasp)
    yield from ctx.run('place', actor=actor, target_pose=target_pose, retreat=retreat, **(place or {}))
    return True


def register(manager):
    register_tools(manager, (select_grasp, get_grasp_pose, approach, grasp_actor, get_place_pose, select_container_entry,
                            place_actor, pick, place, pick_and_place), dependencies=('skill.motion', 'skill.gripper', 'interaction.grasp_annotations'))
