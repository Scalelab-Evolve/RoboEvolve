"""Fixed-root joint-object manipulation using permitted Tensor observations only."""
from roboevolve.observation.utils.values import index_points
import math
import torch
from roboevolve.interface import Wait
from roboevolve.utils.pose import Pose
from .common import skill, register_tools, seconds_steps
from plugin.tool.planner.common.results import PlanningFailure, PlanningSuspended


def model(ctx, actor):
    # Read permissions before exposing static model data.
    qpos = ctx.read(f'actor/{actor}/qpos')
    descriptor = ctx.observation.metadata.get('actors', {}).get(actor)
    if not descriptor or not descriptor.get('fix_root_link'):
        raise ValueError('Articulation tools require fixed-root kinematics in actor metadata')
    return descriptor, qpos


def point_at(ctx, actor, qpos, contact_point_id, point_type='contact'):
    descriptor, current = model(ctx, actor)
    names = descriptor['joint_names']
    if qpos.shape != current.shape or qpos.dtype != current.dtype or qpos.device != current.device or not torch.isfinite(qpos).all():
        raise ValueError('Articulation qpos must match observed [N,J], dtype and device')
    limits = ctx.read(f'actor/{actor}/qlimits')
    if bool(((qpos < limits[..., 0]-1e-6) | (qpos > limits[..., 1]+1e-6)).any()):
        raise ValueError('Articulation target exceeds joint limits')
    qpos = qpos.clamp(limits[..., 0], limits[..., 1])
    if 'env_descriptions' in descriptor:
        # Geometry may differ despite identical observation widths and names.
        from roboevolve.scene.actor.actors.articulation import forward_kinematics
        descriptions = descriptor['env_descriptions']
        rows, root_cache = [], {}
        for row, env in enumerate(ctx.envs):
            item = descriptions.get(env, descriptions.get(str(env)))
            if item is None:
                raise ValueError(f'Articulation {actor!r} does not exist in env {env}')
            points = item['points'][point_type]
            if type(contact_point_id) is not int or not 0 <= contact_point_id < len(points):
                raise ValueError('contact_point_id outside articulation contacts')
            roots = {}
            for name in item['kinematics']['root_links']:
                if name not in root_cache:
                    root_cache[name] = Pose(ctx.read(f'actor/{actor}/link/{name}/pose')).to_transformation_matrix()
                roots[name] = root_cache[name][row:row+1]
            matrices = forward_kinematics(item, roots, qpos[row:row+1])
            point = points[contact_point_id]
            rows.append(matrices[point['base']] @ qpos.new_tensor(point['matrix']))
        return Pose.from_matrix(torch.cat(rows))[:]
    points = descriptor['points'][point_type]
    if type(contact_point_id) is not int or not 0 <= contact_point_id < len(points):
        raise ValueError('contact_point_id outside articulation contacts')
    point = points[contact_point_id]
    from roboevolve.scene.actor.actors.articulation import forward_kinematics
    roots = {name: Pose(ctx.read(f'actor/{actor}/link/{name}/pose')).to_transformation_matrix()
             for name in descriptor['kinematics']['root_links']}
    matrices = forward_kinematics(descriptor, roots, qpos)
    return Pose.from_matrix(matrices[point['base']] @ qpos.new_tensor(point['matrix']))[:]


def trajectory(ctx, actor, target_qpos, contact_point_id, max_joint_step, max_position_step, point_type='contact', joint_limit_tolerance=1e-5):
    _, current = model(ctx, actor)
    target = ctx.signal(target_qpos, (current.shape[1],), name='target_qpos')
    limits = ctx.read(f'actor/{actor}/qlimits')
    if not math.isfinite(joint_limit_tolerance) or joint_limit_tolerance < 0:
        raise ValueError('joint_limit_tolerance must be finite and nonnegative')
    if bool(((current < limits[..., 0]-joint_limit_tolerance) | (current > limits[..., 1]+joint_limit_tolerance)).any()):
        raise ValueError(f'Observed articulation qpos exceeds limits: {current.tolist()}')
    start = current.clamp(limits[..., 0], limits[..., 1])
    step = current.new_tensor(max_joint_step).reshape(-1)
    if step.numel() not in (1, current.shape[1]) or not torch.isfinite(step).all() or bool((step <= 0).any()):
        raise ValueError('max_joint_step must contain positive values per joint')
    if max_position_step is not None and (not math.isfinite(max_position_step) or max_position_step <= 0):
        raise ValueError('max_position_step must be positive')
    count = max(1, int(torch.ceil(((target-start).abs()/step).max())))
    for _ in range(8):
        samples = [point_at(ctx, actor, start+(target-start)*(i/count), contact_point_id, point_type) for i in range(count+1)]
        largest = max(float((b[:, :3]-a[:, :3]).norm(dim=-1).max()) for a, b in zip(samples, samples[1:]))
        if max_position_step is None or largest <= max_position_step + 1e-9:
            return samples[1:]
        count *= math.ceil(largest/max_position_step)
    raise ValueError('Unable to satisfy articulation position step limit')


@skill(signals=('target_qpos', 'gripper_pos'), positional=('actor', 'contact_point_id', 'target_qpos'))
def follow_articulation_point(ctx, actor, contact_point_id, target_qpos, max_joint_step=math.radians(5),
                              max_position_step=.02, grasp_dis=0., gripper_pos=None,
                              grasp_mode='auto', already_grasped=True, local_motion=False, continuous=False,
                              max_skipped_waypoints=-1, joint_limit_tolerance=1e-5):
    """Follow held-contact FK; continuous=True preplans the entire path before motion."""
    if type(continuous) is not bool:
        raise TypeError('continuous must be bool')
    if type(max_skipped_waypoints) is not int or max_skipped_waypoints < -1:
        raise ValueError('max_skipped_waypoints must be -1 or a nonnegative integer')
    if max_skipped_waypoints > 0 and not continuous:
        raise ValueError('A positive max_skipped_waypoints requires continuous=True')
    if not already_grasped:
        yield from ctx.run('grasp_actor', actor=actor, pre_grasp_dis=grasp_dis, grasp_dis=grasp_dis,
                           gripper_pos=gripper_pos, contact_point_id=contact_point_id, grasp_mode=grasp_mode)
    contact = index_points(ctx.read(f'actor/{actor}/point/contact/env'), (slice(None, None, None), contact_point_id,))
    offset = torch.linalg.inv(Pose(contact).to_transformation_matrix()) @ Pose(ctx.tcp).to_transformation_matrix()
    path = trajectory(ctx, actor, target_qpos, contact_point_id, max_joint_step, max_position_step,
                      joint_limit_tolerance=joint_limit_tolerance)
    if continuous:
        poses = torch.stack([Pose.from_matrix(Pose(point).to_transformation_matrix() @ offset)[:] for point in path], dim=1)
        # A rejected sequence executes no prefix. Recovery belongs to the caller;
        # do not silently fall back to unchecked IK or partially execute it.
        return (yield from ctx.run('move_to_pose_local' if local_motion else 'move_to_pose', poses=poses,
                                  max_skipped_waypoints=max_skipped_waypoints))
    if local_motion:
        # Preserve the same hinge FK and held offset when subdividing. Never
        # fall back to an unconstrained endpoint move while holding a handle.
        _, initial = model(ctx, actor)
        limits = ctx.read(f'actor/{actor}/qlimits')
        initial = initial.clamp(limits[..., 0], limits[..., 1])
        goal = ctx.signal(target_qpos, (initial.shape[1],), name='target_qpos')
        def advance(start, end, depth=0):
            point = point_at(ctx, actor, end, contact_point_id)
            target = Pose.from_matrix(Pose(point).to_transformation_matrix() @ offset)[:]
            try:
                yield from ctx.run('move_to_pose_local', target_pose=target)
            except PlanningSuspended:
                if depth >= 3:
                    raise
                middle = (start+end)/2
                yield from advance(start, middle, depth+1)
                yield from advance(middle, end, depth+1)
        for i in range(len(path)):
            yield from advance(initial+(goal-initial)*(i/len(path)),
                               initial+(goal-initial)*((i+1)/len(path)))
        return True
    for point in path:
        target = Pose.from_matrix(Pose(point).to_transformation_matrix() @ offset)[:]
        yield from ctx.run('move_to_pose', target_pose=target)
    return True


@skill(signals=('target_qpos',), positional=('actor', 'target_qpos'), calculation=True)
def articulation_wrist_poses(ctx, actor, target_qpos, contact_point_id=0, max_position_step=.02, *,
                             point_type='contact', max_joint_step=math.radians(5), joint_limit_tolerance=1e-5):
    if point_type not in ('contact', 'functional'):
        raise ValueError('point_type must be contact or functional')
    contact = index_points(ctx.read(f'actor/{actor}/point/{point_type}/env'), (slice(None, None, None), contact_point_id,))
    offset = torch.linalg.inv(Pose(contact).to_transformation_matrix()) @ Pose(ctx.tcp).to_transformation_matrix()
    return torch.stack([Pose.from_matrix(Pose(point).to_transformation_matrix() @ offset)[:]
                        for point in trajectory(ctx, actor, target_qpos, contact_point_id, max_joint_step, max_position_step, point_type, joint_limit_tolerance)], dim=1)


@skill(signals=('grasp.gripper_pos',), positional=('actor',))
def operate_joint(ctx, actor, *, grasp, contact_point_id, fraction, joint_index=None, joint_name=None,
                  reference='lower', settle=0., max_joint_step=math.radians(5), max_position_step=.02,
                  fraction_step=None, max_regrasps=2, min_progress=.005,
                  slip_distance=.03, slip_angle=math.radians(20), retreat_distance=.04, max_segments=32,
                  local_motion=False, continuous=False, max_skipped_waypoints=-1, joint_limit_tolerance=1e-5):
    """Move to an absolute opening fraction; optional measured segments recover a lost grasp.

    Progress is normalized joint travel, slip distance is meters and slip angle
    is radians. None preserves the original single-grasp strategy.
    """
    if reference not in ('lower', 'upper'):
        raise ValueError('reference must be lower or upper')
    if type(continuous) is not bool:
        raise TypeError('continuous must be bool')
    if type(max_skipped_waypoints) is not int or max_skipped_waypoints < -1:
        raise ValueError('max_skipped_waypoints must be -1 or a nonnegative integer')
    if max_skipped_waypoints > 0 and not continuous:
        raise ValueError('A positive max_skipped_waypoints requires continuous=True')
    descriptor, current = model(ctx, actor)
    if joint_name is not None:
        if joint_index is not None:
            raise ValueError('Specify joint_name or joint_index, not both')
        if joint_name not in descriptor['joint_names']:
            raise ValueError(f'Unknown joint {joint_name!r} on {actor!r}')
        joint_index = descriptor['joint_names'].index(joint_name)
    elif joint_index is None:
        joint_index = 0  # Preserve the existing single-joint default.
    if type(joint_index) is not int or not 0 <= joint_index < current.shape[1]:
        raise ValueError('joint_index outside articulation joints')
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('fraction must be between 0 and 1')
    if fraction_step is not None:
        if len(ctx.envs) != 1:
            raise ValueError('Feedback joint operation requires one env per skill invocation')
        if not math.isfinite(fraction_step) or not 0 < fraction_step <= 1:
            raise ValueError('fraction_step must be in (0, 1]')
        if type(max_regrasps) is not int or max_regrasps < 0 or type(max_segments) is not int or max_segments < 1:
            raise ValueError('max_regrasps must be nonnegative and max_segments positive')
        if any(not math.isfinite(v) or v <= 0 for v in (min_progress, slip_distance, slip_angle, retreat_distance)):
            raise ValueError('Progress, slip and retreat thresholds must be finite and positive')
        return (yield from _operate_joint_feedback(ctx, actor, grasp, contact_point_id, fraction,
            joint_index, reference, settle, max_joint_step, max_position_step, fraction_step,
            max_regrasps, min_progress, slip_distance, slip_angle, retreat_distance, max_segments,
            local_motion, continuous, max_skipped_waypoints, joint_limit_tolerance))
    yield from ctx.run('grasp_actor', actor=actor, **grasp)
    if settle:
        yield from ctx.command(Wait(seconds_steps(settle, ctx.dt)))
    target = ctx.read(f'actor/{actor}/qpos').clone()
    limits = ctx.read(f'actor/{actor}/qlimits')[:, joint_index]
    span = (limits[:, 1]-limits[:, 0])*fraction
    target[:, joint_index] = limits[:, 0]+span if reference == 'lower' else limits[:, 1]-span
    return (yield from ctx.run('follow_articulation_point', actor=actor, contact_point_id=contact_point_id,
                             target_qpos=target, max_joint_step=max_joint_step, max_position_step=max_position_step,
                             local_motion=local_motion, continuous=continuous, max_skipped_waypoints=max_skipped_waypoints,
                             joint_limit_tolerance=joint_limit_tolerance))


def _operate_joint_feedback(ctx, actor, grasp, contact, goal, joint, reference, settle,
                            joint_step, position_step, step, max_regrasps, epsilon,
                            slip_distance, slip_angle, retreat, max_segments, local_motion, continuous, max_skipped_waypoints, joint_limit_tolerance):
    limits = ctx.read(f'actor/{actor}/qlimits')[0, joint]
    lo, hi = (float(value) for value in limits)
    if hi <= lo:
        raise ValueError('Joint travel must be positive')
    def opening():
        value = (float(ctx.read(f'actor/{actor}/qpos')[0, joint])-lo)/(hi-lo)
        return value if reference == 'lower' else 1-value
    direction = 1. if goal >= opening() else -1.
    def grip_offset():
        point = Pose(index_points(ctx.read(f'actor/{actor}/point/contact/env'), (slice(None, None, None), contact,))).to_transformation_matrix()
        return torch.linalg.inv(point) @ Pose(ctx.tcp).to_transformation_matrix()
    failures, frames = [], []
    def failure(reason):
        details = {'env_id': ctx.envs[0], 'status': reason, 'actor': actor,
                   'opening': opening(), 'target_fraction': goal, 'regrasps': regrasps}
        return PlanningFailure((*failures, details), frames=tuple(frames))

    regrasps, held, anchor = 0, False, None
    for _ in range(max_segments):
        # The articulation may keep moving during release/retreat. Satisfying
        # the joint goal takes precedence over another grasp or slip recovery.
        if direction*(goal-opening()) <= epsilon:
            return True
        reason = None
        try:
            if not held:
                # Resolve the existing contact candidates again from measured poses.
                grasp_start = ctx.tcp.clone()
                yield from ctx.run('grasp_actor', actor=actor, **grasp)
                if settle:
                    yield from ctx.command(Wait(seconds_steps(settle, ctx.dt)))
                anchor, held = grip_offset(), True
            before = opening()
            if direction*(goal-before) <= epsilon:
                return True
            target_fraction = before+direction*min(step, abs(goal-before))
            target = ctx.read(f'actor/{actor}/qpos').clone()
            target[:, joint] = lo+(hi-lo)*target_fraction if reference == 'lower' else hi-(hi-lo)*target_fraction
            yield from ctx.run('follow_articulation_point', actor=actor, contact_point_id=contact,
                target_qpos=target, max_joint_step=joint_step, max_position_step=position_step,
                local_motion=local_motion, continuous=continuous, max_skipped_waypoints=max_skipped_waypoints,
                joint_limit_tolerance=joint_limit_tolerance)
            if settle:
                yield from ctx.command(Wait(seconds_steps(settle, ctx.dt)))
            after = opening()
            if direction*(goal-after) <= epsilon:
                return True
            offset = grip_offset()
            translation = float((offset[:, :3, 3]-anchor[:, :3, 3]).norm(dim=-1).max())
            rotation = anchor[:, :3, :3].transpose(-1, -2) @ offset[:, :3, :3]
            angle = float(torch.acos(((rotation.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1)).max())
            if translation > slip_distance or angle > slip_angle:
                reason = 'grasp_slipped'
            elif direction*(after-before) < epsilon:
                reason = 'joint_stalled'
            else:
                continue
        except PlanningSuspended as exc:
            reason = 'joint_planning_failed'
            failures.extend(exc.failure.failures)
            frames.extend(exc.failure.frames)
        if direction*(goal-opening()) <= epsilon:
            return True
        if regrasps >= max_regrasps:
            return failure(reason)
        if held or not torch.allclose(ctx.tcp, grasp_start, atol=1e-6, rtol=0.):
            try:
                yield from ctx.run('open_gripper')
                yield from ctx.run('move_by_displacement', z=retreat, move_axis='arm')
            except PlanningSuspended as exc:
                failures.extend(exc.failure.failures)
                frames.extend(exc.failure.frames)
                return failure('joint_recovery_failed')
        regrasps += 1
        held = False
    return failure('joint_segment_limit')


@skill(signals=('target_qpos',), positional=('actor',))
def push_articulation(ctx, actor, *, target_qpos, contact_point_id=0, pre_grasp_dis=.04, grasp_mode='side'):
    _, current = model(ctx, actor)
    target = ctx.signal(target_qpos, (current.shape[1],), name='target_qpos')
    contact = index_points(ctx.read(f'actor/{actor}/point/contact/env'), (slice(None, None, None), contact_point_id,))
    delta = point_at(ctx, actor, target, contact_point_id)[:, :3] - contact[:, :3]
    yield from ctx.run('close_gripper')
    selection = ctx.compute('select_grasp', actor=actor, contact_point_id=contact_point_id,
                            pre_grasp_dis=pre_grasp_dis, grasp_mode=grasp_mode)
    from .pick_place import grasp_targets
    from plugin.tool.planner.common.results import PlanningFailure
    if isinstance(selection, PlanningFailure):
        return selection
    pre = grasp_targets(ctx, actor, selection, pre_grasp_dis)
    final = grasp_targets(ctx, actor, selection, 0.)
    final[:, :3] += delta
    if abs(pre_grasp_dis) > 1e-8:
        yield from ctx.run('move_to_pose', target_pose=pre)
    yield from ctx.run('move_to_pose', target_pose=final)
    yield from ctx.run('close_gripper')
    return True


def register(manager):
    register_tools(manager, (follow_articulation_point, articulation_wrist_poses, operate_joint, push_articulation),
                   dependencies=('skill.pick_place',))
