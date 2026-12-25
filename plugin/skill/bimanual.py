"""Dual-arm phases use one cuRobo joint group with two simultaneous goals."""
from inspect import isgenerator
import torch
from roboevolve.interface import ActionCommand, ControlGroup
from .common import Context, skill, register_tools, displacement, plan_targets
from .pick_place import grasp_targets
from plugin.tool.planner.common.results import PlanningFailure, PlanningSuspended


@skill(signals=('left_target_pose', 'right_target_pose'))
def move_both_to_pose(ctx, left_target_pose, right_target_pose):
    return plan_targets(ctx, {'left': ctx.signal(left_target_pose, (7,), name='left_target_pose'),
                              'right': ctx.signal(right_target_pose, (7,), name='right_target_pose')})


@skill(signals=('left_path', 'right_path'))
def follow_paired_path(ctx, left_path, right_path, max_velocity=.35, max_acceleration=.65):
    """Track synchronized left and right TCP waypoints in one joint solve."""
    if left_path.ndim != 3 or left_path.shape != right_path.shape or left_path.shape[1] == 0 or left_path.shape[2] != 7:
        raise ValueError('Paired paths require matching [env, waypoint, 7] tensors')
    paths = {ctx.description['arms'][arm]['ee_link']: path
             for arm, path in (('left', left_path), ('right', right_path))}
    return plan_targets(ctx, {'left': left_path[:, -1], 'right': right_path[:, -1]}, path=paths,
                        max_velocity=max_velocity, max_acceleration=max_acceleration, max_skipped_waypoints=0)


@skill(signals=('left_target_pose', 'right_target_pose'))
def approach_paired_grasps(ctx, left_target_pose, right_target_pose, distance=.08, steps=8):
    """Choose equivalent jaw rolls with reachable pre-grasps and straight paired entries."""
    from roboevolve.utils.pose import Pose
    import math
    left, right = Pose(left_target_pose), Pose(right_target_pose)
    left_flip = left.add_rotation((math.pi, 0., 0.), coord=left)
    right_flip = right.add_rotation((math.pi, 0., 0.), coord=right)
    offsets = ctx.qpos.new_zeros(steps, 3)
    offsets[:, 0] = torch.linspace(-distance, 0., steps + 1, device=offsets.device)[1:]
    for pair in ((left_flip, right_flip), (left, right_flip), (left_flip, right), (left, right)):
        grips = dict(zip(('left', 'right'), pair))
        approach = plan_targets(ctx, {arm: pose.add_bias((-distance, 0., 0.))[:] for arm, pose in grips.items()})
        if isinstance(approach, PlanningFailure):
            failure = approach
            continue
        goals = {arm: pose[:] for arm, pose in grips.items()}
        path = {ctx.description['arms'][arm]['ee_link']: Pose(pose[:][:, None]).add_bias(offsets)[:]
                for arm, pose in grips.items()}
        settings = dict(path=path, max_velocity=.35, max_acceleration=.65, max_skipped_waypoints=0)
        joints = approach.group('joint')
        predicted = torch.where(joints.mask[-1], joints.values[-1], ctx.qpos)
        preview = plan_targets(ctx, goals, start_qpos=predicted, **settings)
        if isinstance(preview, PlanningFailure):
            failure = preview
            continue
        yield from ctx.command(approach)
        yield from ctx.command(plan_targets(ctx, goals, **settings))
        return True
    raise PlanningSuspended(failure)


def arm_context(ctx, arm):
    return Context(ctx.manager, ctx.observation, ctx.envs, {**ctx.common, 'arm': arm})


def merge_grippers(commands):
    """Merge disjoint joint masks in one env, never independently planned arm paths."""
    first = commands[0]
    if any((c.world, c.envs, c.robot_name) != (first.world, first.envs, first.robot_name) for c in commands):
        raise ValueError('Gripper actions must share robot and env selection')
    length = max(c.duration for c in commands)
    reference = first.group('joint')
    values = reference.values[-1:].expand(length, -1, -1).clone()
    mask = torch.zeros_like(values, dtype=torch.bool)
    for command in commands:
        group = command.group('joint')
        indices = torch.arange(length, device=values.device).clamp_max(command.duration-1)
        active = group.mask[indices]
        if (mask & active).any():
            raise ValueError('Gripper joint masks overlap')
        values = torch.where(active, group.values[indices], values)
        mask |= active
    return ActionCommand(first.world, first.envs, first.robot_name, groups={'joint': ControlGroup(values, mask)})


@skill(signals=('left_pos', 'right_pos'))
def together_open_gripper(ctx, left_pos=None, right_pos=None):
    return merge_grippers([arm_context(ctx, arm).compute('open_gripper', pos=pos)
                           for arm, pos in (('left', left_pos), ('right', right_pos))])


@skill(signals=('left_pos', 'right_pos'))
def together_close_gripper(ctx, left_pos=None, right_pos=None):
    return merge_grippers([arm_context(ctx, arm).compute('close_gripper', pos=pos)
                           for arm, pos in (('left', left_pos), ('right', right_pos))])


@skill(signals=('first.gripper_pos', 'second.gripper_pos', 'lift',
               *(f'{hand}.continuation.{key}' for hand in ('first', 'second')
                 for key in ('lift', 'place.target_pose'))), positional=('first', 'second'))
def dual_pick(ctx, first, second, lift=None, close_gripper=True):
    if type(close_gripper) is not bool:
        raise TypeError("close_gripper must be bool")
    targets = [dict(first), dict(second)]
    if {target['arm'] for target in targets} != {'left', 'right'}:
        raise ValueError('dual_pick requires distinct left and right arms')
    phases, closing = [], []
    for target in targets:
        arm, actor = target.pop('arm'), target.pop('actor')
        local = arm_context(ctx, arm)
        pos = target.pop('gripper_pos', None)
        pre, final = target.get('pre_grasp_dis', .1), target.get('grasp_dis', 0.)
        annotation = target.get('annotation')
        selected = local.compute('select_grasp', actor=actor, **target)
        if isinstance(selected, PlanningFailure):
            raise PlanningSuspended(selected)
        pre_goal = grasp_targets(local, actor, selected, pre, annotation)
        final_goal = grasp_targets(local, actor, selected, final, annotation)
        phases.append((arm, pre_goal, final_goal, pre != final))
        closing.append((arm, pos))
    yield from ctx.command(plan_targets(ctx, {arm: pre for arm, pre, _, _ in phases}))
    if any(extra for _, _, _, extra in phases):
        yield from ctx.command(plan_targets(ctx, {arm: final for arm, _, final, _ in phases}))
    if close_gripper:
        yield from ctx.command(merge_grippers([arm_context(ctx, arm).compute('close_gripper', pos=pos) for arm, pos in closing]))
    if lift is not None:
        lifts = lift if isinstance(lift, (tuple, list)) else (lift, lift)
        if len(lifts) != 2:
            raise ValueError('dual_pick lift requires one displacement or a pair')
        goals = {}
        from .motion import displacement_target
        for target, amount in zip((first, second), lifts):
            local = arm_context(ctx, target['arm'])
            goals[target['arm']] = displacement_target(local, **displacement(amount))
        yield from ctx.command(plan_targets(ctx, goals))
    return True


def concurrent_stage(ctx, name, options, concurrent):
    """Drive two phase streams against the same Observation and joint solve."""
    first, second = (name, options), concurrent
    streams, arms, current = [], [], []
    def single(command):
        yield command
        return True
    try:
        for index, entry in enumerate((first, second)):
            if index == 1:
                entry = entry() if callable(entry) else entry
                if not isinstance(entry, dict) or set(entry) != {'tool', 'args'}:
                    raise TypeError('concurrent requires {tool: skill name, args: parameters including arm}')
                entry = (entry['tool'], entry['args'])
            name, options = entry
            options = dict(options)
            arm = options.pop('arm', ctx.common.get('arm'))
            if arm not in ('left', 'right') or arm in arms:
                raise ValueError('Concurrent phases require two different arms')
            arms.append(arm)
            result = arm_context(ctx, arm).compute(name.removeprefix('skill.'), **options)
            if isinstance(result, PlanningFailure):
                raise PlanningSuspended(result)
            streams.append(result if isgenerator(result) else single(result))
            # Build the primary plan before evaluating the concurrent callable.
            try:
                current.append(next(streams[-1]))
            except StopIteration as done:
                if isinstance(done.value, PlanningFailure):
                    raise PlanningSuspended(done.value)
                current.append(None)
        while any(command is not None for command in current):
            goals, grippers = {}, []
            for arm, command in zip(arms, current):
                if command is None:
                    goals[arm] = arm_context(ctx, arm).tcp
                elif not isinstance(command, ActionCommand):
                    raise TypeError('Concurrent phases may yield only robot Actions')
                elif 'target_pose' in command.metadata:
                    goals[arm] = command.metadata['tcp_target_pose']
                else:
                    local = arm_context(ctx, arm)
                    indices = [ctx.description['joint_names'].index(n) for n in local.arm['gripper_joints']]
                    mask = command.group('joint').mask
                    if mask is None or bool(mask[..., [i for i in range(mask.shape[-1]) if i not in indices]].any()):
                        raise ValueError('Concurrent arm motion requires target-pose metadata for joint replanning')
                    goals[arm] = local.tcp
                    grippers.append(command)
            motion = plan_targets(ctx, goals)
            if isinstance(motion, PlanningFailure):
                raise PlanningSuspended(motion)
            command = merge_grippers([motion, *grippers]) if grippers else motion
            yield from ctx.command(command)
            for index, stream in enumerate(streams):
                if current[index] is not None:
                    try:
                        current[index] = stream.send(ctx.observation)
                    except StopIteration as done:
                        if isinstance(done.value, PlanningFailure):
                            raise PlanningSuspended(done.value)
                        current[index] = None
        return True
    finally:
        for stream in streams:
            stream.close()

@skill(signals=('grasp.gripper_pos', 'pre_narrow', 'retreat',
    *(f'concurrent_retreat.args.{key}' for key in ('target_pose', 'x', 'y', 'z', 'quat', 'pos', 'degrees'))),
    positional=('actor', 'from_arm', 'to_arm'))
def handover(ctx, actor, from_arm, to_arm, *, grasp, pre_narrow=None, retreat=None, concurrent_retreat=None):
    if {from_arm, to_arm} != {'left', 'right'}:
        raise ValueError('handover requires two distinct arms')
    if pre_narrow is not None:
        yield from ctx.run('close_gripper', arm=to_arm, pos=pre_narrow)
    yield from ctx.run('grasp_actor', actor=actor, arm=to_arm, **grasp)
    yield from ctx.run('open_gripper', arm=from_arm)
    if retreat is not None:
        options = {'arm': from_arm, **displacement(retreat)}
        if concurrent_retreat is None:
            yield from ctx.run('move_by_displacement', **options)
        else:
            yield from concurrent_stage(ctx, 'move_by_displacement', options, concurrent_retreat)
    return True


def register(manager):
    register_tools(manager, (move_both_to_pose, follow_paired_path, approach_paired_grasps, together_open_gripper, together_close_gripper, dual_pick, handover),
                   dependencies=('skill.pick_place', 'interaction.grasp_annotations'))
