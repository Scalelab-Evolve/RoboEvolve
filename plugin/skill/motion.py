"""TCP motion in env coordinates; rotations use xyzw quaternions."""
import math
import torch
from roboevolve.utils.pose import Pose
from .common import skill, register_tools, value, plan_targets, plan_candidates
from roboevolve.interface import ActionCommand, ControlGroup
from roboevolve.interface.action import compose_actions
from plugin.tool.planner.common.results import PlanningFailure, PlanningSuspended
from plugin.tool.planner.common.frames import tcp_to_ee, ee_to_tcp, tcp2ee_matrix
from .transforms import pose_candidate_costs


def local_mode(mode):
    if mode != 'local':
        raise ValueError('Tools accept env-local poses only; convert world poses before calling')


@skill(signals=('targets',))
def move_arm_joints(ctx, joints, targets, ticks):
    """Interpolate measured joint waypoints [env, waypoint, joint] without commanding other joints."""
    q = ctx.qpos
    stops = torch.cat((q[:, joints].unsqueeze(0), targets.transpose(0, 1)))
    phase = torch.linspace(0., 1., ticks, device=q.device, dtype=q.dtype)[1:, None, None]
    piece = torch.lerp(stops[:-1, None], stops[1:, None], phase.square() * (3. - 2. * phase))
    positions = q.expand(piece.size(0) * piece.size(1), -1, -1).clone()
    positions[..., joints] = piece.flatten(0, 1)
    mask = torch.zeros_like(positions, dtype=torch.bool)
    mask[..., joints] = True
    return ActionCommand(ctx.observation.metadata['world_id'], ctx.envs, ctx.common['robot'],
                         groups={'joint': ControlGroup(positions, mask)})


@skill(signals=('target_pose', 'poses'), positional=('target_pose',))
def move_to_pose(ctx, target_pose=None, mode='local', *, poses=None, max_skipped_waypoints=-1,
                 path_tolerance=(.002, .035), final_tolerance=(.002, .035)):
    """Plan one TCP target or a complete sequence, then execute one trajectory."""
    local_mode(mode)
    if poses is not None:
        if target_pose is not None:
            raise ValueError('Specify target_pose or poses, not both')
        return _plan_pose_sequence(ctx, poses, max_skipped_waypoints=max_skipped_waypoints,
                                   path_tolerance=path_tolerance, final_tolerance=final_tolerance)
    if max_skipped_waypoints not in (-1, 0):
        raise ValueError('max_skipped_waypoints requires poses')
    target = ctx.signal(value(target_pose), (7,), name='target_pose')
    return plan_targets(ctx, {ctx.common['arm']: target})


@skill(signals=('target_pose', 'poses'), positional=('target_pose',))
def move_to_pose_local(ctx, target_pose=None, max_joint_excursion=.20, max_joint_travel=.35, *,
                       on_failure='suspend', poses=None, max_skipped_waypoints=-1,
                       path_tolerance=(.002, .035), final_tolerance=(.002, .035)):
    """Keep a collision-planned contact step on a nearby joint branch.

    Inspect every sample, not just the endpoint. A rejected plan executes
    nothing; callers may subdivide the contact step or release and regrasp.
    Limits apply to each joint in radians (metres for prismatic joints).
    poses uses native whole-path planning; limits apply to each waypoint interval.
    max_skipped_waypoints=-1 permits any number of infeasible intermediate
    targets; 0 disables skips and positive values cap them. The final target
    is mandatory; removing a target replans the whole path from measured qpos.
    on_failure='return' reports {executed, failure} instead of suspending;
    invalid inputs and execution errors still propagate.
    """
    if on_failure not in ('suspend', 'return'):
        raise ValueError("on_failure must be 'suspend' or 'return'")
    if on_failure == 'return':
        # Keep the default ActionCommand/PlanningFailure calculation contract.
        def execute():
            try:
                yield from ctx.run('move_to_pose_local', target_pose=target_pose,
                                   max_joint_excursion=max_joint_excursion, max_joint_travel=max_joint_travel,
                                   poses=poses, max_skipped_waypoints=max_skipped_waypoints,
                                   path_tolerance=path_tolerance, final_tolerance=final_tolerance)
            except PlanningSuspended as exc:
                return {'executed': False, 'failure': exc.failure}
            return {'executed': True, 'failure': None}
        return execute()
    if any(not math.isfinite(v) or v <= 0 for v in (max_joint_excursion, max_joint_travel)):
        raise ValueError('Local joint motion limits must be finite and positive')
    if poses is not None:
        if target_pose is not None:
            raise ValueError('Specify target_pose or poses, not both')
        return _plan_pose_sequence(ctx, poses, max_joint_excursion, max_joint_travel, max_skipped_waypoints,
                                   path_tolerance=path_tolerance, final_tolerance=final_tolerance)
    if max_skipped_waypoints not in (-1, 0):
        raise ValueError('max_skipped_waypoints requires poses')
    action = ctx.compute('move_to_pose', target_pose=target_pose)
    return _check_local_motion(action, ctx.qpos, ctx.envs, max_joint_excursion, max_joint_travel)


def _check_local_motion(action, start, envs, max_joint_excursion, max_joint_travel):
    """Apply the same full-trajectory guard to a measured or predicted start."""
    if isinstance(action, PlanningFailure):
        return action
    group = action.group('joint')
    values = group.values if group.mask is None else torch.where(group.mask, group.values, start[None])
    path = torch.cat((start[None], values), dim=0)
    excursion = (values - start[None]).abs().amax(dim=(0, 2))
    travel = path.diff(dim=0).abs().sum(dim=0).amax(dim=-1)
    failures = tuple({'env_id': env, 'status': 'nonlocal_contact_motion',
                      'max_joint_excursion': float(excursion[row]), 'max_joint_travel': float(travel[row]),
                      'excursion_limit': max_joint_excursion, 'travel_limit': max_joint_travel}
                     for row, env in enumerate(envs)
                     if excursion[row] > max_joint_excursion or travel[row] > max_joint_travel)
    return PlanningFailure(failures) if failures else action


def _plan_pose_sequence(ctx, poses, max_joint_excursion=None, max_joint_travel=None, max_skipped_waypoints=-1,
                        *, path_tolerance=(.002, .035), final_tolerance=(.002, .035)):
    """Send all retained targets to native cuRobo; never execute a failed prefix."""
    if type(max_skipped_waypoints) is not int or max_skipped_waypoints < -1:
        raise ValueError('max_skipped_waypoints must be -1 or a nonnegative integer')
    if len(ctx.envs) == 1:
        if not isinstance(poses, torch.Tensor):
            poses = ctx.qpos.new_tensor(poses)
        if poses.ndim == 2:
            poses = poses.unsqueeze(0)
    if not isinstance(poses, torch.Tensor) or poses.ndim != 3 or poses.shape[1] < 1:
        raise ValueError('poses must be [N,K,7] with at least one waypoint')
    path = ctx.signal(poses, (poses.shape[1], 7), name='poses')
    if not torch.isfinite(path).all():
        raise ValueError('poses must be finite')
    return plan_targets(ctx, {ctx.common['arm']: path[:, -1]}, path=path,
                        path_tolerance=path_tolerance, final_tolerance=final_tolerance,
                        max_skipped_waypoints=max_skipped_waypoints,
                        max_joint_excursion=max_joint_excursion, max_joint_travel=max_joint_travel)


def displacement_target(ctx, x=None, y=None, z=None, quat=None, move_axis='world', reference_pose=None):
    """world: env XYZ; arm: env XY plus -z along the original tool +X axis."""
    if move_axis not in ('world', 'arm'):
        raise ValueError('move_axis must be world or arm')
    delta = torch.stack([ctx.signal(v, name=k, default=0.) for k, v in zip(('x', 'y', 'z'), (x, y, z))], dim=1)
    target = (ctx.tcp if reference_pose is None else ctx.signal(reference_pose, (7,), name='reference_pose')).clone()
    if move_axis == 'world':
        target[:, :3] += delta
    else:
        target[:, :2] += delta[:, :2]
        target[:, :3] -= delta[:, 2:3] * Pose(target).R[:, :, 0]
    if quat is not None:
        target[:, 3:] = ctx.signal(quat, (4,), name='quat')
    return target


@skill(signals=('x', 'y', 'z', 'quat', 'reference_pose'))
def move_by_displacement(ctx, x=None, y=None, z=None, quat=None, move_axis='world', *, reference_pose=None, execute=True):
    """Offset the measured or supplied TCP; execute=False only returns the target."""
    if type(execute) is not bool:
        raise TypeError('execute must be bool')
    target = displacement_target(ctx, x, y, z, quat, move_axis, reference_pose)
    return ctx.compute('move_to_pose', target_pose=target) if execute else target


@skill(signals=('z',))
def lift(ctx, z=None):
    amount = ctx.signal(z, name='z', default=.1)
    if not bool((amount > 0).all()):
        raise ValueError('lift requires positive z')
    return ctx.compute('move_by_displacement', z=amount)


def rotation_targets(reference, degrees, axis='pitch', pivot_mode='fixed_position', bias=.12):
    axes = {'roll': 0, 'x': 0, 'pitch': 1, 'y': 1, 'yaw': 2, 'z': 2}
    if axis.lower() not in axes or pivot_mode not in ('fixed_position', 'gripper_center'):
        raise ValueError('Invalid rotation axis or pivot_mode')
    # [N,K] angles are each relative to the same reference, not accumulated.
    angle = torch.deg2rad(degrees)
    quats = angle.new_zeros((*angle.shape, 4))
    quats[..., axes[axis.lower()]] = torch.sin(angle / 2)
    quats[..., 3] = torch.cos(angle / 2)
    turns = Pose(torch.cat((angle.new_zeros((*angle.shape, 3)), quats), dim=-1)).R
    origin = Pose(reference)
    rotations = origin.R[:, None] @ turns
    positions = origin.p[:, None].expand(-1, degrees.shape[1], -1).clone()
    if pivot_mode == 'gripper_center':
        positions += bias * (origin.R[:, None, :, 0] - rotations[..., :, 0])
    matrices = torch.eye(4, device=reference.device, dtype=reference.dtype).expand(*degrees.shape, 4, 4).clone()
    matrices[..., :3, :3], matrices[..., :3, 3] = rotations, positions
    return Pose.from_matrix(matrices)[:]


@skill(signals=('degrees', 'reference_pose'), positional=('degrees',))
def rotate_gripper(ctx, degrees, axis='pitch', pivot_mode='fixed_position', reference_pose=None):
    reference = ctx.tcp if reference_pose is None else ctx.signal(reference_pose, (7,), name='reference_pose')
    if len(ctx.envs) == 1 and not isinstance(degrees, torch.Tensor):
        degrees = reference.new_tensor(degrees)
    if not isinstance(degrees, torch.Tensor):
        raise TypeError('degrees must be a batch Tensor')
    if len(ctx.envs) == 1:
        degrees = degrees.reshape(1, -1)
    elif degrees.ndim == 1:
        degrees = degrees[:, None]
    if degrees.ndim != 2 or degrees.shape[0] != len(ctx.envs) or degrees.shape[1] < 1:
        raise ValueError('degrees requires [N] or [N,K]')
    angles = ctx.signal(degrees, (degrees.shape[1],), name='degrees')
    targets = rotation_targets(reference, angles, axis, pivot_mode, ctx.arm.get('gripper_bias', 0.))
    for index in range(targets.shape[1]):
        yield from ctx.run('move_to_pose', target_pose=targets[:, index])
    return True


@skill(signals=('pitch_degrees', 'reference_pose'), positional=('pitch_degrees',))
def rotate_gripper_pitch(ctx, pitch_degrees, pivot_mode='fixed_position', reference_pose=None):
    return rotate_gripper.function(ctx, pitch_degrees, 'pitch', pivot_mode, reference_pose)


@skill()
def back_to_origin(ctx):
    """Move to the recorded origin pose from the permitted Observation."""
    target = ctx.read(f"robot/{ctx.common['robot']}/link/{ctx.arm['ee_link']}/origin_pose")
    from plugin.tool.planner.common.frames import ee_to_tcp
    return ctx.compute('move_to_pose', target_pose=ee_to_tcp(target, ctx.arm)[:])



@skill(signals=('poses', 'target_pose'), positional=('poses', 'max_velocity', 'max_acceleration'))
def follow_path(ctx, poses=None, max_velocity=.2, max_acceleration=.5, hold=0., mode='local', *,
                target_pose=None, steps=10, arc_height=0., path_tolerance=(.002, .035),
                final_tolerance=(.002, .035), max_skipped_waypoints=0):
    """Track a complete Cartesian path with native cuRobo and the loaded collision world."""
    local_mode(mode)
    if target_pose is not None:
        if poses is not None:
            raise ValueError('Specify poses or target_pose, not both')
        if type(steps) is not int or steps < 1:
            raise ValueError('steps must be a positive integer')
        if not math.isfinite(arc_height) or arc_height < 0:
            raise ValueError('arc_height must be finite and nonnegative')
        start, end = ctx.tcp, ctx.signal(value(target_pose), (7,), name='target_pose')
        alpha = torch.linspace(0., 1., steps+1, device=start.device, dtype=start.dtype)[None, :, None]
        from roboevolve.utils.pose import quaternion_slerp
        quat = quaternion_slerp(start[:, None, 3:], end[:, None, 3:], alpha)
        position = torch.lerp(start[:, None, :3], end[:, None, :3], alpha)
        position[:, :, 2:3] += 4*arc_height*alpha*(1-alpha)
        poses = torch.cat((position, quat), dim=-1)
    elif steps != 10 or arc_height != 0.:
        raise ValueError('steps and arc_height require target_pose')
    if len(ctx.envs) == 1 and not isinstance(poses, torch.Tensor):
        poses = ctx.qpos.new_tensor(poses)
    if isinstance(poses, torch.Tensor) and len(ctx.envs) == 1 and poses.ndim == 2:
        poses = poses.unsqueeze(0)
    if not isinstance(poses, torch.Tensor) or poses.ndim != 3 or poses.shape[1] < 1:
        raise ValueError('poses must be [N,K,7] with at least one waypoint')
    path = ctx.signal(poses, (poses.shape[1], 7), name='poses')
    # Native planning supplies the exact start from measured joints through FK.
    return plan_targets(ctx, {ctx.common['arm']: path[:, -1]}, path=path,
                        max_velocity=max_velocity, max_acceleration=max_acceleration, hold=hold,
                        path_tolerance=path_tolerance, final_tolerance=final_tolerance,
                        max_skipped_waypoints=max_skipped_waypoints)



@skill(calculation=True)
def get_forward_offset(ctx, frame='tcp', reference='ee'):
    """Return the calibrated frame's signed +X offset from the reference, in metres.

    Frames are tcp, fingertip or ee. Scalar distances require coincident axes
    and no lateral offset; use get_tcp_pose for general rigid transforms.
    """
    if frame not in ('tcp', 'fingertip', 'ee') or reference not in ('tcp', 'fingertip', 'ee'):
        raise ValueError('frame and reference must be tcp, fingertip or ee')
    arm = ctx.arm
    identity = torch.eye(4, dtype=torch.float64)
    matrices = []
    for name in (reference, frame):
        if name == 'ee':
            matrices.append(identity)
        else:
            key = f'{name}2ee'
            if key not in arm:
                raise ValueError(f'Robot arm must explicitly configure {key}')
            matrices.append(tcp2ee_matrix({'tcp2ee': arm[key]}, identity))
    relative = matrices[0] @ torch.linalg.inv(matrices[1])
    if (not torch.allclose(relative[:3, :3], identity[:3, :3], atol=1e-6, rtol=0)
            or not torch.allclose(relative[1:3, 3], identity[1:3, 3], atol=1e-6, rtol=0)):
        raise ValueError('Forward offsets require aligned axes without lateral displacement; use get_tcp_pose')
    return float(relative[0, 3])


@skill(signals=('reference_pose',), calculation=True)
def get_tcp_pose(ctx, reference_pose=None, *, source_frame='tcp', target_frame='tcp'):
    """Read the TCP or convert an env-local pose between tcp, ee and fingertip.

    Frame offsets come from the selected robot arm's calibration. Fingertip
    calibration describes the asset's reference gripper opening, usually closed.
    No planning or motion is performed; the default result remains TCP [N,7].
    """
    if source_frame not in ('tcp', 'ee', 'fingertip') or target_frame not in ('tcp', 'ee', 'fingertip'):
        raise ValueError('source_frame and target_frame must be tcp, ee or fingertip')
    if reference_pose is None and source_frame != 'tcp':
        raise ValueError('source_frame requires reference_pose; measured input is always TCP')
    pose = ctx.tcp if reference_pose is None else ctx.signal(reference_pose, (7,), name='reference_pose')
    if source_frame == target_frame:
        return pose.clone()
    arm = ctx.arm
    for frame in (source_frame, target_frame):
        if frame != 'ee' and f'{frame}2ee' not in arm:
            raise ValueError(f'Robot arm must explicitly configure {frame}2ee')
    if source_frame != 'ee':
        pose = tcp_to_ee(pose, {'tcp2ee': arm[f'{source_frame}2ee']})
    if target_frame != 'ee':
        pose = ee_to_tcp(pose, {'tcp2ee': arm[f'{target_frame}2ee']})
    return pose[:]


@skill(signals=('candidates', 'candidate_mask'), positional=('candidates',), calculation=True)
def select_path(ctx, candidates, grasp_mode=None, candidate_mask=None, return_indices=False):
    """Select a fully planned path per env; no motion is executed.

    candidates: [N,C,K,7] env-local TCP poses. Each later segment starts
    from its own predecessor's predicted full joint state, including masks.
    With grasp_mode, rank by 70% first-pose posture and 30% total planned
    duration; otherwise retain input priority. Returns [N,K,7]. Execution
    must still plan from measured state.

    candidate_mask [N,C] excludes invalid candidates before any planning.
    return_indices also returns the selected candidate index per env.
    """
    if len(ctx.envs) == 1:
        if not isinstance(candidates, torch.Tensor):
            candidates = ctx.qpos.new_tensor(candidates)
        if candidates.ndim == 3:
            candidates = candidates.unsqueeze(0)
    if (not isinstance(candidates, torch.Tensor) or candidates.ndim != 4
            or candidates.shape[1] < 1 or candidates.shape[2] < 2 or candidates.shape[3] != 7):
        raise ValueError('candidates requires [N,C,K,7], at least one candidate and two stages')
    paths = ctx.signal(candidates, tuple(candidates.shape[1:]), name='candidates')
    if grasp_mode not in (None, 'auto', 'top_down', 'side'):
        raise ValueError('grasp_mode must be auto, top_down, side or None')
    directions = ctx.arm.get('grasp_mode_directions') if grasp_mode is not None else None
    env_count, candidate_count, stages = paths.shape[:3]
    valid = torch.ones(paths.shape[:2], dtype=torch.bool, device=paths.device) if candidate_mask is None else candidate_mask
    if (not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool
            or valid.shape != paths.shape[:2] or valid.device != paths.device):
        raise ValueError('candidate_mask must be bool [N,C] on the candidate device')
    if not valid.any(-1).all():
        raise ValueError('Each env must provide at least one active candidate')
    flat_paths = paths.flatten(0, 1)
    active = valid.flatten().nonzero().flatten()
    states = ctx.qpos[:, None].expand(-1, candidate_count, -1).flatten(0, 1)[active].clone()
    previous = None
    durations = paths.new_zeros(env_count * candidate_count)
    failures, frames = [], []
    # Stages depend on the preceding planned joint states; envs and surviving
    # candidates within a stage share one planner submission.
    for stage in range(stages):
        entries = active.tolist()
        envs = tuple(ctx.envs[index // candidate_count] for index in entries)
        targets = flat_paths[active, stage]
        results = plan_candidates(ctx, ctx.common['arm'], envs, targets, start_qpos=states, start_frame=previous)
        survivors, ends, masks, elapsed = [], [], [], []
        # Planner responses are heterogeneous Python objects with ragged paths.
        # Unpack only metadata here; all joint-state arithmetic is batched below.
        for index, result in enumerate(results):
            if isinstance(result, PlanningFailure):
                failures.extend({**f, 'candidate_index': entries[index]%candidate_count, 'path_stage': stage,
                                 'env_id': envs[index]} for f in result.failures)
                frames.extend(result.frames)
                continue
            group = result.group('joint')
            survivors.append(index)
            ends.append(group.values[-1, 0])
            masks.append(torch.ones_like(group.values[-1, 0], dtype=torch.bool) if group.mask is None else group.mask[-1, 0])
            elapsed.append(result.duration)
        keep = torch.tensor(survivors, device=paths.device, dtype=torch.long)
        active = active[keep]
        live = torch.zeros_like(valid).flatten()
        live[active] = True
        live = live.reshape_as(valid)
        if not live.any(-1).all():
            failed_row = int((~live.any(-1)).nonzero()[0, 0])
            failed_env = ctx.envs[failed_row]
            return PlanningFailure(tuple(f for f in failures if f['env_id'] == failed_env),
                                   frames=tuple(f for f in frames if f.env_id == failed_env))
        states = torch.where(torch.stack(masks), torch.stack(ends), states[keep])
        previous = targets[keep]
        durations[active] += durations.new_tensor(elapsed)
    durations = durations.reshape(env_count, candidate_count)
    if grasp_mode is None:
        choice = live.to(torch.int64).argmax(-1)
    else:
        costs = pose_candidate_costs(paths[:, :, 0], durations, arm=ctx.common['arm'],
            grasp_mode=grasp_mode, directions=directions, valid=live)
        choice = costs.argmin(-1)
    selected = paths[torch.arange(env_count, device=paths.device), choice].clone()
    return (selected, choice) if return_indices else selected


def register(manager):
    register_tools(manager, (move_arm_joints, move_to_pose, move_to_pose_local, move_by_displacement,
                             lift, rotate_gripper, rotate_gripper_pitch, back_to_origin, follow_path,
                             get_tcp_pose, get_forward_offset, select_path))
