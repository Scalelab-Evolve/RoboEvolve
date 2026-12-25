"""Interpolated opening/closing and direct device or normalized commands."""
import math

import torch
from roboevolve.interface import ActionCommand, ControlGroup, ActionType
from .common import skill, register_tools, seconds_steps


def gripper_action(ctx, target, *, interpolate, steps, unit='normalized'):
    qpos, arm = ctx.qpos, ctx.arm
    indices = [ctx.description['joint_names'].index(name) for name in arm['gripper_joints']]
    low, high = arm.get('gripper_scale', (-.01, .045))
    time_constant = arm.get('gripper_travel_time_constant')
    if (time_constant is not None or 'gripper_hold_seconds' in arm or 'gripper_record_stride' in arm) and not arm.get('gripper_joint_positions'):
        low = max(low, arm.get('gripper_min', 0.))
    if not high > low:
        raise ValueError('gripper_scale must be increasing')
    endpoints = arm.get('gripper_joint_positions')
    bounds = None
    if endpoints is not None:
        bounds = qpos.new_tensor([endpoints[name] for name in arm['gripper_joints']])
        if bounds.shape != (len(indices), 2) or not torch.isfinite(bounds).all() or (bounds[:, 0] == bounds[:, 1]).any():
            raise ValueError('gripper_joint_positions requires finite distinct [closed, open] endpoints')
    if unit == 'device':
        target = ((target - low) / (high - low) if bounds is None else
                  (target - bounds[0, 0]) / (bounds[0, 1] - bounds[0, 0]))
    elif unit != 'normalized':
        raise ValueError('unit must be normalized or device')
    if not bool(((target >= 0) & (target <= 1)).all()):
        raise ValueError('gripper command outside its range')
    if type(steps) is not int or steps < 1:
        raise ValueError('gripper steps must be positive')
    if 'gripper_record_stride' in arm:
        positions = _recorded_targets(ctx, arm, indices, target, low, high, bounds, 1 if interpolate else steps)
        return _joint_command(ctx, qpos, indices, positions)
    if interpolate and time_constant is not None:
        goal = (low + target[:, None] * (high - low) if bounds is None else
                bounds[:, 0] + target[:, None] * (bounds[:, 1] - bounds[:, 0]))
        distance = (qpos[:, indices] - goal).abs().amax().item()
        # Measured free travel settles exponentially to within 1 mm of the target.
        steps = seconds_steps(time_constant * math.log(max(1., distance / .001)), ctx.dt)
        interpolate = False
    elif 'gripper_hold_seconds' in arm:
        if interpolate:
            steps = seconds_steps(arm['gripper_hold_seconds'], ctx.dt)
            interpolate = False
        # A repeated open only needs one command tick to retain its target.
        open_q = high if bounds is None else bounds[:, 1]
        if bool((target == 1).all()) and bool(((qpos[:, indices] - open_q).abs() < .0005).all()):
            steps = 1
    current = ((qpos[:, indices].mean(dim=-1) - low) / (high - low)).clamp(0, 1)
    if interpolate:
        alpha = torch.linspace(0., 1., steps, dtype=qpos.dtype, device=qpos.device)[:, None]
        opening = current[None] + alpha * (target - current)[None]
    else:
        opening = target[None].expand(steps, -1)
    positions = (low + (high - low) * opening).clamp_min(arm.get('gripper_min', 0.))
    # Optional native joint endpoints support reverse-closing and signed mimic
    # mechanisms. The public command remains 0=closed, 1=open.
    if endpoints is not None:
        current = ((qpos[:, indices] - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])).mean(-1).clamp(0, 1)
        opening = current[None] + alpha * (target - current)[None] if interpolate else target[None].expand(steps, -1)
        positions = bounds[:, 0] + opening[:, :, None] * (bounds[:, 1] - bounds[:, 0])
    return _joint_command(ctx, qpos, indices, positions[:, :, None] if endpoints is None else positions)


def _joint_command(ctx, qpos, indices, positions):
    values = qpos.unsqueeze(0).expand(len(positions), -1, -1).clone()
    mask = torch.zeros_like(values, dtype=torch.bool)
    values[:, :, indices] = positions
    mask[:, :, indices] = True
    return ActionCommand(ctx.description['world_id'], ctx.envs, ctx.common['robot'],
                         groups={'joint': ControlGroup(values, mask, ActionType.QPOS)})


def _recorded_targets(ctx, arm, indices, target, low, high, bounds, hold_steps):
    # Start from the last applied command: an object can keep measured fingers apart.
    start = ctx.read(f"robot/{ctx.common['robot']}/target_qpos")[:, indices]
    closed = start.new_full((len(indices),), low) if bounds is None else bounds[:, 0]
    opened = start.new_full((len(indices),), high) if bounds is None else bounds[:, 1]
    goal = (closed + target[:, None] * (opened - closed)).expand_as(start)
    goal = torch.where(target[:, None] == 0, closed, goal)
    goal = torch.where(target[:, None] == 1, opened, goal)
    travel = ((goal - start) / (opened - closed)).abs().amax(dim=-1)
    stride = arm['gripper_record_stride']
    # Reserve enough advancing control ticks to expose intermediate targets at sensor cadence.
    full_travel = seconds_steps(.8, ctx.dt)
    if 'gripper_close_ramp_steps' in arm:
        closing = ((goal - start) / (opened - closed)).mean(-1) < 0
        full_travel = torch.where(closing, arm['gripper_close_ramp_steps'], full_travel)
    ticks = torch.ceil(travel * full_travel).long().clamp_min(3 * stride)
    ticks = torch.where(travel > 1e-6, ticks, 0)
    longest = int(ticks.max().item())
    duration = max(1, longest + stride - 1 if longest else 1, hold_steps)
    clock = torch.arange(1, duration + 1, device=start.device)[:, None]
    alpha = (clock / ticks.clamp_min(1)).clamp_max(1).to(start)
    positions = torch.lerp(start[None], goal[None], alpha[..., None])
    return torch.where((clock >= ticks)[..., None], goal[None], positions)


@skill(signals=('pos',), positional=('pos',))
def open_gripper(ctx, pos=None):
    return gripper_action(ctx, ctx.signal(pos, name='pos', default=1.), interpolate=True,
                   steps=ctx.arm.get('gripper_steps', 200))


@skill(signals=('pos',), positional=('pos',))
def close_gripper(ctx, pos=None):
    target = ctx.signal(pos, name='pos', default=0.)
    ramp_steps = ctx.arm.get('gripper_close_ramp_steps')
    if ramp_steps is None or 'gripper_record_stride' in ctx.arm:
        return gripper_action(ctx, target, interpolate=True, steps=ctx.arm.get('gripper_steps', 200))
    command = gripper_action(ctx, target, interpolate=False, steps=ramp_steps)
    values = command.groups['joint'].values
    alpha = torch.linspace(0., 1., len(values), device=values.device, dtype=values.dtype)[:, None, None]
    values.copy_(torch.lerp(ctx.qpos, values, alpha))
    return command


@skill(signals=('command',), positional=('command',))
def command_gripper(ctx, command, unit='normalized', hold=None):
    # The source uses its ordinary interpolation when hold is omitted.
    return gripper_action(ctx, ctx.signal(command, name='command'), unit=unit,
        interpolate=hold is None, steps=ctx.arm.get('gripper_steps', 200) if hold is None else seconds_steps(hold, ctx.dt))


def register(manager):
    register_tools(manager, (open_gripper, close_gripper, command_gripper))
