"""Interpolated opening/closing and direct device or normalized commands."""
import torch
from roboevolve.interface import ActionCommand, ControlGroup, ActionType
from .common import skill, register_tools, seconds_steps


def gripper_action(ctx, target, *, interpolate, steps, unit='normalized'):
    qpos, arm = ctx.qpos, ctx.arm
    indices = [ctx.description['joint_names'].index(name) for name in arm['gripper_joints']]
    low, high = arm.get('gripper_scale', (-.01, .045))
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
    values = qpos.unsqueeze(0).expand(steps, -1, -1).clone()
    mask = torch.zeros_like(values, dtype=torch.bool)
    values[:, :, indices] = positions[:, :, None] if endpoints is None else positions
    mask[:, :, indices] = True
    return ActionCommand(ctx.description['world_id'], ctx.envs, ctx.common['robot'],
                         groups={'joint': ControlGroup(values, mask, ActionType.QPOS)})


@skill(signals=('pos',), positional=('pos',))
def open_gripper(ctx, pos=None):
    return gripper_action(ctx, ctx.signal(pos, name='pos', default=1.), interpolate=True,
                   steps=ctx.arm.get('gripper_steps', 200))


@skill(signals=('pos',), positional=('pos',))
def close_gripper(ctx, pos=None):
    return gripper_action(ctx, ctx.signal(pos, name='pos', default=0.), interpolate=True,
                   steps=ctx.arm.get('gripper_steps', 200))


@skill(signals=('command',), positional=('command',))
def command_gripper(ctx, command, unit='normalized', hold=None):
    # The source uses its ordinary interpolation when hold is omitted.
    return gripper_action(ctx, ctx.signal(command, name='command'), unit=unit,
        interpolate=hold is None, steps=ctx.arm.get('gripper_steps', 200) if hold is None else seconds_steps(hold, ctx.dt))


def register(manager):
    register_tools(manager, (open_gripper, close_gripper, command_gripper))
