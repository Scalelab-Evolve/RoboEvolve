"""Shared TCP calibration, vector alignment and pose-candidate scoring."""

from __future__ import annotations

import math

import torch

from roboevolve.utils.pose import Pose


def pose_candidate_costs(poses, durations, *, arm, grasp_mode='auto', directions=None, valid=None):
    """70% posture + 30% per-env normalized duration; lower is better.

    TCP +X is approach, +Z is the upper/camera side. Env axes are parallel
    to world axes. Auto uses the original configured preferred xyzw frame,
    including wrist roll; q and -q represent the same orientation.
    Side/top-down posture combines 70% projection and 30% heading error.
    Inputs have shape [...,C,7] and [...,C]; invalid candidates cost infinity
    and do not affect duration normalization.
    """
    if arm not in ('left', 'right'):
        raise ValueError('arm must be left or right')
    if grasp_mode not in ('auto', 'top_down', 'side'):
        raise ValueError('grasp_mode must be auto, top_down or side')
    pose = Pose(poses)
    if pose[:].ndim < 2:
        raise ValueError('Grasp scores require [...,C,7] TCP poses')
    if grasp_mode == 'auto':
        if not directions or 'auto' not in directions:
            raise ValueError('auto grasp scoring requires configured grasp_mode_directions["auto"] (xyzw)')
        preferred = poses.new_tensor(directions['auto'])
        if preferred.shape != (4,):
            raise ValueError('Preferred grasp orientation must be one xyzw quaternion')
        preferred = Pose(torch.cat((poses.new_zeros(3), preferred))).q[0]
        dot = (pose.q * preferred).sum(-1).abs().clamp(0., 1.)
        posture = 2 * torch.acos(dot) / math.pi
    else:
        rotation = pose.R
        approach = rotation[..., :, 0]
        down = (-approach[..., 2]).clamp(-1., 1.)
        reference = poses.new_tensor((1. if arm == 'left' else -1., 1., 0.)) / math.sqrt(2.)
        axis = rotation[..., :, 2] if grasp_mode == 'top_down' else approach
        heading = torch.acos((axis @ reference).clamp(-1., 1.)) / math.pi
        primary = (1 - down) / 2 if grasp_mode == 'top_down' else down.abs()
        posture = .7 * primary + .3 * heading
    lengths = torch.as_tensor(durations, dtype=poses.dtype, device=poses.device)
    if lengths.shape != posture.shape or not torch.isfinite(lengths).all() or (lengths < 0).any():
        raise ValueError('durations must be finite nonnegative [...,C] values')
    valid = torch.ones_like(lengths, dtype=torch.bool) if valid is None else valid
    if valid.shape != lengths.shape or valid.dtype != torch.bool or not valid.any(dim=-1).all():
        raise ValueError('valid must select at least one candidate per row')
    minimum = lengths.masked_fill(~valid, torch.inf).amin(dim=-1, keepdim=True)
    maximum = lengths.masked_fill(~valid, -torch.inf).amax(dim=-1, keepdim=True)
    spread = maximum - minimum
    time = torch.where(spread > 1e-8, (lengths - minimum) / spread.clamp_min(1e-8), 0.)
    return (.7 * posture + .3 * time).masked_fill(~valid, torch.inf)


def _align_vectors(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Batched source-to-target rotations, including zero/antiparallel vectors."""
    identity = torch.eye(3, dtype=source.dtype, device=source.device)
    output_dtype = source.dtype
    source, target = source.double(), target.double()
    source, target = torch.broadcast_tensors(source, target)
    source_norm, target_norm = source.norm(dim=-1, keepdim=True), target.norm(dim=-1, keepdim=True)
    source, target = source / source_norm.clamp_min(1e-8), target / target_norm.clamp_min(1e-8)
    dot = (source * target).sum(-1).clamp(-1, 1)
    fallback = torch.where((source[..., :1].abs() > .9), source.new_tensor((0., 1., 0.)), source.new_tensor((1., 0., 0.)))
    opposite_axis = torch.nn.functional.normalize(torch.linalg.cross(source, fallback), dim=-1, eps=1e-8)
    opposite = 2 * opposite_axis[..., :, None] * opposite_axis[..., None, :] - identity
    axis = torch.linalg.cross(source, target)
    axis = torch.nn.functional.normalize(axis, dim=-1, eps=1e-15)
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*dot.shape, 3, 3)
    cosine = dot[..., None, None]
    rotation = cosine * identity + (1 - cosine) * axis[..., :, None] * axis[..., None, :] + torch.sqrt((1 - cosine.square()).clamp_min(0)) * skew
    rotation = torch.where((dot < -1 + 1e-8)[..., None, None], opposite, rotation)
    stationary = (source_norm.squeeze(-1) <= 1e-8) | (target_norm.squeeze(-1) <= 1e-8) | (dot > 1 - 1e-8)
    return torch.where(stationary[..., None, None], identity, rotation).to(output_dtype)
