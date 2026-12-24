"""Batched object tilt and pose stability checks."""

from math import cos, radians, sin

import torch

from roboevolve.utils.pose import Pose


def height_tolerance(half_height, minimum):
    """Vertical placement allowance in metres, based on the physical centre-to-bottom span."""
    margin = half_height * .10
    return margin.clamp_min(minimum) if torch.is_tensor(margin) else max(minimum, margin)


def tipped_over(poses, *, angle_deg):
    """Return one flag per pose for tilts at or above the specified angle."""
    if not 0 < angle_deg <= 180:
        raise ValueError("angle_deg must be in (0, 180]")
    return Pose(poses).R[..., 2, 2] <= cos(radians(angle_deg))


def within_pose_tolerance(window, *, distance=.010, angle_deg=1.):
    """Bound the largest translation and shortest quaternion angle across all sample pairs."""
    chord = 2 * sin(radians(angle_deg) / 4)
    p = window[..., :3]
    q = torch.nn.functional.normalize(window[..., 3:], dim=-1)
    translation = (p[:, None] - p).norm(dim=-1).amax()
    rotation = torch.minimum((q[:, None] - q).norm(dim=-1), (q[:, None] + q).norm(dim=-1)).amax()
    return bool((translation <= distance + 1e-7) & (rotation <= chord + 1e-7))


def stable_pose_window(obs, poses, valid, history, *, steps=20, distance=.010, angle_deg=1., by_world=True):
    """Compare every pair of poses in the last consecutive valid control samples per env."""
    if steps < 1 or distance < 0 or not 0 <= angle_deg <= 180:
        raise ValueError("Expected positive steps, nonnegative distance and angle_deg in [0, 180]")
    if poses.ndim not in (2, 3) or poses.shape[-1] != 7:
        raise ValueError("Expected [env, 7] or [env, objects, 7] poses")
    revision = obs.metadata.get("revision")
    result = []
    for i, env in enumerate(obs.env_ids):
        key = (obs.metadata.get("world_id"), env) if by_world else env
        pose = poses[i]
        if not valid[i] or not pose.isfinite().all() or ((pose[..., 3:].norm(dim=-1) - 1).abs() > .001).any():
            history.pop(key, None)
            result.append(False)
            continue
        last, window = history.get(key, (None, poses[:0]))
        if revision is None or last != revision:
            window = torch.cat((window, pose[None]))[-steps:]
            history[key] = revision, window
        if len(window) < steps:
            result.append(False)
            continue
        result.append(within_pose_tolerance(window, distance=distance, angle_deg=angle_deg))
    return result
