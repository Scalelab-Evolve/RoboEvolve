"""Batched posture checks for objects whose local +Z points up."""

from math import cos, radians

from roboevolve.utils.pose import Pose


def tipped_over(poses, *, angle_deg):
    """Return one flag per pose for tilts at or above the specified angle."""
    if not 0 < angle_deg <= 180:
        raise ValueError("angle_deg must be in (0, 180]")
    return Pose(poses).R[..., 2, 2] <= cos(radians(angle_deg))
