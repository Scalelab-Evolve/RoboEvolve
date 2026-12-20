"""CPU Cartesian waypoint IK and retiming, migrated from RoboEvolve.

The service boundary owns numpy data; no Observation Tensor is converted here.
Preserves source no-collision path semantics and velocity/acceleration limits.
"""
from __future__ import annotations
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


class WaypointPlanningError(ValueError):
    """No feasible IK solution or timing exists for the requested path."""


def _origin_matrix(element) -> np.ndarray:
    """URDF origin: translation, then fixed-axis roll, pitch, yaw."""
    matrix = np.eye(4)
    if element is None:
        return matrix
    matrix[:3, 3] = [float(v) for v in element.get("xyz", "0 0 0").split()]
    roll, pitch, yaw = (float(v) for v in element.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    matrix[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                      [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                      [-sp, cp * sr, cp * cr]]
    return matrix


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    k = 1.0 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                     [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Axis times angle of a rotation matrix, stable near 0 and pi."""
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cosine)
    skew = np.array([rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]])
    if angle < 1e-9:
        return skew / 2.0
    if np.pi - angle < 1e-6:
        # sin(angle) vanishes; recover the axis from the symmetric part.
        axis = np.sqrt(np.maximum((np.diag(rotation) + 1.0) / 2.0, 0.0))
        largest = int(np.argmax(axis))
        for index in range(3):
            if index != largest and rotation[largest, index] + rotation[index, largest] < 0:
                axis[index] = -axis[index]
        if skew @ axis < 0:
            axis = -axis
        return axis / np.linalg.norm(axis) * angle
    return skew / (2.0 * np.sin(angle)) * angle


class KinematicChain:
    """Serial chain between two links of a URDF, in the frame of the first link."""

    def __init__(self, segments, joint_names, lower, upper):
        # segments: (fixed transform before the joint, kind, axis, index into q or -1)
        self.segments = segments
        self.joint_names = list(joint_names)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)

    @classmethod
    def from_urdf(cls, urdf_path, base_link: str, tip_link: str, joint_names) -> "KinematicChain":
        root = ET.parse(Path(urdf_path)).getroot()
        parents = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
        joints = []
        link = tip_link
        while link != base_link:
            if link not in parents:
                raise ValueError(f"URDF link {tip_link!r} is not a descendant of {base_link!r}")
            joints.append(parents[link])
            link = parents[link].find("parent").get("link")
        joint_names = list(joint_names)
        segments, used = [], set()
        for joint in reversed(joints):
            kind = joint.get("type")
            origin = _origin_matrix(joint.find("origin"))
            if kind == "fixed":
                segments.append((origin, "fixed", None, -1))
                continue
            if kind not in ("revolute", "continuous", "prismatic"):
                raise ValueError(f"Unsupported URDF joint type {kind!r} on {joint.get('name')!r}")
            if joint.get("name") not in joint_names:
                raise ValueError(f"Movable joint {joint.get('name')!r} lies on the chain but is not planned")
            axis = np.asarray([float(v) for v in joint.find("axis").get("xyz").split()])
            index = joint_names.index(joint.get("name"))
            used.add(index)
            segments.append((origin, "prismatic" if kind == "prismatic" else "revolute",
                             axis / np.linalg.norm(axis), index))
        if used != set(range(len(joint_names))):
            missing = [name for index, name in enumerate(joint_names) if index not in used]
            raise ValueError(f"Planned joints are not on the chain to {tip_link!r}: {missing}")
        lower, upper = np.full(len(joint_names), -np.inf), np.full(len(joint_names), np.inf)
        for joint in joints:
            limit = joint.find("limit")
            if joint.get("name") in joint_names and joint.get("type") != "continuous" and limit is not None:
                index = joint_names.index(joint.get("name"))
                lower[index], upper[index] = float(limit.get("lower", -np.inf)), float(limit.get("upper", np.inf))
        return cls(segments, joint_names, lower, upper)

    def forward(self, q, *, jacobian: bool = False):
        """Tip pose; with ``jacobian`` also the 6xN geometric Jacobian (linear rows first)."""
        q = np.asarray(q, dtype=float)
        pose = np.eye(4)
        axes = []
        for origin, kind, axis, index in self.segments:
            pose = pose @ origin
            if kind == "fixed":
                continue
            world_axis = pose[:3, :3] @ axis
            axes.append((index, kind, world_axis, pose[:3, 3].copy()))
            motion = np.eye(4)
            if kind == "revolute":
                motion[:3, :3] = _axis_rotation(axis, q[index])
            else:
                motion[:3, 3] = axis * q[index]
            pose = pose @ motion
        if not jacobian:
            return pose
        result = np.zeros((6, len(self.joint_names)))
        for index, kind, world_axis, anchor in axes:
            if kind == "revolute":
                result[:3, index] = np.cross(world_axis, pose[:3, 3] - anchor)
                result[3:, index] = world_axis
            else:
                result[:3, index] = world_axis
        return pose, result

    def solve(self, target, seed, *, tolerance: float = 1e-9, iterations: int = 200) -> np.ndarray:
        """Damped least-squares IK from ``seed``; raises when the pose is not reached within limits."""
        target = np.asarray(target, dtype=float)
        q = np.clip(np.asarray(seed, dtype=float), self.lower, self.upper)

        def residual(q):
            pose, jacobian = self.forward(q, jacobian=True)
            error = np.r_[target[:3, 3] - pose[:3, 3], _rotation_vector(target[:3, :3] @ pose[:3, :3].T)]
            return error, jacobian

        error, jacobian = residual(q)
        damping = 1e-3
        for _ in range(iterations):
            if np.linalg.norm(error) < tolerance:
                return q
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), error)
            # Stay on the branch of the seed: no joint moves more than 0.5 rad or m per iteration.
            largest = np.abs(step).max()
            if largest > 0.5:
                step *= 0.5 / largest
            candidate = np.clip(q + step, self.lower, self.upper)
            candidate_error, candidate_jacobian = residual(candidate)
            if np.linalg.norm(candidate_error) < np.linalg.norm(error):
                q, error, jacobian = candidate, candidate_error, candidate_jacobian
                damping = max(damping * 0.3, 1e-12)
            else:
                damping = min(damping * 10.0, 1e3)
        if np.linalg.norm(error) < max(tolerance, 1e-6):
            return q
        raise WaypointPlanningError(f"IK did not reach the waypoint: residual {np.linalg.norm(error):.3e}")

    def solve_bounded(self, target, seed, ee_to_tcp, *, max_joint_delta, tolerance):
        """Fit a TCP pose inside a hard joint displacement bound for contact control."""
        from scipy.optimize import least_squares

        seed = np.asarray(seed, dtype=float)
        lower = np.maximum(self.lower, seed - max_joint_delta)
        upper = np.minimum(self.upper, seed + max_joint_delta)
        target_tcp = target @ ee_to_tcp

        def residual(q):
            tcp = self.forward(q) @ ee_to_tcp
            position = tcp[:3, 3] - target_tcp[:3, 3]
            rotation = _rotation_vector(target_tcp[:3, :3].T @ tcp[:3, :3])
            return np.r_[position, .2 * rotation, .0015 * (q - seed)]

        result = least_squares(residual, np.clip(seed, lower, upper), bounds=(lower, upper),
                               max_nfev=45, gtol=1e-9)
        position_error = np.linalg.norm(result.fun[:3])
        rotation_error = np.linalg.norm(result.fun[3:6]) / .2
        if position_error > tolerance[0] or rotation_error > tolerance[1]:
            raise WaypointPlanningError(f"Bounded IK residual {position_error:.4g} m, {rotation_error:.4g} rad")
        return result.x


def retime_joint_path(waypoints, max_velocity, max_acceleration, dt: float, *, hold: float = 0.0,
                      grid: int = 400) -> dict:
    """Time-optimal traversal of the cubic spline through ``waypoints`` under symmetric joint limits.

    Starts and ends at rest. The path-velocity profile is computed on a uniform
    grid by a backward pass (largest speed from which the path can still be
    finished) and a forward pass (largest admissible acceleration), the scheme
    of TOPP-RA. The result is sampled every ``dt``; the last sample is repeated
    for ``hold`` seconds.
    """
    from scipy.interpolate import CubicSpline

    waypoints = np.asarray(waypoints, dtype=float)
    if waypoints.ndim != 2 or len(waypoints) < 2:
        raise ValueError("A joint path needs at least two waypoints")
    count = waypoints.shape[1]
    velocity = np.broadcast_to(np.asarray(max_velocity, dtype=float), (count,))
    acceleration = np.broadcast_to(np.asarray(max_acceleration, dtype=float), (count,))
    if not (np.all(velocity > 0) and np.all(acceleration > 0) and dt > 0 and hold >= 0):
        raise ValueError("Velocity, acceleration and dt must be positive and hold non-negative")

    spline = CubicSpline(np.linspace(0.0, 1.0, len(waypoints)), waypoints, bc_type="not-a-knot")
    # Repeated measured targets can differ by a few microradians after IK.
    # Treat this below-resolution drift as a hold, avoiding an ill-conditioned
    # time-scaling problem whose requested duration is effectively zero.
    if np.abs(waypoints - waypoints[0]).max() < 1e-4:
        samples = max(1, int(np.ceil(hold / dt - 1e-9)))
        return {"status": "Success", "duration": 0.0, "position": np.repeat(waypoints[:1], samples, axis=0),
                "velocity": np.zeros((samples, count))}
    s = np.linspace(0.0, 1.0, grid + 1)
    delta = s[1] - s[0]
    first, second = spline(s, 1), spline(s, 2)

    with np.errstate(divide="ignore"):
        speed_limit = np.min(np.where(np.abs(first) > 1e-12, (velocity / np.abs(first)) ** 2, np.inf), axis=1)

    def limits(index):
        """Path acceleration bounds on the interval after ``index``, as lines in its starting squared speed.

        The joint acceleration ``q' u + q'' x`` is bounded at both ends of the interval. The path
        acceleration ``u`` is constant on it, so the squared speed at its end is ``x + 2 delta u``.
        Returns (offset, slope) arrays and the largest squared speed the joints at rest in ``q'`` allow.
        """
        a = np.r_[first[index], first[index + 1] + 2.0 * delta * second[index + 1]]
        c = np.r_[second[index], second[index + 1]]
        bound = np.r_[acceleration, acceleration]
        moving = np.abs(a) > 1e-12
        offset = bound[moving] / np.abs(a[moving])
        slope = -c[moving] / a[moving]
        with np.errstate(divide="ignore"):
            still = np.min(np.where(np.abs(c[~moving]) > 1e-12, bound[~moving] / np.abs(c[~moving]), np.inf),
                           initial=np.inf)
        return offset, slope, still

    def bounds(index, x):
        """Admissible path acceleration interval on the interval after ``index`` from squared speed ``x``.

        Also returns the steepest slope among the bound lines, the scale of their rounding error.
        """
        offset, slope, still = limits(index)
        steepest = np.abs(slope).max(initial=0.0)
        if x > still * (1.0 + 1e-12):
            return np.inf, -np.inf, steepest
        return (-offset + slope * x).max(initial=-np.inf), (offset + slope * x).min(initial=np.inf), steepest

    # Backward pass: largest squared speed at each grid point that can still reach rest at the end.
    # Every bound on the path acceleration u is linear in x, so "some lower bound exceeds some upper
    # bound" gives the largest admissible x in closed form.
    reachable = np.zeros(grid + 1)
    for index in range(grid - 1, -1, -1):
        offset, slope, still = limits(index)
        lower_offset, lower_slope = np.r_[-offset, 0.0], np.r_[slope, -0.5 / delta]
        upper_offset, upper_slope = np.r_[offset, reachable[index + 1] / (2.0 * delta)], np.r_[slope, -0.5 / delta]
        gap = upper_offset[None, :] - lower_offset[:, None]
        closing = lower_slope[:, None] - upper_slope[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = np.where(closing > 1e-15, gap / closing, np.inf)
        reachable[index] = max(0.0, min(speed_limit[index], still, crossing.min()))

    # Forward pass: accelerate as hard as the limits and the reachable set allow.
    x = np.zeros(grid + 1)
    u = np.zeros(grid)
    for index in range(grid):
        low, high, steepest = bounds(index, x[index])
        high = min(high, (reachable[index + 1] - x[index]) / (2.0 * delta))
        low = max(low, -x[index] / (2.0 * delta))
        # Along the boundary of the reachable set the interval shrinks to a point, and rounding in the
        # bound lines (amplified by their slope) may invert it slightly. Beyond that the path is infeasible.
        if high < low - 1e-9 * (1.0 + steepest):
            raise WaypointPlanningError("Joint path cannot be traversed within the velocity and acceleration limits")
        # The upper bound carries the reachable set; taking it keeps the next speed inside that set.
        u[index] = high
        x[index + 1] = min(max(0.0, x[index] + 2.0 * delta * u[index]), reachable[index + 1])
    speed = np.sqrt(x)
    if np.any(speed[:-1] + speed[1:] <= 0):
        raise WaypointPlanningError("Joint path retiming stalled at zero path speed")
    times = np.r_[0.0, np.cumsum(2.0 * delta / (speed[:-1] + speed[1:]))]
    duration = float(times[-1])

    samples = max(1, int(np.ceil((duration + hold) / dt - 1e-9)))
    sample_times = np.minimum(np.arange(samples) * dt, duration)
    interval = np.clip(np.searchsorted(times, sample_times, side="right") - 1, 0, grid - 1)
    elapsed = sample_times - times[interval]
    path = np.clip(s[interval] + speed[interval] * elapsed + 0.5 * u[interval] * elapsed ** 2, 0.0, 1.0)
    path_speed = np.where(sample_times < duration, speed[interval] + u[interval] * elapsed, 0.0)
    return {"status": "Success", "duration": duration, "position": spline(path),
            "velocity": spline(path, 1) * path_speed[:, None]}
