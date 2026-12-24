"""Collision-checked joint search, Cartesian tracking and fixed-dt timing."""

import itertools
import math
from dataclasses import replace

import numpy as np
import pinocchio as pin
from scipy.interpolate import CubicSpline

from plugin.tool.planner.curobo_planner.backend import _fail

from .kinematics import errors


def _edge(valid, a, b):
    count = max(1, math.ceil(np.max(np.abs(b - a)) / 0.025))
    return all(valid(q) for q in np.linspace(a, b, count + 1)[1:])


def _connect(planner, start, goal, rng):
    """Bidirectional RRT-Connect, with direct edges and deterministic shortcuts."""
    valid = planner.collision.valid
    if _edge(valid, start, goal):
        return [start, goal]
    robot = planner.robot
    lower = np.maximum(robot.lower, np.minimum(start, goal) - np.pi)
    upper = np.minimum(robot.upper, np.maximum(start, goal) + np.pi)
    trees = [([start], [-1]), ([goal], [-1])]

    def grow(tree, target, connect):
        nodes, parents = tree
        index = int(np.argmin(np.linalg.norm(np.asarray(nodes) - target, axis=1)))
        while True:
            source = nodes[index]
            direction = target - source
            distance = np.linalg.norm(direction)
            candidate = target if distance <= 0.35 else source + direction * (0.35 / distance)
            if not _edge(valid, source, candidate):
                return None
            nodes.append(candidate)
            parents.append(index)
            index = len(nodes) - 1
            if not connect or distance <= 0.35:
                return candidate

    def branch(tree):
        nodes, parents = tree
        index, path = len(nodes) - 1, []
        while index != -1:
            path.append(nodes[index])
            index = parents[index]
        return path

    for iteration in range(int(planner.options.get("rrt_iterations", 150))):
        side = iteration % 2
        target = grow(trees[side], rng.uniform(lower, upper), False)
        if target is None or grow(trees[1 - side], target, True) is None:
            continue
        nodes = branch(trees[0])[::-1] + branch(trees[1])[1:]
        result = [start]
        index = 0
        while index < len(nodes) - 1:
            index = next(i for i in range(len(nodes) - 1, index, -1) if _edge(valid, result[-1], nodes[i]))
            result.append(nodes[index])
        return result
    return None


def _limits(native, requested, order):
    if requested is None:
        return native
    value = np.broadcast_to(np.asarray(requested, dtype=float), native.shape)[order]
    if not np.all(np.isfinite(value) & (value > 0)):
        raise ValueError("Path limits must be finite and positive")
    return np.minimum(value, native)


def _sample(knots, velocity, acceleration, jerk, dt):
    """Quintic progress, with zero endpoint velocity and acceleration.

    Rescale the whole interval until both sampled derivatives and executed
    finite differences (including the transition to rest) obey all limits.
    """
    spline = CubicSpline(np.linspace(0.0, 1.0, len(knots)), knots)
    distance = np.sum(np.abs(np.diff(knots, axis=0)), axis=0)
    duration = max(np.max(1.875 * distance / velocity), np.max(np.sqrt(6 * distance / acceleration)))
    steps = max(2, math.ceil(duration / dt))
    while True:
        if steps > 1_000_000:
            raise ValueError("Requested timing exceeds one million samples per segment")
        t = np.linspace(0.0, 1.0, steps + 1)
        u = t**3 * (10 + t * (-15 + 6 * t))
        rate = 30 * t**2 * (1 - t) ** 2 / (steps * dt)
        q = spline(u)
        v = spline(u, 1) * rate[:, None]
        diff = np.diff(q, axis=0) / dt
        a = np.diff(diff, axis=0, prepend=v[:1], append=v[-1:]) / dt
        j = np.diff(a, axis=0, prepend=v[:1], append=v[-1:]) / dt
        scale = max(
            np.cbrt(np.max(np.abs(j) / jerk)),
            np.max(np.abs(v) / velocity),
            np.max(np.abs(diff) / velocity),
            np.sqrt(np.max(np.abs(a) / acceleration)),
            np.sqrt(np.max(np.abs(np.diff(v, axis=0)) / (dt * acceleration))),
        )
        if scale <= 1.0 + 1e-9:
            return q, v, u
        steps = math.ceil(steps * scale * 1.01)


def _interpolate(origins, goals, u):
    return [
        pin.SE3(
            a.rotation @ pin.exp3(u * pin.log3(a.rotation.T @ b.rotation)),
            (1 - u) * a.translation + u * b.translation,
        )
        for a, b in zip(origins, goals, strict=True)
    ]


def _track(planner, start, current, goals, final, metadata, limits, attempts, rng):
    """Refine Cartesian knots until every execution sample tracks its reference."""
    robot = planner.robot
    origins = robot.forward(current)
    path_tol = np.asarray(metadata.get("path_tolerance", (0.002, 0.035)))
    end_tol = np.asarray(metadata.get("final_tolerance", (0.002, 0.035))) if final else path_tol
    if any(t.shape != (2,) or not np.all(np.isfinite(t) & (t > 0)) for t in (path_tol, end_tol)):
        raise ValueError("Path tolerances must be positive")
    for count in (1, 2, 4, 8, 16, 32, 64):
        knots = [current]
        for index in range(1, count + 1):
            target = _interpolate(origins, goals, index / count)
            tolerance = end_tol if index == count else path_tol
            q = next(planner.solutions(knots[-1], target, tolerance, start, attempts, rng, path=True), None)
            if q is None:
                return None
            knots.append(q)
        positions, velocities, progress = _sample(knots, *limits, planner.dt)
        for i, (q, u) in enumerate(zip(positions, progress)):
            reference = _interpolate(origins, goals, u)
            tolerance = end_tol if i == len(positions) - 1 else path_tol
            if np.any(errors(robot.forward(q), reference) > tolerance):
                break
            if i and not _edge(planner.collision.valid, positions[i - 1], q):
                break
        else:
            return positions, velocities
    return None


def plan_motion(planner, request, start, goals, attempts, rng, diagnostics):
    metadata, robot = request.metadata, planner.robot
    limits = (
        _limits(robot.velocity, metadata.get("max_velocity"), robot.order),
        _limits(robot.acceleration, metadata.get("max_acceleration"), robot.order),
        robot.jerk,
    )
    if not math.isfinite(metadata.get("hold", 0.0)) or metadata.get("hold", 0.0) < 0:
        raise ValueError("Path hold must be finite and nonnegative")
    if not planner.collision.valid(start):
        return _fail("no_solution", "Start is in collision", **diagnostics)
    if "cartesian_path" not in metadata:
        found = False
        if request.target_joints is not None:
            diagnostics["planning_stage"] = "pink_cspace"
            goal = np.asarray(request.target_joints)[robot.order]
            if np.any(goal < robot.lower) or np.any(goal > robot.upper) or not planner.collision.valid(goal):
                return _fail("no_solution", "Invalid joint goal or goal in collision", **diagnostics)
            candidates = (goal,)
        else:
            candidates = planner.solutions(start, goals, (0.002, 0.035), start, attempts, rng)
        for goal in candidates:
            found = True
            nodes = _connect(planner, start, goal, rng)
            if nodes is not None:
                segments = [_sample([a, b], *limits, planner.dt)[:2] for a, b in itertools.pairwise(nodes)]
                if all(planner.collision.valid(q) for positions, _ in segments for q in positions):
                    return _join(planner, segments, 0.0, diagnostics)
        return _fail("no_solution" if found else "ik_failed", "No collision-free path to goal", **diagnostics)

    path = metadata["cartesian_path"]
    if not 1 <= len(path) <= 256:
        raise ValueError("Cartesian paths require 1..256 poses")
    budget = metadata.get("max_skipped_waypoints", 0)
    skipped = []
    diagnostics.update(path_waypoints=len(path), skipped_waypoints=skipped)
    stages = list(enumerate(path))
    while True:
        segments = []
        current = start
        for stage, pose in stages:
            final = stage == len(path) - 1
            targets = replace(request, target_frame=pose).targets(planner.tool_frames)
            result = _track(
                planner, start, current, planner.targets(targets), final, metadata, limits, attempts, rng
            )
            failure = None
            if result is None:
                failure = _fail(
                    "ik_failed" if final else "no_solution",
                    "Cartesian tracking failed",
                    path_stage=stage,
                    **diagnostics,
                )
            elif metadata.get("max_joint_excursion") is not None:
                positions = result[0]
                excursion = float(np.max(np.abs(positions - current)))
                travel = float(np.max(np.sum(np.abs(np.diff(positions, axis=0)), axis=0)))
                if excursion > metadata["max_joint_excursion"] or travel > metadata["max_joint_travel"]:
                    failure = _fail(
                        "nonlocal_contact_motion",
                        "Path exceeds local joint limits",
                        path_stage=stage,
                        max_joint_excursion=excursion,
                        max_joint_travel=travel,
                        excursion_limit=metadata["max_joint_excursion"],
                        travel_limit=metadata["max_joint_travel"],
                        **diagnostics,
                    )
            if failure is not None:
                if final or (budget != -1 and len(skipped) >= budget):
                    return failure
                skipped.append(stage)
                stages.remove((stage, pose))
                break
            segments.append(result)
            current = result[0][-1]
        else:
            return _join(planner, segments, metadata.get("hold", 0.0), diagnostics)


def _join(planner, segments, hold, diagnostics):
    positions, velocities = [
        np.concatenate([part[int(i > 0) :] for i, part in enumerate(parts)]) for parts in zip(*segments)
    ]
    if hold:
        count = math.ceil(hold / planner.dt)
        positions = np.concatenate((positions, np.repeat(positions[-1:], count, axis=0)))
        velocities = np.concatenate((velocities, np.zeros((count, positions.shape[1]))))
    return planner.success(positions, velocities, diagnostics)
