"""CPU planner backend for the shared JSON planner service."""

import math
from itertools import batched, islice
from pathlib import Path

import numpy as np
from pink.exceptions import PinkError
from qpsolvers.exceptions import QPError

from plugin.tool.planner.curobo_planner.backend import _fail, _load_yaml
from plugin.tool.planner.curobo_planner.protocol import PlanResponse, Trajectory

from .collision import CollisionChecker
from .kinematics import Kinematics, transform


class PinkBackend:
    def __init__(self, config):
        path = config["planner_config"]
        raw = _load_yaml(path) if isinstance(path, (str, Path)) else path
        kin = raw.get("robot_cfg", raw)["kinematics"]
        options = self.options = config.get("options") or {}
        self.dt = float(config.get("interpolation_dt", options.get("dt", 0.01)))
        self.joint_names = tuple(config["joint_names"])
        self.tool_frames = tuple(
            config.get("tool_frames")
            or options.get("tool_frames")
            or ([config["tool_frame"]] if config.get("tool_frame") else kin.get("tool_frames"))
            or [kin["ee_link"]]
        )
        self.robot = Kinematics(
            kin, self.joint_names, self.tool_frames, options, raw.get("planner", {}).get("posture_cost", {})
        )
        self.collision = CollisionChecker(
            self.robot, kin, options, raw.get("planner", {}).get("collision_workspace_radius")
        )
        self.batch_size = int(options.get("batch_size", options.get("ik_batch_size", 4)))
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.closed = False

    def close(self):
        self.closed = True
        self.collision.update(None)

    def plan(self, request):
        return self.plan_batch((request,))[0]

    def plan_batch(self, requests):
        if not requests:
            raise ValueError("planning batch cannot be empty")
        first = requests[0]
        for req in requests:
            if (req.group, req.dt, req.max_attempts, req.world) != (
                first.group,
                first.dt,
                first.max_attempts,
                first.world,
            ):
                raise ValueError("batch must share group, dt, attempts and collision world")
            if bool(req.metadata.get("ik_only")) != bool(first.metadata.get("ik_only")):
                raise ValueError("Do not mix IK-only and motion planning requests")
            if ("cartesian_path" in req.metadata) != ("cartesian_path" in first.metadata) or (
                "cartesian_path" in req.metadata and req.metadata.get("ik_only")
            ):
                raise ValueError("Do not mix Cartesian paths and endpoint/IK-only requests")
        if self.closed:
            return tuple(_fail("closed", "planner backend is closed") for _ in requests)
        if not math.isclose(first.dt, self.dt, rel_tol=1e-7, abs_tol=1e-9):
            return tuple(_fail("dt_mismatch", "request dt differs from planner dt") for _ in requests)
        self.collision.update(None if self.options.get("disable_collision_world") else first.world)
        responses = []
        for chunk in batched(requests, self.batch_size):
            for req in chunk:
                try:
                    responses.append(self._plan(req, len(chunk)))
                except (KeyError, ValueError, TypeError, RuntimeError, PinkError, QPError) as exc:
                    responses.append(_fail("backend_error", str(exc), backend="pink", exception=type(exc).__name__))
        return tuple(responses)

    def targets(self, targets):
        return [
            self.robot.base * transform(targets[name].position, targets[name].quaternion)
            for name in self.tool_frames
        ]

    def _plan(self, request, batch_size):
        robot = self.robot
        names = request.qpos_joint_names or self.joint_names
        values = dict(zip(names, request.qpos))
        if len(names) != len(request.qpos) or not set(self.joint_names).issubset(values):
            return _fail("invalid_qpos", "qpos does not cover planner joints")
        start = np.array([values[name] for name in self.joint_names])[robot.order]
        if np.any(start < robot.lower - 1e-6) or np.any(start > robot.upper + 1e-6):
            return _fail("invalid_qpos", "Start violates joint limits")
        start = np.clip(start, robot.lower, robot.upper)
        ik = request.metadata.get("ik_only")
        path = "cartesian_path" in request.metadata
        attempts = int(self.options.get("max_attempts", request.max_attempts))
        if attempts < 1:
            raise ValueError("max_attempts must be positive")
        diagnostics = {
            "backend": "pink",
            "batch_size": batch_size,
            "tool_frames": list(self.tool_frames),
            "attempt_limit": attempts,
            "planning_stage": "ik_only" if ik else ("pink_waypoints" if path else "pink_pose"),
        }
        goals = self.targets(request.targets(self.tool_frames)) if request.target_joints is None else None
        rng = np.random.default_rng(self.options.get("seed", 0))
        if ik:
            candidates = self.solutions(start, goals, (0.005, 0.035), start, attempts, rng)
            # Match the number of returned IK seeds requested by the arm profile.
            # A failed seed consumes an attempt but never fills a candidate slot.
            count = int(self.options.get("num_trajopt_seeds", attempts))
            if count < 1:
                raise ValueError("num_trajopt_seeds must be positive")
            goal = min(islice(candidates, count), key=lambda q: np.sum((q - start) ** 2), default=None)
            if goal is None:
                return _fail("ik_failed", "No collision-free Pink IK solution", phase="ik", **diagnostics)
            return self.success(np.stack([start, goal]), None, diagnostics)
        from .motion import plan_motion

        return plan_motion(self, request, start, goals, attempts, rng, diagnostics)

    def solutions(self, seed, goals, tolerance, start, attempts, rng, *, path=False):
        robot = self.robot
        for i in range(attempts):
            guess = (
                seed
                if not i
                else np.clip(seed + rng.normal(0.0, min(0.5 * i, 2.0), seed.shape), robot.lower, robot.upper)
            )
            q = robot.solve(guess, goals, tolerance, start, path=path)
            if q is not None and self.collision.valid(q):
                yield q

    def success(self, positions, velocities, diagnostics):
        def rows(data):
            return tuple(map(tuple, data[:, self.robot.output].tolist()))

        trajectory = Trajectory(
            self.joint_names, rows(positions), None if velocities is None else rows(velocities), self.dt
        )
        return PlanResponse(
            True, "success", trajectory, diagnostics={**diagnostics, "trajectory_length": len(positions)}
        )
