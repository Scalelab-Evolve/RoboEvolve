"""Shared planning results and trajectory conversion to core actions."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import torch

from roboevolve.interface.action import ActionCommand, ActionType, ControlGroup
from roboevolve.runtime.session import PlanningFrame, PlanningFailure, PlanningSuspended
from plugin.tool.planner.curobo_planner.protocol import Trajectory

@dataclass(frozen=True)
class JointPlanResult:
    world: str
    envs: tuple[int, ...]
    robot_name: str
    joint_names: tuple[str, ...]
    qpos: Any
    dt: float
    # One JSON-compatible trajectory per (selected env, robot control group).
    trajectories: Mapping[tuple[int, str], Mapping[str, Any]]
    group_joints: Mapping[str, tuple[str, ...]]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchPlanResult:
    """Ordered independent plans, including failures; never an executable batch.

    Planner backends return JointPlanResult entries. The planner converts successful entries
    to ActionCommand, leaving selection and composition to the requesting skill.
    """

    results: tuple[Any, ...]


def convert_result(result: Any) -> Any:
    if isinstance(result, BatchPlanResult):
        return BatchPlanResult(tuple(convert_result(item) for item in result.results))
    return build_action(result) if isinstance(result, JointPlanResult) else result

def build_action(result: Any) -> Any:
    """Join independent robot control streams at the core command boundary."""
    qpos = result.qpos
    if not isinstance(qpos, torch.Tensor) or tuple(qpos.shape) != (len(result.envs), len(result.joint_names)):
        raise ValueError("planner result qpos must have shape [selected envs, robot joints]")
    if not result.trajectories:
        raise ValueError("planner result has no trajectories")
    plans = {key: Trajectory.from_dict(value) for key, value in result.trajectories.items()}
    horizon = max(len(plan.positions) for plan in plans.values())
    values = qpos.unsqueeze(0).expand(horizon, -1, -1).clone()
    mask = torch.zeros_like(values, dtype=torch.bool)
    joint_index = {name: i for i, name in enumerate(result.joint_names)}
    durations: dict[str, dict[str, int]] = {}
    for (env_id, group), plan in plans.items():
        if not math.isclose(plan.dt, result.dt, rel_tol=1e-7):
            raise ValueError("planner trajectory dt differs from requested dt")
        if tuple(plan.joint_names) != tuple(result.group_joints[group]):
            raise ValueError(f"planner joint order differs from control group {group!r}")
        env_index = result.envs.index(env_id)
        indices = [joint_index[name] for name in plan.joint_names]
        if mask[:, env_index, indices].any():
            raise ValueError("requested control groups overlap in their joints")
        position = torch.tensor(plan.positions, device=qpos.device, dtype=qpos.dtype)
        if not torch.allclose(position[0], qpos[env_index, indices], atol=1e-4, rtol=1e-4):
            raise ValueError("planner trajectory does not start at requested qpos")
        length = len(position)
        values[:length, env_index, indices] = position
        values[length:, env_index, indices] = position[-1]
        mask[:, env_index, indices] = True
        durations.setdefault(str(env_id), {})[group] = length
    return ActionCommand(
        world=result.world, envs=result.envs, robot_name=result.robot_name,
        groups={"joint": ControlGroup(values, mask, ActionType.QPOS)},
        metadata={"planner": "curobo_planner",
                  "dt": result.dt,
                  "joint_names": result.joint_names, "group_durations": durations,
                  "planning_mode": "independent_control_groups", **result.metadata},
    )

