"""Read permitted fields from the current observation without submitting commands."""
from copy import deepcopy

import torch

from roboevolve.observation import ObservationAccessError

from roboevolve.plugin.plugin_manager import BaseTool, ExecutionSpec, ToolSpec
from plugin.common.batch import selected_env_ids


def gripper_joint_bounds(spec, qpos):
    """Calibrated [closed, open] device positions in gripper joint order."""
    names = spec["gripper_joints"]
    endpoints = spec.get("gripper_joint_positions")
    bounds = qpos.new_tensor([endpoints[name] for name in names] if endpoints
                             else [spec["gripper_scale"]] * len(names))
    if not names or bounds.shape != (len(names), 2):
        raise ValueError("Gripper endpoints require one [closed, open] pair per joint")
    if not endpoints:
        # Match the actuator's physical clamp; a negative calibration endpoint
        # need not be reachable. Per-joint endpoints may instead be signed.
        bounds[:, 0].clamp_(min=spec.get("gripper_min", 0.))
    if not torch.isfinite(bounds).all() or (bounds[:, 0] == bounds[:, 1]).any():
        raise ValueError("Gripper endpoints must be finite, distinct [closed, open] positions")
    return bounds


def gripper_opening(observation, robot, arm, *, env_ids=None):
    """Measured opening per finger as [env, joint], with 0 closed and 1 open.

    Unlike skill.open_gripper this reads state without issuing a command.
    Thresholds and success conditions belong to the caller. Values are not
    clamped, so overtravel remains visible to checks.
    """
    qpos = observation.read(f"robot/{robot}/qpos", env_ids=env_ids)
    description = observation.metadata["robots"][robot]
    spec = description["arms"][arm]
    names = spec["gripper_joints"]
    indices = [description["joint_names"].index(name) for name in names]
    bounds = gripper_joint_bounds(spec, qpos)
    return (qpos[:, indices] - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])


def joint_state(observation, actor, name, *, env_ids=None):
    """Return one named joint's position [env] and limits [env, 2]."""
    qpos = observation.read(f"actor/{actor}/qpos", env_ids=env_ids)
    limits = observation.read(f"actor/{actor}/qlimits", env_ids=env_ids)
    index = observation.metadata["actors"][actor]["joint_names"].index(name)
    return qpos[:, index], limits[:, index]


def touching(observation, sensor, *, env_ids=None):
    """Whether each env has a finite contact point; unoccupied slots are NaN."""
    points = observation.read(f"sensor/{sensor}/contact_pos_w", env_ids=env_ids)
    return torch.isfinite(points).all(-1).flatten(1).any(-1)


def env_field(key):
    """Reject explicitly non-env spatial fields at the public tools boundary."""
    parts = key.split("/")
    if (len(parts) == 5 and parts[0] == "actor" and parts[2] == "point" and parts[4] != "env"
            or len(parts) == 4 and parts[0] == "robot" and parts[2:] == ["origin", "env"]):
        raise ValueError(f"Tools expose env coordinates only: {key!r}")
    return key


class ReadObservation(BaseTool):
    def __init__(self):
        super().__init__(ToolSpec("perception.read", category="perception",
                                 execution=ExecutionSpec(access="observe"),
                                 positional_parameters=("key",)))

    def __call__(self, observation, args):
        unexpected = args.keys() - {"key", "env_ids"}
        if unexpected:
            raise TypeError(f"Unexpected perception.read arguments: {sorted(unexpected)}")
        key = args["key"]
        if not isinstance(key, str) or not key:
            raise TypeError("perception.read requires a nonempty field name")
        envs = selected_env_ids(args)
        return observation.read(env_field(key), env_ids=envs)



def robot_description(observation, robot, arm=None):
    """Resolve only static metadata; the final state read still enforces its allowlist."""
    robots = observation.metadata.get("robots", {})
    if robot not in robots:
        raise ObservationAccessError(f"No robot description for {robot!r}")
    descriptor = deepcopy(robots[robot])
    descriptor.update(world_id=observation.metadata["world_id"], dt=observation.metadata["control_dt"])
    if arm is not None:
        if arm not in descriptor["arms"]:
            raise ValueError(f"Unknown arm {arm!r} on robot {robot!r}")
        descriptor["arm"] = descriptor["arms"][arm]
    return descriptor


class DescribeRobot(BaseTool):
    def __init__(self):
        super().__init__(ToolSpec("perception.describe", category="perception",
                                 execution=ExecutionSpec(access="observe"),
                                 positional_parameters=("robot",)))

    def __call__(self, observation, args):
        unexpected = args.keys() - {"robot", "arm", "env_ids"}
        if unexpected:
            raise TypeError(f"Unexpected perception.describe arguments: {sorted(unexpected)}")
        # Robot descriptions are available only to sessions allowed its state.
        observation.read(f"robot/{args['robot']}/qpos", env_ids=selected_env_ids(args))
        return robot_description(observation, args["robot"], args.get("arm"))


class DescribeActor(BaseTool):
    """Expose the native joint order already carried by the Observation."""
    def __init__(self):
        super().__init__(ToolSpec("perception.describe_actor", category="perception",
                                 execution=ExecutionSpec(access="observe"),
                                 positional_parameters=("actor",)))

    def __call__(self, observation, args):
        unexpected = args.keys() - {"actor", "env_ids"}
        if unexpected:
            raise TypeError(f"Unexpected perception.describe_actor arguments: {sorted(unexpected)}")
        actor = args["actor"]
        observation.read(f"actor/{actor}/qpos", env_ids=selected_env_ids(args))
        descriptor = observation.metadata.get("actors", {}).get(actor)
        if descriptor is None:
            raise ObservationAccessError(f"No articulation description for {actor!r}")
        return deepcopy(descriptor)
