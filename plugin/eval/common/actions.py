"""Decode joint or Cartesian targets into one control step."""

from collections.abc import Mapping

import torch

from plugin.perception.read import gripper_joint_bounds, robot_description
from plugin.tool.planner.common.frames import ee_to_tcp
from plugin.tool.planner.common.results import PlanningFailure
from roboevolve.interface import ActionCommand, ActionType, ControlGroup
from roboevolve.utils.pose import Pose


class ActionDecoder:
    def __init__(self, manager, robot, bindings, *, binary_gripper=False):
        if type(binary_gripper) is not bool:
            raise TypeError("binary_gripper must be a boolean")
        self.binary_gripper = binary_gripper
        self.manager, self.robot, self.bindings = manager, robot, dict(bindings)
        if not self.bindings:
            raise ValueError("Evaluation requires explicit action bindings")
        self.mobile = "chassis_velocity" in self.bindings
        for key, spec in self.bindings.items():
            if key == "chassis_velocity" and spec["type"] == "twist":
                continue
            if set(spec) - {
                "type",
                "group",
                "joints",
                "arm",
                "frame",
                "scale",
                "offset",
                "indices",
                "differential_urdf",
            }:
                raise ValueError("Unknown eval action binding options")
            if spec.get("type") not in ("qpos", "tcp_pose", "ee_pose"):
                raise ValueError("Action type must be qpos, tcp_pose or ee_pose")
            if spec["type"] == "qpos" and bool(spec.get("joints")) == bool(spec.get("group")):
                raise ValueError("qpos binding requires either ordered joint names or one control group")
            if spec["type"] != "qpos" and (not spec.get("group") or not spec.get("arm")):
                raise ValueError("Pose bindings require an explicit arm and planner control group")
            if "differential_urdf" in spec and spec["type"] != "ee_pose":
                raise ValueError("Differential IK requires an ee_pose binding")
            if "indices" in spec and (
                spec["type"] != "qpos"
                or not isinstance(spec["indices"], (list, tuple))
                or not spec["indices"]
                or any(type(i) is not int or i < 0 for i in spec["indices"])
            ):
                raise ValueError("indices requires nonnegative input columns for a qpos binding")
            if spec.get("frame", "env") not in ("env", "base"):
                raise ValueError("Pose frame must be env or base")

    def decode(self, observation, envs, actions, *, bindings_by_env=None):
        if len(actions) != len(envs):
            raise ValueError("Action rows must align with selected envs")
        description = robot_description(observation, self.robot)
        qpos = observation.read(f"robot/{self.robot}/qpos", env_ids=envs)
        values = qpos.unsqueeze(0).clone()
        mask = torch.zeros_like(values, dtype=torch.bool)
        names = tuple(description["joint_names"])
        groups = {g["name"]: g for g in description["control_groups"]}
        if self.mobile:
            twist = qpos.new_zeros((1, len(envs), 2))
            limits = qpos.new_tensor(self.bindings["chassis_velocity"]["limits"])
        invalid = {}
        for row, (env, action) in enumerate(zip(envs, actions, strict=True)):
            if action is None:  # Masked joint slots must still contain finite data.
                values[0, row].nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                continue
            bindings = bindings_by_env.get(env, self.bindings) if bindings_by_env else self.bindings
            if not isinstance(action, Mapping) or set(action) != set(bindings):
                raise ValueError("Policy action keys must exactly match configured bindings")
            for key, spec in bindings.items():
                target = torch.tensor(action[key], device=qpos.device, dtype=qpos.dtype)
                if target.ndim != 1:
                    raise ValueError(f"{key}: expected a one-dimensional policy action")
                if not torch.isfinite(target).all():
                    invalid[env] = key
                    break
                if spec["type"] == "twist":
                    if target.shape != (2,):
                        raise ValueError("Expected forward speed and yaw rate")
                    twist[0, row] = target.clamp(-limits, limits)
                    continue
                if spec["type"] == "qpos":
                    if "indices" in spec:
                        target = target[spec["indices"]]
                    indices = [
                        names.index(n)
                        for n in (spec["joints"] if "joints" in spec else groups[spec["group"]]["joint_names"])
                    ]
                    if len(set(indices)) != len(indices) or target.shape != (len(indices),):
                        raise ValueError(f"{key}: joint target dimensions/order mismatch")
                    goal = target * spec.get("scale", 1.0) + spec.get("offset", 0.0)
                else:
                    if target.shape != (7,) or target[3:].norm() < 1e-8:
                        raise ValueError(f"{key}: expected xyz + nonzero wxyz quaternion")
                    indices, goal = self._pose_target(
                        observation, env, qpos[row : row + 1], description, groups[spec["group"]], spec, target
                    )
                if mask[0, row, indices].any():
                    raise ValueError("Evaluation action bindings overlap in their controlled joints")
                if goal.shape != (len(indices),):
                    raise ValueError("Decoded joint targets must match configured joints")
                if not torch.isfinite(goal).all():
                    invalid[env] = key
                    break
                values[0, row, indices] = goal
                mask[0, row, indices] = True
            if env in invalid:
                # Discard the entire row, including any already decoded arm.
                if self.mobile:
                    twist[0, row] = 0
                mask[0, row] = False
                values[0, row] = qpos[row]
        if self.binary_gripper:
            for arm in description["arms"].values():
                if not arm.get("gripper_joints"):
                    continue
                fingers = [names.index(name) for name in arm["gripper_joints"]]
                closed, opened = gripper_joint_bounds(arm, qpos).unbind(dim=1)
                target = values[0, :, fingers]
                opening = (target - closed) / (opened - closed)
                binary = torch.where(opening > 0.5, opened, closed)
                values[0, :, fingers] = torch.where(mask[0, :, fingers], binary, target)
        metadata = {"dt": description["dt"], "evaluation": True}
        if invalid:
            metadata["nonfinite_actions"] = invalid
        streams = {"joint": ControlGroup(values, mask)}
        if self.mobile:
            # A zero twist stops finished rows even when their previous target was nonzero.
            streams["chassis"] = ControlGroup(twist, action_type=ActionType.TWIST)
        return ActionCommand(description["world_id"], envs, self.robot, groups=streams, metadata=metadata)

    def _pose_target(self, observation, env, qpos, description, group, spec, target):
        names = tuple(description["joint_names"])
        arm = description["arms"][spec["arm"]]
        if (
            group["tool_frame"] != arm["ee_link"]
            or len(group.get("options", {}).get("tool_frames", (arm["ee_link"],))) != 1
        ):
            raise ValueError("Each eval pose binding requires a single matching EE control group")
        pose = Pose(target[[0, 1, 2, 4, 5, 6, 3]])  # Policy wxyz to simulator xyzw.
        if spec.get("frame", "env") == "base":
            base = Pose(observation.read(f"robot/{self.robot}/link/{arm['base_link']}/pose", env_ids=(env,)))
            pose = Pose.from_matrix(base.to_transformation_matrix() @ pose.to_transformation_matrix())
        if "differential_urdf" in spec:
            from .differential import chain, increment

            order = tuple(group["joint_names"])
            indices = [names.index(n) for n in order]
            current = observation.read(f"robot/{self.robot}/link/{arm['ee_link']}/pose", env_ids=(env,))[0]
            spec_chain = chain(spec["differential_urdf"], order, arm["ee_link"])
            desired = pose[:].reshape(-1).detach().cpu().numpy()
            goal = qpos.new_tensor(
                increment(
                    qpos[0, indices].detach().cpu().numpy(), current.detach().cpu().numpy(), desired, spec_chain
                )
            )
        else:
            if spec["type"] == "ee_pose":
                pose = ee_to_tcp(pose, arm)
            result = self.manager.invoke(
                "planner.plan",
                {
                    "world": description["world_id"],
                    "robot_name": self.robot,
                    "env_ids": (env,),
                    "qpos": qpos,
                    "qpos_joint_names": names,
                    "target_frame": pose[:],
                    "groups": (spec["group"],),
                    "dt": description["dt"],
                    "ik_only": True,
                },
                observation,
            ).results[0]
            if isinstance(result, PlanningFailure):
                raise RuntimeError(f"Policy IK failed: {result.failures}")
            indices = [names.index(n) for n in group["joint_names"]]
            goal = result.group("joint").values[-1, 0, indices]
        return indices, goal
