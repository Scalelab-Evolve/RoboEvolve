"""Automatic cloth attachments for policy evaluation."""

import torch

from plugin.perception.read import gripper_joint_bounds, robot_description
from roboevolve.interface import (
    AttachParticles,
    ReleaseParticles,
)
from roboevolve.utils.pose import Pose


class EvalParticleAttachment:
    """Create and release cloth attachments from policy gripper commands."""

    def __init__(self, config, *, robot):
        self.actor = config["actor"]
        self.robot = robot
        self.close_threshold = config["close_threshold"]
        self.open_threshold = config["open_threshold"]
        self.capture_radius = config["capture_radius"]
        self._active = set()

    def reset(self, envs):
        """Forget attachment state after the selected environments are reset."""

        selected = set(int(env) for env in envs)
        self._active = {key for key in self._active if key[0] not in selected}

    def __call__(self, command, observation):
        """Yield attachment changes for the current control step."""

        joints = command.group("joint")
        description = robot_description(observation, self.robot)
        names = tuple(description["joint_names"])
        qpos = observation.read(f"robot/{self.robot}/qpos", env_ids=command.envs)
        particles = None
        for row, env in enumerate(command.envs):
            if joints.mask is not None and not joints.mask[0, row].any():
                continue
            for arm_name, arm in description["arms"].items():
                finger_names = tuple(arm.get("gripper_joints", ()))
                if not finger_names:
                    continue
                indices = [names.index(name) for name in finger_names]
                target = joints.values[0, row, indices]
                if joints.mask is not None:
                    target = torch.where(
                        joints.mask[0, row, indices],
                        target,
                        qpos[row, indices],
                    )
                closed, opened = gripper_joint_bounds(arm, qpos).unbind(dim=1)
                opening = (target - closed) / (opened - closed)
                key = (int(env), arm_name)
                # Enter the closed state only in the inner band, but retain it
                # until the gripper leaves the wider release band.
                if key in self._active:
                    if not bool((opening <= self.close_threshold).all()):
                        yield ReleaseParticles(self.actor, name=f"{self.robot}/{arm_name}", env_ids=(env,))
                        self._active.remove(key)
                    continue
                if not bool((opening <= self.open_threshold).all()):
                    continue

                if particles is None:
                    particles = observation.read(f"actor/{self.actor}/particles/env", env_ids=command.envs)
                center, ids = self._candidates(particles[row], observation, env, arm, arm_name)
                if ids:
                    yield AttachParticles(
                        self.actor,
                        name=f"{self.robot}/{arm_name}",
                        parent=self.robot,
                        parent_link=arm["ee_link"],
                        particle_ids=ids,
                        center=center,
                        radius=self.capture_radius,
                        env_ids=(env,),
                    )
                    self._active.add(key)

    def _candidates(self, particles, observation, env, arm, arm_name):
        calibration = arm.get("fingertip2ee")
        if calibration is None:
            raise ValueError(f"eval attachment requires fingertip2ee for {arm_name!r}")
        link = observation.read(
            f"robot/{self.robot}/link/{arm['ee_link']}/pose",
            env_ids=(env,),
        )[0]
        pose = Pose(link)
        center_tensor = torch.linalg.inv(pose.q.new_tensor(calibration))[:3, 3]
        tip = pose.to_transformation_matrix()[0, :3, 3] + pose.R[0] @ center_tensor
        distances = torch.linalg.vector_norm(particles - tip, dim=-1)
        ids = torch.nonzero(distances <= self.capture_radius).flatten().tolist()
        return center_tensor.tolist(), tuple(int(index) for index in ids)
