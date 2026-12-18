"""Batched particle state, kinematic attachments and selective rest-state reset."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from math import ceil

import torch

from roboevolve.engine.contracts import SceneFrame, SceneLayout
from roboevolve.utils.pose import Pose, quaternion_slerp


def transform_points(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


class ParticleSolver(Protocol):
    positions: torch.Tensor
    velocities: torch.Tensor

    def step(self, dt: float, collider_poses: torch.Tensor, pins: list[tuple[torch.Tensor, torch.Tensor]]) -> None: ...
    def reset(self, positions: torch.Tensor) -> None: ...
    def set_pins(self, indices: torch.Tensor) -> None: ...
    def close(self) -> None: ...


@dataclass
class Attachment:
    particle_ids: torch.Tensor
    local_points: torch.Tensor
    parent_pose: Callable[[], torch.Tensor]
    previous_targets: torch.Tensor


class ParticleSystem:
    """Each native solver owns one env; public observations retain an env axis.

    Solvers implement positions/velocities, step(dt, collider_poses, pins),
    reset(positions), set_pins(indices), and close(). Collider and attachment
    callbacks return env-local matrices from the primary solver's live state.
    """

    def __init__(self, solvers, *, geometry_ids, origins, collider_poses, max_dt=1/240, reset_positions=None):
        self.solvers = tuple(solvers)
        self.geometry_ids = tuple(geometry_ids)
        self.origins = origins
        self.collider_poses = collider_poses
        self.max_dt = max_dt
        self.reset_positions = reset_positions
        self.positions = torch.stack([solver.positions for solver in solvers])
        self.velocities = torch.stack([solver.velocities for solver in solvers])
        self.rest_positions = self.positions.clone()
        self.rest_velocities = torch.zeros_like(self.velocities)
        self._committed_envs = set()
        self.attachments = [{} for _ in solvers]
        self.revision = 0
        self.previous_colliders = collider_poses().clone()

    def refresh(self):
        for row, solver in enumerate(self.solvers):
            self.positions[row].copy_(solver.positions)
            self.velocities[row].copy_(solver.velocities)
        self.revision += 1

    def step(self, dt):
        colliders = self.collider_poses()
        start, end = Pose.from_matrix(self.previous_colliders), Pose.from_matrix(colliders)
        targets = [{name: transform_points(item.local_points, item.parent_pose()[env])
                    for name, item in attachments.items()}
                   for env, attachments in enumerate(self.attachments)]
        substeps = ceil(dt / self.max_dt)
        for substep in range(substeps):
            alpha = (substep + 1) / substeps
            poses = Pose(torch.cat((torch.lerp(start.p, end.p, alpha),
                                    quaternion_slerp(start.q, end.q, alpha)), dim=-1)).to_transformation_matrix()
            for env, solver in enumerate(self.solvers):
                pins = [(item.particle_ids,
                         torch.lerp(item.previous_targets, targets[env][name], alpha))
                        for name, item in self.attachments[env].items()]
                solver.step(dt/substeps, poses[env], pins)
        self.previous_colliders.copy_(colliders)
        for env, attachments in enumerate(self.attachments):
            for name, item in attachments.items():
                item.previous_targets = targets[env][name]
        self.refresh()

    def attach(self, name, *, env_ids, particle_ids, parent_pose, center, radius):
        """Select nearby candidates once; attaching never teleports distant cloth."""
        poses = parent_pose()
        for env in env_ids:
            if name in self.attachments[env]:
                raise ValueError(f'Attachment {name!r} already exists in env {env}')
            points = self.positions[env, particle_ids]
            local = (points-poses[env, :3, 3]) @ poses[env, :3, :3]
            selected = torch.linalg.vector_norm(local-center, dim=-1) <= radius
            ids = particle_ids[selected]
            occupied = [item.particle_ids for item in self.attachments[env].values()]
            if occupied and torch.isin(ids, torch.cat(occupied)).any():
                raise ValueError('Particles cannot belong to two gripper attachments')
            self.attachments[env][name] = Attachment(ids, local[selected], parent_pose, points[selected].clone())
            self._set_pins(env)

    def release(self, name, env_ids):
        for env in env_ids:
            self.attachments[env].pop(name)
            self._set_pins(env)

    def _set_pins(self, env):
        groups = [item.particle_ids for item in self.attachments[env].values()]
        indices = torch.cat(groups) if groups else torch.empty(0, dtype=torch.long, device=self.positions.device)
        self.solvers[env].set_pins(indices)

    def reset(self, env_ids=None):
        ids = range(len(self.solvers)) if env_ids is None else env_ids
        colliders = self.collider_poses()
        rest = self.rest_positions if self.reset_positions is None else self.reset_positions()
        for env in ids:
            env = int(env)
            positions = self.rest_positions[env] if env in self._committed_envs else rest[env]
            if self.attachments[env]:
                self.attachments[env].clear()
                self._set_pins(env)
            self.solvers[env].reset(positions)
            self.solvers[env].velocities.copy_(self.rest_velocities[env])
            self.previous_colliders[env].copy_(colliders[env])
        self.refresh()

    def place(self, points, env_ids):
        colliders = self.collider_poses()
        for row, env in enumerate(env_ids):
            env = int(env)
            self.attachments[env].clear()
            self._set_pins(env)
            self.solvers[env].reset(points[row])
            self.previous_colliders[env].copy_(colliders[env])
        self.refresh()

    def update_reset_state(self, env_ids):
        """Commit particle positions/velocities without stepping either solver."""
        self.refresh()
        ids = [int(env) for env in env_ids]
        self.rest_positions[ids] = self.positions[ids]
        self.rest_velocities[ids] = self.velocities[ids]
        self._committed_envs.update(ids)

    def geometry(self):
        world = self.positions + self.origins[:, None]
        return {key: world[row] for row, key in enumerate(self.geometry_ids)}

    def close(self):
        errors = []
        for solver in self.solvers:
            try:
                solver.close()
            except Exception as error:
                errors.append(error)
        if errors:
            raise ExceptionGroup('Particle solver cleanup failed', errors)


class ParticleSceneData:
    """Merge canonical geometry publications without exposing any solver handle."""

    def __init__(self, primary, systems):
        self.primary, self.systems = primary, systems

    def read(self):
        frame = self.primary.read()
        frame.ready.wait()
        geometry = dict(frame.geometry)
        for system in self.systems:
            geometry.update(system.geometry())
        layout = SceneLayout(frame.layout.transform_ids,
                             tuple((key, len(points)) for key, points in geometry.items()),
                             frame.layout.affine_transforms)
        return SceneFrame(layout, frame.transforms, geometry, frame.transform_revision,
                          frame.geometry_revision+sum(system.revision for system in self.systems), self)
