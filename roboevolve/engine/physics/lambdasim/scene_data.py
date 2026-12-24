"""Publish LambdaSim SimData through RoboEvolve's backend-neutral SceneFrame."""
from __future__ import annotations

from typing import Any

from ...contracts import Ready, SceneFrame, SceneLayout
from .ektro_utils import ektro_to_torch, pose_xyzw_to_matrix, synchronize_device


class LambdaSimSceneData:
    """Expose LambdaSim rigid transforms and optional soft vertices as SceneFrame.

    Rigid body transform IDs follow ``env/{env_id}/{body_path}``, matching
    RoboEvolve's multi-environment layout convention. Transforms are published
    as [N, 4, 4] float32 column-vector world matrices on the solver device.
    """

    def __init__(self, physics):
        self._physics = physics
        self._frame: SceneFrame | None = None
        self._cached_key = None

        transform_ids = tuple(
            physics.format_transform_id(env_id, body_path)
            for env_id in range(physics.num_envs)
            for body_path in physics.body_paths
        )
        particle_specs = physics.particle_entity_specs if getattr(physics, "publish_particle_geometry", True) else ()
        render_entity_paths = {
            entity_path for entity_path, _render_path, _offset, _count in physics.soft_render_specs
        }
        soft_specs = tuple(
            (entity_path, count)
            for entity_path, count in physics.soft_entity_specs
            if entity_path not in render_entity_paths
        )
        high_specs = tuple(
            (
                physics.format_geometry_id(
                    env_id,
                    f"{entity_path}::render::{render_path}",
                ),
                count,
            )
            for env_id in range(physics.num_envs)
            for entity_path, render_path, _offset, count in physics.soft_render_specs
        )
        geometries = tuple(
            (physics.format_geometry_id(env_id, entity_path), int(vertex_count))
            for env_id in range(physics.num_envs)
            for entity_path, vertex_count in (*soft_specs, *particle_specs)
        ) + high_specs
        self.layout = SceneLayout(
            transform_ids=transform_ids,
            geometries=geometries,
            affine_transforms=False,
        )

    def _current_revisions(self) -> tuple[int, int]:
        sim_rev = int(getattr(self._physics.scene.sim_data, "revision", 0))
        rev = max(int(self._physics.revision), sim_rev)
        return rev, rev

    def read(self) -> SceneFrame:
        import torch
        from lambdasim.profiling import profile_phase

        physics = self._physics
        physics._require_ready()
        t_rev, g_rev = self._current_revisions()
        key = (t_rev, g_rev)
        if self._frame is not None and self._cached_key == key:
            return self._frame

        origins = physics.env_origins  # [num_envs, 3] float32 on physics.device
        owners: list[object] = []

        with profile_phase("fabric.rigid_to_mat"):
            if physics.body_paths:
                body_q_ek = physics.body_q_array
                body_q = ektro_to_torch(body_q_ek)  # [num_envs, num_bodies, 7] xyzw
                owners.append(body_q_ek)
                poses = body_q.clone()
                poses[..., :3] = poses[..., :3] + origins[:, None, :]
                transforms = pose_xyzw_to_matrix(poses.reshape(-1, 7)).contiguous()
            else:
                transforms = torch.empty((0, 4, 4), dtype=torch.float32, device=physics.device)

        geometry: dict[str, torch.Tensor] = {}
        render_entity_paths = {
            entity_path for entity_path, _render_path, _offset, _count in physics.soft_render_specs
        }
        for entity_path, _count in physics.soft_entity_specs:
            if entity_path in render_entity_paths:
                continue
            positions_ek = physics.soft_positions_array(entity_path)
            positions = ektro_to_torch(positions_ek)  # [num_envs, N_v, 3] or [N_v, 3]
            owners.append(positions_ek)
            if positions.ndim == 2:
                positions = positions.unsqueeze(0)
            for env_id in range(physics.num_envs):
                pts = (positions[env_id] + origins[env_id]).contiguous()
                geometry[physics.format_geometry_id(env_id, entity_path)] = pts

        high_positions_cache: dict[str, Any] = {}
        for entity_path, render_path, offset, count in physics.soft_render_specs:
            if entity_path not in high_positions_cache:
                entity = physics.soft_render_entities[entity_path]
                positions_ek = entity.read("deform_positions").array
                owners.append(positions_ek)
                positions = ektro_to_torch(positions_ek)
                if positions.ndim == 2:
                    positions = positions.unsqueeze(0)
                high_positions_cache[entity_path] = positions.contiguous()
            positions = high_positions_cache[entity_path]
            for env_id in range(physics.num_envs):
                pts = (
                    positions[env_id, offset:offset + count] + origins[env_id]
                ).contiguous()
                geometry[
                    physics.format_geometry_id(
                        env_id,
                        f"{entity_path}::render::{render_path}",
                    )
                ] = pts

        if getattr(physics, "publish_particle_geometry", True):
            for entity_path, count in physics.particle_entity_specs:
                positions_ek = physics.particle_positions_array(entity_path)
                positions = ektro_to_torch(positions_ek)
                owners.append(positions_ek)
                positions = positions.reshape(physics.num_envs, count, 3)
                for env_id in range(physics.num_envs):
                    pts = (positions[env_id] + origins[env_id]).contiguous()
                    geometry[physics.format_geometry_id(env_id, entity_path)] = pts

        with profile_phase("fabric.sync"):
            synchronize_device(physics.device)
        owners.append(transforms)
        self._frame = SceneFrame(
            layout=self.layout,
            transforms=transforms,
            geometry=geometry,
            transform_revision=t_rev,
            geometry_revision=g_rev,
            owner=tuple(owners),
            ready=Ready(),
        )
        self._cached_key = key
        return self._frame
