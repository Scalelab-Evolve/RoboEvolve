"""Resolve semantic XPBD collision selectors to exact per-environment geometry paths."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from lambdasim.assets.rigid.interpreter import record_value
from lambdasim.assets.rigid.reader import read_geo_domain_records
from lambdasim.entities.rigid import RigidEntity

from roboevolve.utils.pose import Pose


@dataclass(frozen=True, slots=True)
class CollisionGeometrySelector:
    """Select collision-enabled geometry below exact actor-local path roots."""

    entity: str
    """RoboEvolve actor name that owns the selected geometry."""

    roots: tuple[str, ...]
    """Absolute geometry path roots inside the actor's imported USD namespace."""

    geometry_names: tuple[str, ...] = ()
    """Optional exact USD prim names retained below the selected roots."""

    @classmethod
    def from_config(cls, value: Mapping[str, object]) -> CollisionGeometrySelector:
        """Validate one YAML selector mapping."""

        if not isinstance(value, Mapping):
            raise TypeError("XPBD collision geometry selector must be a mapping")
        unknown = sorted(set(value) - {"entity", "roots", "geometry_names"})
        if unknown:
            raise ValueError(f"unknown XPBD collision selector fields: {unknown}")
        entity = value.get("entity")
        roots = value.get("roots")
        if not isinstance(entity, str) or not entity:
            raise ValueError("XPBD collision selector entity must be a non-empty string")
        if isinstance(roots, (str, bytes)) or not isinstance(roots, Sequence) or not roots:
            raise ValueError("XPBD collision selector roots must be a non-empty sequence")
        normalized = tuple(roots)
        if any(not isinstance(root, str) or not root.startswith("/") for root in normalized):
            raise ValueError("XPBD collision selector roots must be absolute USD paths")
        raw_names = value.get("geometry_names", ())
        if isinstance(raw_names, (str, bytes)) or not isinstance(raw_names, Sequence):
            raise TypeError("XPBD collision selector geometry_names must be a sequence")
        normalized_names = tuple(raw_names)
        if any(not isinstance(name, str) or not name or "/" in name for name in normalized_names):
            raise ValueError("XPBD collision selector geometry_names must contain exact USD prim names")
        return cls(
            entity=entity,
            roots=normalized,
            geometry_names=normalized_names,
        )

    def resolve(self, entity: RigidEntity, *, num_envs: int) -> tuple[str, ...]:
        """Return one exact, ordered geometry path tuple shared by all environments."""

        paths_by_env = tuple(self._paths_for_env(entity, env_id) for env_id in range(num_envs))
        expected = paths_by_env[0]
        if not expected:
            raise ValueError(
                f"XPBD collision selector for entity {self.entity!r} matched no collision-enabled "
                f"geometry below roots {list(self.roots)}"
            )
        for env_id, paths in enumerate(paths_by_env[1:], 1):
            if paths != expected:
                raise ValueError(
                    f"XPBD collision selector for entity {self.entity!r} resolved different geometry "
                    f"in ENV {env_id}: expected {list(expected)}, got {list(paths)}. "
                    "All environments in one XPBD batch require identical exact collider paths."
                )
        return expected

    def _paths_for_env(self, entity: RigidEntity, env_id: int) -> tuple[str, ...]:
        asset = entity.asset_for(env_id)
        if asset is None or asset.geo_domain is None:
            raise ValueError(
                f"XPBD collision selector entity {self.entity!r} has no GeoDomain in ENV {env_id}"
            )
        records = read_geo_domain_records(self.entity, asset.geo_domain)
        if records is None:
            return ()
        matches = []
        for record in records.colliders:
            path = record.get("path")
            if not isinstance(path, str):
                continue
            enabled = record_value(
                record,
                "collision_enabled",
                "physics:collisionEnabled",
                default=True,
            )
            below_root = any(path == root or path.startswith(root + "/") for root in self.roots)
            name_matches = not self.geometry_names or path.rsplit("/", 1)[-1] in self.geometry_names
            if enabled is not True or not below_root or not name_matches:
                continue
            matches.append(path)
        return tuple(sorted(matches))


def resolve_collider_geometry_paths(
    selectors: Sequence[CollisionGeometrySelector],
    entities: Mapping[str, RigidEntity],
    *,
    num_envs: int,
) -> tuple[str, ...]:
    """Resolve all selectors into one exact geometry path tuple."""

    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs <= 0:
        raise ValueError("num_envs must be a positive integer")
    if not selectors:
        raise ValueError("an exact XPBD collision proxy requires at least one geometry selector")
    resolved: dict[str, None] = {}
    for selector in selectors:
        if not isinstance(selector, CollisionGeometrySelector):
            raise TypeError("selectors must contain CollisionGeometrySelector values")
        entity = entities.get(selector.entity)
        if entity is None:
            raise ValueError(f"XPBD collision selector references unknown entity {selector.entity!r}")
        if not isinstance(entity, RigidEntity):
            raise TypeError(f"XPBD collision selector entity {selector.entity!r} must be a RigidEntity")
        resolved.update(dict.fromkeys(selector.resolve(entity, num_envs=num_envs)))
    if not resolved:
        raise ValueError("XPBD collision selectors produced no exact geometry paths")
    return tuple(resolved)


def resolve_surface_box_poses(
    actor_poses: torch.Tensor,
    surfaces: Sequence[Mapping[str, object]],
    *,
    bounds: Sequence[Sequence[float]],
    thickness: float,
) -> tuple[tuple[float, float, float, float, float, float, float], ...]:
    """Place one common box below each actor surface using per-ENV pose rows."""

    poses = torch.as_tensor(actor_poses, dtype=torch.float32, device="cpu")
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(f"surface box actor poses must have shape [N, 7], got {tuple(poses.shape)}")
    if len(surfaces) != int(poses.shape[0]):
        raise ValueError(
            f"surface box requires one surface per actor pose, got {len(surfaces)} for {int(poses.shape[0])} poses"
        )
    if len(bounds) != 2 or any(len(point) != 2 for point in bounds):
        raise ValueError("surface box bounds must contain lower and upper XY points")
    lower = tuple(float(value) for value in bounds[0])
    upper = tuple(float(value) for value in bounds[1])
    if any(right <= left for left, right in zip(lower, upper, strict=True)):
        raise ValueError("surface box bounds must be ordered in X and Y")
    thickness_value = float(thickness)
    if not torch.isfinite(torch.tensor(thickness_value)) or thickness_value <= 0.0:
        raise ValueError("surface box thickness must be finite and positive")
    local_surfaces = []
    for surface in surfaces:
        pose = surface.get("pose")
        if not isinstance(pose, Sequence) or len(pose) != 7:
            raise ValueError("surface metadata requires a seven-value pose")
        local_surfaces.append(tuple(float(value) for value in pose))
    base = Pose(poses, device="cpu").to_transformation_matrix()
    surface_mats = Pose(torch.tensor(local_surfaces), device="cpu").to_transformation_matrix()
    center_x = 0.5 * (lower[0] + upper[0])
    center_y = 0.5 * (lower[1] + upper[1])
    box_center = torch.tensor(
        [[center_x, center_y, -0.5 * thickness_value, 0.0, 0.0, 0.0, 1.0]]
    )
    box_center_mat = Pose(box_center, device="cpu").to_transformation_matrix()
    resolved = Pose.from_matrix(base @ surface_mats @ box_center_mat)[:]
    return tuple(tuple(float(value) for value in row) for row in resolved)


__all__ = [
    "CollisionGeometrySelector",
    "resolve_collider_geometry_paths",
    "resolve_surface_box_poses",
]
