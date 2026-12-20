"""Actor primitives that operate directly on existing USD prim paths."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from roboevolve.utils import indexing
from roboevolve.utils.pose import Pose


@dataclass
class BaseActorCfg:
    name: str = "actor"
    prim_path: str = "/World/actor"
    num_envs: int = 1
    initial_pose: Any = field(default_factory=lambda: Pose.identity(device="cpu"))
    frame: str = "world"
    asset_path: Path | None = None
    scale: Any = (1.0, 1.0, 1.0)
    points: Mapping[str, Any] = field(default_factory=dict)
    resource_type: str | None = None
    resource_paths: tuple[Path, ...] = ()
    actor_type: Any = "actor"
    ref_or_path: Any = None
    pose: Any = None
    native_cfg: Any = None
    configure_prim: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class BaseActor:
    """A batched view over concrete USD prims in one World.

    Actor does not own a Scene or a physics view. ``initialize`` records the
    concrete ``prim_paths`` and subsequent reads/writes address those prims.
    ``native`` borrows the Isaac Lab asset or a NativeBatch after topology edits.
    A missing native handle explicitly selects the static USD path.
    """
    actor_type = "actor"
    POINTS = {"contact": "contact_points_pose", "target": "target_pose",
              "functional": "functional_matrix", "orientation": "orientation_point"}

    def __init__(self, cfg: BaseActorCfg, *, prim_paths: Sequence[str] | None = None,
                 env_origins: Any = None, native: Any = None, layout_manager: Any = None) -> None:
        self.cfg = cfg
        self._name = cfg.name.strip()
        self._native = native
        self._paths = None if prim_paths is None else tuple(prim_paths)
        origins = env_origins if env_origins is not None else torch.zeros(cfg.num_envs, 3)
        self._origins = torch.as_tensor(origins).detach().clone()
        self.scale = torch.as_tensor(cfg.scale, dtype=torch.float32, device="cpu").reshape(-1)
        if self.scale.numel() == 1:
            self.scale = self.scale.repeat(3)
        self._state = "created"
        self._owner = None
        self._resource_points = None
        self._surface_poses = None
        if cfg.resource_paths:
            entries = tuple(layout_manager.load_actor(cfg.resource_type, path) for path in cfg.resource_paths)
            self._resource_points = tuple(entry.points for entry in entries)
            if all(entry.metadata.get("surface") is not None for entry in entries):
                self._surface_poses = Pose([entry.metadata["surface"]["pose"] for entry in entries], device="cpu")[:]
        self._points: dict[str, torch.Tensor] = {}
        self.load_points(cfg.points)

    @staticmethod
    def pack_rows(rows, *, device=None, dtype=None):
        """Flatten per-environment point rows and return ``(values, starts)``.

        ``starts`` has one entry per requested environment.  The end of a row is
        the next start, or ``values.shape[0]`` for the final row.  Keeping the
        offsets separate avoids padding heterogeneous asset annotations.
        """
        rows = tuple(rows)
        if not rows:
            device = device or "cpu"
            return (torch.empty((0, 7), device=device, dtype=dtype or torch.float32),
                    torch.empty((0,), device=device, dtype=torch.long))
        if any(row.dtype != rows[0].dtype or row.device != rows[0].device for row in rows):
            raise ValueError("Incompatible point dtype or device")
        starts = []
        total = 0
        for row in rows:
            starts.append(total)
            total += int(row.shape[0])
        values = torch.cat(rows, dim=0) if total else rows[0].new_empty((0, 7))
        return values, torch.as_tensor(starts, device=values.device, dtype=torch.long)

    @property
    def name(self) -> str:
        return self._name

    @property
    def num_envs(self) -> int:
        return self.cfg.num_envs

    @property
    def prim_path(self) -> str:
        return self.cfg.prim_path

    @property
    def prim_paths(self) -> tuple[str, ...]:
        self._require_ready()
        return self._paths

    @property
    def is_initialized(self) -> bool:
        return self._state == "ready"

    @property
    def native(self) -> Any:
        return self._native

    @property
    def device(self) -> str:
        return "cpu" if self._native is None else str(self._native.device)

    def initialize(self, prim_paths: Sequence[str] | None = None) -> "BaseActor":
        if self._state == "closed":
            raise RuntimeError("Cannot initialize a closed Actor.")
        if self.is_initialized:
            return self
        if prim_paths is not None:
            self._paths = tuple(prim_paths)
        self._paths = indexing.resolve_prim_paths(self._paths, self.cfg.prim_path, self.num_envs)
        self._state = "ready"
        return self

    def get_prim(self, env_id: int = 0) -> Any:
        ids = self._ids((env_id,))
        self.require_present(ids)
        return indexing.get_prim(self._paths[ids[0]])

    def _require_ready(self) -> None:
        if not self.is_initialized:
            raise RuntimeError(f"Actor {self.name!r} is not initialized (state={self._state!r}).")

    def _ids(self, env_ids: Any = None) -> tuple[int, ...]:
        self._require_ready()
        return indexing.select_env_ids(env_ids, self.num_envs)

    @property
    def present_env_ids(self):
        return tuple(self.cfg.metadata.get("present_env_ids", range(self.num_envs)))

    def require_present(self, ids):
        missing = set(ids).difference(self.present_env_ids)
        if missing:
            raise ValueError(f"Actor {self.name!r} does not exist in envs {sorted(missing)}")

    def _read_poses(self, ids: tuple[int, ...]) -> torch.Tensor:
        if self._native is not None:
            value = indexing.as_tensor(self._native.data.root_pose_w)
            indices = torch.as_tensor(ids, device=value.device, dtype=torch.long)
            return value.index_select(0, indices).clone()
        return torch.stack([indexing.read_prim_pose(self._paths[index]) if index in self.present_env_ids else torch.tensor([0.,0.,0.,0.,0.,0.,1.]) for index in ids])

    def _write_poses(self, poses: torch.Tensor, ids: tuple[int, ...]) -> None:
        if self._native is not None:
            self._native.write_root_pose_to_sim_index(
                root_pose=poses, env_ids=torch.as_tensor(ids, device=poses.device))
        else:
            for row, index in zip(poses, ids):
                indexing.write_prim_pose(self._paths[index], row)

    def get_poses(self, env_ids: Any = None, *, frame: str = "world", mode: str | None = None) -> Pose:
        if mode is not None:
            frame = {"local": "env", "world": "world", "env": "env"}.get(mode, mode)
        ids = self._ids(env_ids)
        result = Pose(self._read_poses(ids))
        if frame == "env":
            origin_ids = torch.as_tensor(ids, device=self._origins.device, dtype=torch.long)
            result.p = result.p - self._origins.index_select(0, origin_ids).to(result.p)
        elif frame != "world":
            raise ValueError("Pose frame must be world or env.")
        absent = [row for row, env in enumerate(ids) if env not in self.present_env_ids]
        if absent:
            result.p[absent] = 0
        return result

    def get_pose(self, env_id: int = 0, *, frame: str = "world", mode: str | None = None) -> Pose:
        return self.get_poses((env_id,), frame=frame, mode=mode)

    @property
    def has_surface(self):
        return self._surface_poses is not None

    def get_surface_poses(self, env_ids=None):
        """Live calibrated support frames [env, 7], in env coordinates."""
        ids = self._ids(env_ids)
        self.require_present(ids)
        if not self.has_surface:
            raise ValueError(f"Actor {self.name!r} has no surface metadata")
        root = self.get_poses(ids, frame="env")
        local = Pose(self._surface_poses[list(ids)].to(root.p))
        local.p = local.p * self.scale.to(local.p)
        return Pose.from_matrix(root.to_transformation_matrix() @ local.to_transformation_matrix())

    def set_poses(self, poses: Pose | Sequence[Any], env_ids: Any = None, *, frame: str = "world") -> None:
        ids = self._ids(env_ids)
        if isinstance(poses, (tuple, list)) and poses and all(isinstance(p, Pose) for p in poses):
            poses = Pose(torch.cat([p[:] for p in poses]))
        pose = poses if isinstance(poses, Pose) else Pose(poses, device=self.device)
        data = pose[:].to(device=self.device, dtype=torch.float32).clone()
        if data.shape == (1, 7):
            data = data.expand(len(ids), 7).clone()
        if frame == "env":
            origin_ids = torch.as_tensor(ids, device=self._origins.device, dtype=torch.long)
            data[:, :3] += self._origins.index_select(0, origin_ids).to(data)
        elif frame != "world":
            raise ValueError("Pose frame must be world or env.")
        self.require_present(ids)
        self._write_poses(data, ids)

    def set_pose(self, pose: Pose | Any, env_id: int = 0, *, frame: str = "world") -> None:
        self.set_poses(pose, (env_id,), frame=frame)

    def load_points(self, source: Mapping[str, Any], *, replace: bool = True) -> None:
        if not isinstance(source, Mapping):
            raise TypeError("Pass in-memory semantic points; asset JSON is read by LayoutManager.")
        parsed = {} if replace else dict(self._points)
        for kind, alias in self.POINTS.items():
            value = source.get(kind, source.get(alias))
            if value is None:
                continue
            if isinstance(value, Mapping):
                value = [value]
            elif not (isinstance(value, (tuple, list)) and value and isinstance(value[0], Mapping)):
                tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu")
                if tensor.shape == (4, 4):
                    value = [tensor]
            matrices = []
            for record in value:
                if isinstance(record, Mapping):
                    if record.get("base") is not None:
                        raise ValueError("Link-relative points require an articulation actor.")
                    record = record["matrix"]
                matrix = torch.as_tensor(record, dtype=torch.float32, device="cpu")
                if matrix.shape != (4, 4) or not torch.isfinite(matrix).all():
                    raise ValueError(f"{kind} point must be a finite 4x4 transform.")
                rotation = matrix[:3, :3]
                if (not torch.allclose(matrix[3], torch.tensor([0., 0., 0., 1.]), atol=1e-5)
                        or not torch.allclose(rotation.T @ rotation, torch.eye(3), atol=1e-4)
                        or not torch.isclose(torch.det(rotation), torch.tensor(1.), atol=1e-4)):
                    raise ValueError("Semantic points must be rigid transforms.")
                matrices.append(matrix.clone())
            parsed[kind] = torch.stack(matrices) if matrices else torch.empty(0, 4, 4)
        self._points = parsed

    def get_points(self, point_type: str, *, env_ids: Any = None, frame: str = "world", mode: str | None = None):
        """Return heterogeneous asset points as ``(Pose, starts)``.

        ``values`` is a flat ``[sum(points), 7]`` tensor and ``starts`` has
        one offset for every requested environment.  This is the observation
        API used by ActorManager and task code.
        """
        frame = {"local": "env"}.get(mode, mode) if mode is not None else frame
        ids = self._ids(env_ids)
        if point_type not in self.POINTS:
            raise ValueError(f"Unknown point type {point_type!r}.")
        if frame not in ("actor", "world", "env"):
            raise ValueError("Point frame must be actor, world or env.")
        rows = []
        for env in ids:
            if self._resource_points is None:
                matrices = self._points.get(point_type, torch.empty(0, 4, 4))
            else:
                matrices = self._resource_points[env].get(point_type, torch.empty(0, 4, 4))
            matrices = matrices.clone()
            matrices[..., :3, 3] *= self.scale.to(matrices)
            if frame == "actor":
                transforms = matrices
            else:
                root = self.get_poses((env,), frame="world").to_transformation_matrix()[0]
                transforms = root @ matrices.to(root)
                if frame == "env":
                    transforms = transforms.clone()
                    transforms[..., :3, 3] -= self._origins[env].to(transforms)
            rows.append(Pose.from_matrix(transforms)[:])
        values, starts = self.pack_rows(rows)
        return Pose(values), starts

    def get_point(self, point_type: str, index: int = 0, *, env_id: int = 0, frame: str = "world", mode: str | None = None) -> Pose:
        if isinstance(index, bool) or index < 0:
            raise IndexError("Point index must be nonnegative.")
        points, starts = self.get_points(point_type, env_ids=(env_id,), frame=frame, mode=mode)
        values = points[:]
        if index >= values.shape[0]:
            raise IndexError("Point index exceeds the selected asset annotation")
        return Pose(values[index])

    def get_contact_point(self, index: int = 0, *, env_id: int = 0, frame: str = "world", mode: str | None = None) -> Pose:
        return self.get_point("contact", index, env_id=env_id, frame=frame, mode=mode)

    def get_target_point(self, index: int = 0, *, env_id: int = 0, frame: str = "world", mode: str | None = None) -> Pose:
        return self.get_point("target", index, env_id=env_id, frame=frame, mode=mode)

    def get_functional_point(self, index: int = 0, *, env_id: int = 0, frame: str = "world", mode: str | None = None) -> Pose:
        return self.get_point("functional", index, env_id=env_id, frame=frame, mode=mode)

    def get_orientation_point(self, *, env_id: int = 0, frame: str = "world", mode: str | None = None) -> Pose:
        return self.get_point("orientation", 0, env_id=env_id, frame=frame, mode=mode)

    def iter_contact_points(self, *, env_id: int = 0, frame: str = "world", mode: str | None = None):
        points, _ = self.get_points("contact", env_ids=(env_id,), frame=frame, mode=mode)
        values = points[:]
        for index in range(int(values.shape[0])):
            yield index, self.get_contact_point(index, env_id=env_id, frame=frame, mode=mode)

    def get_mass(self, env_id: int = 0) -> float | None:
        self._ids((env_id,))
        return None

    def set_mass(self, mass: Any, env_ids: Any = None) -> None:
        raise TypeError("Mass requires a RigidBody actor.")

    def pre_physics_step(self, dt: float) -> None:
        """Override to apply inputs before each physical solve, including manual steps."""

    def post_physics_step(self, dt: float) -> None:
        """Override to consume the freshly published native state after every solve."""

    def update(self, dt: float = 0.0) -> None:
        self._require_ready()

    def reset(self, env_ids: Any = None) -> None:
        self._ids(env_ids)

    def get_info(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.actor_type, "prim_paths": self.prim_paths,
                "num_envs": self.num_envs, "scale": self.scale.clone()}

    def collect(self, env_ids: Any = None) -> dict[str, Any]:
        ids = self._ids(env_ids)
        return {"name": self.name, "type": self.actor_type, "env_ids": ids,
                "prim_paths": tuple(self._paths[i] for i in ids),
                "pose": self.get_poses(ids, frame=self.cfg.frame)[:].detach().to("cpu", copy=True)}

    def close(self) -> None:
        self._native = None
        self._state = "closed"

    def destroy(self) -> None:
        self.close()


__all__ = ["BaseActor", "BaseActorCfg"]
