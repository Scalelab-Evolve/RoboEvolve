"""Standalone LambdaSim + Ektro World implementing RoboEvolve's BaseScene contract."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any
import math
import warnings

import numpy as np
import torch

from roboevolve.engine.context import EngineContext
from roboevolve.engine.physics.lambdasim import (
    LambdaSimPhysics,
    ensure_zup_meter_usd,
    pose_xyzw_to_matrix,
)
from .ektro_utils import (
    default_device, ektro_to_torch, normalize_device, solver_device,
    supports_graph_capture, torch_device, write_back,
)
from lambdasim.profiling import (
    ProfilingConfig,
    StepProfiler,
    get_active_profiler,
    profile_phase,
    reset_active_profiler,
    set_active_profiler,
)
from roboevolve.engine.renderer.lambdasim import (
    FluidSurfaceBinding,
    NativeLambdaSimRenderer,
    fluid_materials_for_envs,
    make_camera_declaration,
)
from roboevolve.interface.action import ActionCommand, ActionType
from roboevolve.interface.action_manager import ActionManager
from roboevolve.interface.interaction import (
    AttachParticles,
    PlaceScene,
    ReleaseParticles,
    Reset,
    SetBackground,
    SetPose,
    SetVelocity,
    UpdateResetState,
)
from roboevolve.observation.observation_manager import ObservationManager
from roboevolve.scene.layout import LayoutManager
from roboevolve.utils.pose import Pose

from .builder import LambdaSimEnvBuilder
from .collision_proxy import (
    CollisionGeometrySelector,
    resolve_collider_geometry_paths,
    resolve_surface_box_poses,
)
from .config import (
    LambdaSimSceneCfg,
    LambdaSimWorldCfg,
    WorldFrame,
    WorldState,
    convert_contact_ke_kd_to_solref,
    load_lambdasim_defaults,
    materialize_world_cfg,
)
from .contact_rules import ContactRules
from .robot_loader import NeutralCameraSpec
from .task_parameters import parameter_report, resolve_task_parameters


def _compute_env_origins(num_envs: int, env_spacing: float) -> torch.Tensor:
    """Compute a clean 2D grid of env origins matching IsaacLab's InteractiveScene."""
    if num_envs <= 1:
        return torch.zeros((max(num_envs, 1), 3), dtype=torch.float32)
    cols = max(1, int(math.ceil(math.sqrt(num_envs))))
    rows = int(math.ceil(num_envs / cols))
    origins = torch.zeros((num_envs, 3), dtype=torch.float32)
    for idx in range(num_envs):
        r = idx // cols
        c = idx % cols
        origins[idx, 0] = (c - 0.5 * (cols - 1)) * float(env_spacing)
        origins[idx, 1] = (r - 0.5 * (rows - 1)) * float(env_spacing)
    return origins


def _file_sha256(path: Path) -> bytes:
    """Return a streaming content digest without treating path identity as semantics."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _validate_xpbd_constraint_variants(
    *,
    scene: Any,
    entity: Any,
    actor_name: str,
    constraint_paths: Sequence[Path],
) -> None:
    """Accept distinct files only when their compiled XPBD semantics match."""

    content_digests = tuple(_file_sha256(path) for path in constraint_paths)
    if len(set(content_digests)) == 1:
        return
    from lambdasim.solvers.xpbd import (
        constraint_template_signature,
    )

    signatures = tuple(
        constraint_template_signature(
            scene=scene,
            entity=entity,
            constraint_source=constraint_path,
            env_id=env_id,
            device="cpu",
        )
        for env_id, constraint_path in enumerate(constraint_paths)
    )
    expected = signatures[0]
    mismatched = {
        env_id: expected.differing_fields(signature)
        for env_id, signature in enumerate(signatures[1:], 1)
        if signature != expected
    }
    if mismatched:
        detail = ", ".join(
            f"env {env_id}: {list(fields)}"
            for env_id, fields in mismatched.items()
        )
        raise ValueError(
            f"Cloth actor {actor_name!r} variants have incompatible "
            f"XPBD constraints ({detail})"
        )


def _parse_point_matrices(
    raw_points: Mapping[str, Any] | None,
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[str | None, ...]]]:
    """Parse asset metadata['points'] entries into ({kind: Tensor[P, 4, 4]}, {kind: tuple[base_link|None]})."""
    result: dict[str, torch.Tensor] = {}
    bases: dict[str, tuple[str | None, ...]] = {}
    if not raw_points:
        return result, bases
    alias_map = {
        "functional": ("functional", "functional_points", "functional_points_pose", "functional_pose"),
        "contact": ("contact", "contact_points", "contact_points_pose"),
        "target": ("target", "target_points", "target_pose"),
        "orientation": ("orientation", "orientation_point"),
    }
    for canonical, aliases in alias_map.items():
        items = None
        for key in aliases:
            if key in raw_points and raw_points[key]:
                items = raw_points[key]
                break
        if not items:
            result[canonical] = torch.empty((0, 4, 4), dtype=torch.float32)
            bases[canonical] = ()
            continue
        if isinstance(items, Mapping):
            items = (items,)
        mats: list[torch.Tensor] = []
        links: list[str | None] = []
        for item in items:
            if isinstance(item, Mapping):
                base_link = item.get("base") or item.get("frame")
                if "matrix" in item:
                    mats.append(torch.tensor(item["matrix"], dtype=torch.float32).reshape(4, 4))
                    links.append(str(base_link) if base_link else None)
                elif "pose" in item:
                    mats.append(Pose(item["pose"], device="cpu").to_transformation_matrix()[0])
                    links.append(str(base_link) if base_link else None)
            else:
                arr = torch.as_tensor(item, dtype=torch.float32)
                if arr.shape == (4, 4):
                    mats.append(arr)
                    links.append(None)
                elif arr.numel() == 7:
                    mats.append(Pose(arr.reshape(1, 7), device="cpu").to_transformation_matrix()[0])
                    links.append(None)
        result[canonical] = torch.stack(mats, dim=0) if mats else torch.empty((0, 4, 4), dtype=torch.float32)
        bases[canonical] = tuple(links)
    return result, bases


def _pack_rows(rows: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack per-env [Pi, 7] tensors into (values [sum(Pi), 7], starts [N]) matching BaseActor.pack_rows."""
    starts: list[int] = []
    offset = 0
    non_empty: list[torch.Tensor] = []
    device = rows[0].device if rows else torch.device("cpu")
    dtype = rows[0].dtype if rows else torch.float32
    for row in rows:
        starts.append(offset)
        count = int(row.shape[0])
        if count > 0:
            non_empty.append(row)
        offset += count
    values = torch.cat(non_empty, dim=0) if non_empty else torch.empty((0, 7), dtype=dtype, device=device)
    return values, torch.tensor(starts, dtype=torch.long, device=device)


# Sapien camera (+X forward, +Y left, +Z up) -> OpenGL camera (-Z forward, +Y up, +X right)
_SAPIEN_TO_OPENGL = np.array(
    [
        [0.0, 0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def _pose_xyzw_to_mat4(pose_7: np.ndarray) -> np.ndarray:
    """Convert single [x, y, z, qx, qy, qz, qw] to 4x4 homogeneous matrix."""
    x, y, z, qx, qy, qz, qw = (float(v) for v in pose_7)
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n > 1e-12:
        qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    mat = np.eye(4, dtype=np.float32)
    mat[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    mat[0, 1] = 2.0 * (qx * qy - qz * qw)
    mat[0, 2] = 2.0 * (qx * qz + qy * qw)
    mat[1, 0] = 2.0 * (qx * qy + qz * qw)
    mat[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    mat[1, 2] = 2.0 * (qy * qz - qx * qw)
    mat[2, 0] = 2.0 * (qx * qz - qy * qw)
    mat[2, 1] = 2.0 * (qy * qz + qx * qw)
    mat[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    mat[0, 3], mat[1, 3], mat[2, 3] = x, y, z
    return mat


def _wxyz_pos_to_mat4(pos: Sequence[float], quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return _pose_xyzw_to_mat4(np.array([pos[0], pos[1], pos[2], x, y, z, w], dtype=np.float32))


class _LambdaSimSceneShim:
    """Minimal world.scene view exposing env_origins for runtime/tool compatibility."""

    def __init__(self, env_origins: torch.Tensor) -> None:
        self.env_origins = env_origins

    def update(self, dt: float = 0.0) -> None:
        del dt


class _LambdaSimSimShim:
    """Minimal world.sim lifecycle view for Runtime.serve_commands() compatibility."""

    has_gui = False

    def __init__(self, world: "LambdaSimWorld") -> None:
        self._world = world

    @property
    def is_rendering(self) -> bool:
        return self._world.renderer is not None

    def is_stopped(self) -> bool:
        return self._world._phase in ("closed", "recovery_required")

    def is_playing(self) -> bool:
        return self._world._phase == "ready"

    def forward(self) -> None:
        if self._world._engine is not None:
            self._world._engine.forward()

    def render(self) -> None:
        if self._world._phase == "ready":
            self._world.render()

    def stop(self) -> None:
        pass


def _usd_has_kinematic_rigid_body(usd_path: str | Path) -> bool:
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    return any(
        UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
        for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)
    )


class _LambdaSimActor:
    """Actor facade backed by a LambdaSim RigidEntity (rigid, static, articulated, or soft)."""

    POINTS = ("functional", "contact", "target", "orientation")

    def __init__(
        self,
        *,
        world: "LambdaSimWorld",
        cfg: Any,
        entity: Any,
        entries: Sequence[Any],
        is_static: bool,
        static_pose_env: torch.Tensor,
        bbox: torch.Tensor,
        options: Mapping[str, Any] | None = None,
        wrapped_paths: Sequence[Path] = (),
        is_kinematic: bool = False,
    ) -> None:
        self.world = world
        self.cfg = cfg
        self.name = cfg.name
        self.entity = entity
        self.native = entity
        self.options = dict(options or {})
        self.is_initialized = True
        self.is_static = bool(is_static)
        self.is_articulation = str(getattr(cfg, "actor_type", "")).lower() == "articulation"
        self.fix_root_link = bool((cfg.metadata or {}).get("fix_root_link", False))
        self.is_kinematic = bool(is_kinematic)
        self._static_pose_env = static_pose_env.to(device=world.device, dtype=torch.float32).clone()
        self._kinematic_pose_env = static_pose_env.to(device=world.device, dtype=torch.float32).clone()
        self.present_env_ids = tuple(range(world.num_envs))
        self.scale = torch.tensor(
            cfg.scale if hasattr(cfg, "scale") and cfg.scale is not None else (1.0, 1.0, 1.0),
            dtype=torch.float32,
        )
        self.bbox = bbox.clone()  # [N, 2, 3]
        self._entries = tuple(entries)
        self._wrapped_paths = tuple(wrapped_paths)
        if self._entries:
            parsed = [_parse_point_matrices(e.metadata.get("points")) for e in self._entries]
            self._resource_points = tuple(p[0] for p in parsed)
            self._resource_point_bases = tuple(p[1] for p in parsed)
        else:
            pm, pb = _parse_point_matrices((cfg.metadata or {}).get("points"))
            self._resource_points = tuple(pm for _ in range(world.num_envs))
            self._resource_point_bases = tuple(pb for _ in range(world.num_envs))
        if self.name == "oven":
            for env_pts in self._resource_points:
                cmats = env_pts.get("contact")
                if cmats is not None and cmats.shape[0] > 2 and abs(float(cmats[2, 0, 3]) - 0.13317448) < 1e-3:
                    cmats[1, 1, 3] -= 0.006
                    cmats[1, 2, 3] -= 0.006
                    cmats[2, 0, 3] = 0.112
        self.root_body_path: str | None = None
        self._link_map: dict[str, str] = {}
        self.link_names: tuple[str, ...] = ()
        if entity is not None and getattr(entity, "link_paths", None):
            self.root_body_path = entity.link_paths[0]
            short_links: list[str] = []
            for lpath in entity.link_paths:
                norm = lpath.lstrip("/")
                short = norm.rsplit("/", 1)[-1]
                self._link_map[lpath] = lpath
                self._link_map[norm] = lpath
                self._link_map.setdefault(short, lpath)
                if short not in short_links:
                    short_links.append(short)
            self.link_names = tuple(short_links)

        # Articulated joints discovery
        self.joint_paths: tuple[str, ...] = ()
        self.joint_names: tuple[str, ...] = ()
        self._has_free_joint: bool = False
        if entity is not None and getattr(entity, "kind", None) == "rigid":
            solver = self.world.physics._rigid_solver
            if solver is not None:
                mj = solver.mujoco_model
                ent_jpaths = tuple(getattr(entity, "joint_paths", ()) or ())
                ent_body_set = {lp.lstrip("/") for lp in getattr(entity, "link_paths", ()) or ()}
                # Check if entity has a free joint on its root body
                for j in range(int(mj.njnt)):
                    if int(mj.jnt_type[j]) == 0:
                        bid = int(mj.jnt_bodyid[j])
                        bname = str(mj.body(bid).name).lstrip("/")
                        if self.root_body_path is not None:
                            nr = self.root_body_path.lstrip("/")
                            if bname == nr or nr.endswith("/" + bname) or bname.endswith("/" + nr):
                                self._has_free_joint = True
                                break
                non_free_paths: list[str] = []
                non_free_names: list[str] = []
                for jp in ent_jpaths:
                    if jp.endswith(".__free_base"):
                        self._has_free_joint = True
                        continue
                    if jp in self.world.physics.joint_qpos_index:
                        non_free_paths.append(jp)
                        non_free_names.append(jp.rsplit("/", 1)[-1])
                if not non_free_paths and self.is_articulation:
                    # Fallback: scan mujoco_model joints belonging to this entity's bodies
                    for j in range(int(mj.njnt)):
                        jtype = int(mj.jnt_type[j])
                        if jtype == 0:
                            continue
                        bid = int(mj.jnt_bodyid[j])
                        bname = str(mj.body(bid).name).lstrip("/")
                        if any(bname == lp or lp.endswith("/" + bname) or bname.endswith("/" + lp) for lp in ent_body_set):
                            jname = str(mj.joint(j).name)
                            if jname in self.world.physics.joint_qpos_index:
                                non_free_paths.append(jname)
                                non_free_names.append(jname.rsplit("/", 1)[-1])
                self.joint_paths = tuple(non_free_paths)
                self.joint_names = tuple(non_free_names)

        if self.joint_paths:
            self.is_articulation = True
            self._qlimits = self.world.physics.get_joint_limits_by_env(self.joint_paths)
        else:
            self._qlimits = torch.empty((world.num_envs, 0, 2), dtype=torch.float32, device=world.device)

        self._description: dict[str, Any] | None = None
        if self.is_articulation:
            self._description = self._build_articulation_description()

        # Preserve authored transform between asset root (/World) and the child rigid
        # body (e.g. /World xformOp:transform:coordinateFrame converting Y-up -> Z-up).
        self._root_to_body_mat: torch.Tensor | None = None
        self._body_to_root_mat: torch.Tensor | None = None
        if self._has_free_joint and self.root_body_path is not None and not bool((cfg.metadata or {}).get("procedural_box")):
            init_body = self.world.physics.get_body_poses(self.root_body_path, frame="env")
            if not self.is_articulation:
                # Dynamic rigid actors now compile with their task placement.
                # Remove that placement before retaining the authored root/body offset.
                placement = Pose(static_pose_env.to(device=init_body.device), device=init_body.device).to_transformation_matrix()
                physical = Pose(init_body, device=init_body.device).to_transformation_matrix()
                init_body = Pose.from_matrix(torch.linalg.inv(placement) @ physical)[:]
            ident = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], device=init_body.device, dtype=init_body.dtype)
            pos_diff = float((init_body[:, :3] - ident[:3]).abs().max().item())
            quat_dot = float((init_body[:, 3:] * ident[3:]).sum(dim=-1).abs().min().item())
            if pos_diff > 1.0e-6 or (1.0 - quat_dot) > 1.0e-6:
                mat = Pose(init_body, device=init_body.device).to_transformation_matrix()
                self._root_to_body_mat = mat.clone()
                self._body_to_root_mat = torch.linalg.inv(mat).clone()
        surfaces = (
            [entry.metadata.get("surface") for entry in self._entries]
            if self._entries else [(cfg.metadata or {}).get("surface")] * world.num_envs
        )
        self.has_surface = bool(surfaces) and all(surface is not None for surface in surfaces)
        self._surface_local = None
        self._surface_bounds = None
        if self.has_surface:
            local = torch.tensor([surface["pose"] for surface in surfaces], dtype=torch.float32)
            local[:, :3] *= self.scale
            self._surface_local = Pose(local, device="cpu")
            self._surface_bounds = torch.tensor(
                [surface.get("bounds", [[-0.6, -0.4], [0.6, 0.4]]) for surface in surfaces],
                dtype=torch.float32,
            )

    def _build_articulation_description(self) -> dict[str, Any]:
        """Build JSON-safe articulation description matching ArticulationActor.describe()."""
        from pxr import Usd
        from roboevolve.scene.actor.actors.articulation import read_usd_kinematics

        def _describe_one(env: int) -> dict[str, Any]:
            usd_path = None
            if env < len(self._wrapped_paths):
                usd_path = self._wrapped_paths[env]
            elif env < len(self._entries):
                usd_path = Path(self._entries[env].resource.usd_path)
            kinematics: dict[str, Any] = {"joints": [], "root_links": list(self.link_names[:1])}
            link_scales: dict[str, float] = {n: float(self.scale[0].item()) for n in self.link_names}
            if usd_path is not None and Path(usd_path).is_file():
                try:
                    st = Usd.Stage.Open(str(usd_path))
                    dp = st.GetDefaultPrim() or st.GetPrimAtPath("/World")
                    kinematics, link_scales, _ = read_usd_kinematics(dp)
                except Exception:
                    pass
            pts_desc: dict[str, list[dict[str, Any]]] = {}
            for kind in self.POINTS:
                mats = self._resource_points[env].get(kind, torch.empty((0, 4, 4), dtype=torch.float32))
                bases = self._resource_point_bases[env].get(kind, ())
                recs = []
                for idx in range(int(mats.shape[0])):
                    m = mats[idx].clone()
                    bname = bases[idx] if idx < len(bases) and bases[idx] else (self.link_names[0] if self.link_names else "base")
                    sc = link_scales.get(bname, float(self.scale[0].item()))
                    m[:3, 3] *= sc
                    recs.append({"base": bname, "matrix": m.tolist()})
                pts_desc[kind] = recs
            return {
                "type": "articulation",
                "joint_names": list(self.joint_names),
                "link_names": list(self.link_names),
                "joint_position_signs": [1.0] * len(self.joint_names),
                "fix_root_link": bool(self.fix_root_link or not self._has_free_joint),
                "kinematics": kinematics,
                "points": pts_desc,
            }

        desc = _describe_one(0)
        if self.world.num_envs > 1:
            desc["env_descriptions"] = {e: _describe_one(e) for e in range(self.world.num_envs)}
        return desc

    def describe(self) -> dict[str, Any] | None:
        return self._description

    def resolve_link(self, link_name: str) -> str:
        if link_name in self._link_map:
            return self._link_map[link_name]
        return link_name

    def get_link_poses(self, link_name: str, env_ids: Any = None, *, frame: str = "env") -> Pose:
        bpath = self.resolve_link(link_name)
        vals = self.world.physics.get_body_poses(bpath, env_ids=self._ids(env_ids), frame=frame)
        return Pose(vals, device=vals.device)

    def get_qpos(self, env_ids: Any = None) -> torch.Tensor:
        ids = self._ids(env_ids)
        if not self.joint_paths:
            return torch.empty((len(ids), 0), dtype=torch.float32, device=self.world.device)
        q = self.world.physics.get_joint_positions(self.joint_paths, env_ids=ids)
        if self._qlimits.shape[1] == q.shape[1] and self._qlimits.shape[2] == 2:
            lim = self._qlimits[list(ids)].to(device=q.device, dtype=q.dtype)
            lo, hi = lim[..., 0], lim[..., 1]
            bounded = torch.isfinite(lo) & torch.isfinite(hi) & (hi > lo)
            # MuJoCo soft joint limits allow small compression at hard stops (e.g. pressing a closed door);
            # clamp small (<= 0.05) limit overshoot so downstream trajectory checks match PhysX stops.
            near_lo = bounded & (q < lo) & ((lo - q) <= 0.05)
            near_hi = bounded & (q > hi) & ((q - hi) <= 0.05)
            q = torch.where(near_lo, lo, torch.where(near_hi, hi, q))
        return q

    def get_qvel(self, env_ids: Any = None) -> torch.Tensor:
        if not self.joint_paths:
            ids = self._ids(env_ids)
            return torch.empty((len(ids), 0), dtype=torch.float32, device=self.world.device)
        return self.world.physics.get_joint_velocities(self.joint_paths, env_ids=self._ids(env_ids))

    def get_qlimits(self, env_ids: Any = None) -> torch.Tensor:
        ids = self._ids(env_ids)
        return self._qlimits[list(ids)].clone()

    def set_qpos(self, qpos: Any, env_ids: Any = None, *, sync_targets: bool = True) -> None:
        if not self.joint_paths:
            return
        ids = self._ids(env_ids)
        self.world.physics.set_joint_positions(self.joint_paths, qpos, env_ids=ids, sync_targets=sync_targets)

    def _ids(self, env_ids: Any) -> tuple[int, ...]:
        if env_ids is None:
            return tuple(range(self.world.num_envs))
        if isinstance(env_ids, torch.Tensor):
            return tuple(int(v) for v in env_ids.tolist())
        return tuple(int(v) for v in env_ids)

    def get_poses(self, env_ids: Any = None, *, frame: str = "world") -> Pose:
        ids = self._ids(env_ids)
        if not self.is_static and self._has_free_joint and self.root_body_path is not None:
            vals = self.world.physics.get_body_poses(self.root_body_path, env_ids=ids, frame="env")
            if self._body_to_root_mat is not None:
                body_mat = Pose(vals, device=vals.device).to_transformation_matrix()
                inv_off = self._body_to_root_mat[list(ids)].to(device=body_mat.device, dtype=body_mat.dtype)
                vals = Pose.from_matrix(body_mat @ inv_off)[:]
            if frame == "world":
                vals = vals.clone()
                vals[:, :3] = vals[:, :3] + self.world.env_origins.to(vals.device)[list(ids)]
            elif frame != "env":
                raise ValueError(f"Unsupported frame: {frame!r}")
            return Pose(vals, device=vals.device)
        vals = self._static_pose_env[list(ids)].clone()
        if frame == "world":
            vals[:, :3] = vals[:, :3] + self.world.env_origins.to(vals.device)[list(ids)]
        elif frame != "env":
            raise ValueError(f"Unsupported frame: {frame!r}")
        return Pose(vals, device=vals.device)

    def set_poses(self, pose: Pose, env_ids: Any = None, *, frame: str = "world") -> None:
        ids = self._ids(env_ids)
        vals = pose[:].to(device=self.world.device, dtype=torch.float32).clone()
        if vals.shape[0] == 1 and len(ids) > 1:
            vals = vals.expand(len(ids), 7).clone()
        if frame == "world":
            vals[:, :3] = vals[:, :3] - self.world.env_origins.to(vals.device)[list(ids)]
        elif frame != "env":
            raise ValueError(f"Unsupported frame: {frame!r}")
        if self.is_static or self.root_body_path is None or not self._has_free_joint:
            fixed_rigid = (
                self.root_body_path is not None
                and not self._has_free_joint
                and getattr(self.entity, "kind", None) == "rigid"
            )
            if fixed_rigid:
                # Asset placement and the authored rigid-body frame are distinct.
                # Capture their relation before replacing the logical actor pose.
                offset = getattr(self, "_fixed_root_to_body_mat", None)
                if offset is None:
                    logical = Pose(self._static_pose_env, device=vals.device).to_transformation_matrix()
                    body = self.world.physics.get_body_poses(self.root_body_path, frame="env")
                    physical = Pose(body, device=vals.device).to_transformation_matrix()
                    offset = torch.linalg.inv(logical) @ physical
                    self._fixed_root_to_body_mat = offset.clone()
                body_vals = Pose.from_matrix(
                    Pose(vals, device=vals.device).to_transformation_matrix() @ offset[list(ids)]
                )[:]
                self._update_fixed_root_body_pose(body_vals, ids)
            self._static_pose_env[list(ids)] = vals
            return
        if self.is_kinematic:
            self._kinematic_pose_env[list(ids)] = vals
        if self._root_to_body_mat is not None:
            actor_mat = Pose(vals, device=vals.device).to_transformation_matrix()
            off = self._root_to_body_mat[list(ids)].to(device=actor_mat.device, dtype=actor_mat.dtype)
            vals = Pose.from_matrix(actor_mat @ off)[:]
        self.world.physics.set_free_joint_pose(self.name, vals, env_ids=ids, defer_forward=False)

    def _update_fixed_root_body_pose(self, vals_xyzw: torch.Tensor, ids: tuple[int, ...]) -> None:
        """Reposition a world-anchored body (fixed-base articulation or static rigid) in MuJoCo Ektro."""
        solver = self.world.physics._rigid_solver
        if solver is None or solver.runtime is None or self.root_body_path is None:
            return
        import ektro as ek
        hm = solver.mujoco_model
        em = solver.runtime.ektro_model
        norm_root = self.root_body_path.lstrip("/")
        bid = None
        for b in range(int(hm.nbody)):
            bname = str(hm.body(b).name).lstrip("/")
            if bname == norm_root or norm_root.endswith("/" + bname) or bname.endswith("/" + norm_root):
                bid = b
                break
        if bid is None:
            return
        if not ids:
            return
        nworld = int(solver.runtime.ektro_data.nworld)
        targets = vals_xyzw.detach().cpu().numpy()
        rebound = False
        for attr, values in (("body_pos", targets[:, :3]), ("body_quat", targets[:, [6, 3, 4, 5]])):
            field = getattr(em, attr)
            rows = field.numpy().copy()
            if rows.shape[0] == 1 and nworld > 1:
                if len(ids) == nworld and np.all(values == values[0]):
                    rows[0, bid] = values[0]
                    field.assign(rows)
                    continue
                # Distinct root poses require independent rows even on a full batch reset.
                rows = np.repeat(rows, nworld, axis=0)
                rows[list(ids), bid] = values
                if not rebound:
                    solver.invalidate_graph()
                    rebound = True
                setattr(em, attr, ek.array(rows, dtype=field.dtype, device=field.device))
            else:
                rows[list(ids), bid] = values
                field.assign(rows)
        solver.forward(env_ids=ids)

    def get_mass(self, env_ids: Any = None) -> torch.Tensor | None:
        if self.is_static or self.root_body_path is None:
            return None
        solver = self.world.physics._rigid_solver
        if solver is None or solver.runtime is None:
            return None
        ids = self._ids(env_ids)
        em = solver.runtime.ektro_model
        hm = solver.mujoco_model
        norm_root = self.root_body_path.lstrip("/")
        bid = None
        for b in range(int(hm.nbody)):
            bname = str(hm.body(b).name).lstrip("/")
            if bname == norm_root or norm_root.endswith("/" + bname) or bname.endswith("/" + norm_root):
                bid = b
                break
        if bid is None:
            return None
        bm = em.body_mass.numpy()
        vals = [float(bm[eid if bm.shape[0] > 1 else 0, bid]) for eid in ids]
        return torch.tensor(vals, dtype=torch.float32, device=self.world.device)

    def set_mass(self, mass: Any, env_ids: Any = None) -> None:
        if self.is_static or self.root_body_path is None:
            raise TypeError(f"Actor {self.name!r} is static and does not support set_mass")
        solver = self.world.physics._rigid_solver
        if solver is None or solver.runtime is None:
            raise RuntimeError("Rigid solver is not initialized")
        ids = self._ids(env_ids)
        values = torch.as_tensor(mass, dtype=torch.float32).reshape(-1)
        if values.numel() == 1:
            values = values.repeat(len(ids))
        if values.numel() != len(ids) or bool((values <= 0).any()) or not bool(torch.isfinite(values).all()):
            raise ValueError("mass must be positive and finite.")

        import ektro as ek
        import mujoco_ektro

        rt = solver.runtime
        em = rt.ektro_model
        ed = rt.ektro_data
        hm = solver.mujoco_model
        norm_root = self.root_body_path.lstrip("/")
        bid = None
        for b in range(int(hm.nbody)):
            bname = str(hm.body(b).name).lstrip("/")
            if bname == norm_root or norm_root.endswith("/" + bname) or bname.endswith("/" + norm_root):
                bid = b
                break
        if bid is None:
            raise RuntimeError(f"Body not found in MuJoCo model for actor {self.name!r}")

        nworld = int(ed.nworld)
        bm = em.body_mass.numpy()
        bi = em.body_inertia.numpy()
        bs = em.body_subtreemass.numpy()
        bw = em.body_invweight0.numpy()
        rebind = bm.shape[0] == 1 and nworld > 1 and len(ids) < nworld
        if rebind:
            bm = np.repeat(bm, nworld, axis=0)
            bi = np.repeat(bi, nworld, axis=0)
            bs = np.repeat(bs, nworld, axis=0)
            bw = np.repeat(bw, nworld, axis=0)
        else:
            bm = bm.copy()
            bi = bi.copy()

        target_rows = range(bm.shape[0]) if bm.shape[0] == 1 else ids
        for idx, row in enumerate(target_rows):
            new_mass = float(values[idx if len(ids) == len(target_rows) else 0].item())
            old_mass = float(bm[row, bid])
            if old_mass > 0.0:
                bi[row, bid, :] *= new_mass / old_mass
            bm[row, bid] = new_mass

        if rebind:
            solver.invalidate_graph()
            dev = em.body_mass.device
            em.body_mass = ek.array(bm, dtype=em.body_mass.dtype, device=dev)
            em.body_inertia = ek.array(bi, dtype=em.body_inertia.dtype, device=dev)
            em.body_subtreemass = ek.array(bs, dtype=em.body_subtreemass.dtype, device=dev)
            em.body_invweight0 = ek.array(bw, dtype=em.body_invweight0.dtype, device=dev)
        else:
            em.body_mass.assign(bm)
            em.body_inertia.assign(bi)
        mujoco_ektro.set_const(em, ed)

    def zero_velocities(self, env_ids: Any = None) -> None:
        if self.is_static or self.root_body_path is None:
            return
        solver = self.world.physics._rigid_solver
        if solver is None:
            return
        ids = self._ids(env_ids)
        mj = solver.mujoco_model

        qvel = ektro_to_torch(solver.runtime.ektro_data.qvel)
        norm_root = self.root_body_path.lstrip("/")
        for j in range(int(mj.njnt)):
            if int(mj.jnt_type[j]) != 0:
                continue
            body_id = int(mj.jnt_bodyid[j])
            bname = str(mj.body(body_id).name).lstrip("/")
            if bname == norm_root or norm_root.endswith("/" + bname) or bname.endswith("/" + norm_root):
                vadr = int(mj.jnt_dofadr[j])
                row_idx = torch.as_tensor(ids, dtype=torch.long, device=qvel.device)
                qvel[row_idx, vadr : vadr + 6] = 0.0
                write_back(solver.runtime.ektro_data.qvel, qvel)
                return

    def get_surface_poses(self, env_ids: Any = None) -> Pose:
        if not self.has_surface or self._surface_local is None:
            raise ValueError(f"Actor {self.name!r} has no surface metadata")
        ids = self._ids(env_ids)
        base = self.get_poses(ids, frame="env").to_transformation_matrix()
        surf = self._surface_local.to_transformation_matrix()[list(ids)].to(base.device, base.dtype)
        return Pose.from_matrix(base @ surf)

    def get_points(self, point_type: str, *, env_ids: Any = None, frame: str = "world", mode: str | None = None):
        frame = {"local": "env"}.get(mode, mode) if mode is not None else frame
        ids = self._ids(env_ids)
        if point_type not in self.POINTS:
            raise ValueError(f"Unknown point type {point_type!r}")
        if frame not in ("actor", "world", "env"):
            raise ValueError("Point frame must be actor, world, or env")
        rows: list[torch.Tensor] = []
        origins = self.world.env_origins.to(self.world.device)
        for env in ids:
            mats = self._resource_points[env].get(point_type, torch.empty((0, 4, 4), dtype=torch.float32)).clone()
            bases = self._resource_point_bases[env].get(point_type, ())
            n_pts = int(mats.shape[0])
            if n_pts == 0:
                rows.append(torch.empty((0, 7), dtype=torch.float32, device=self.world.device))
                continue
            mats[..., :3, 3] *= self.scale.to(mats)
            has_link_bases = self.is_articulation and any(b is not None for b in bases)
            if has_link_bases:
                link_cache: dict[str, torch.Tensor] = {}
                transforms_list: list[torch.Tensor] = []
                for idx in range(n_pts):
                    bname = bases[idx] if idx < len(bases) else None
                    if bname is not None and bname in self._link_map:
                        if bname not in link_cache:
                            link_cache[bname] = self.get_link_poses(bname, env_ids=(env,), frame="world").to_transformation_matrix()[0]
                        parent_m = link_cache[bname]
                    else:
                        if "__root__" not in link_cache:
                            link_cache["__root__"] = self.get_poses((env,), frame="world").to_transformation_matrix()[0]
                        parent_m = link_cache["__root__"]
                    transforms_list.append(parent_m @ mats[idx].to(parent_m))
                transforms = torch.stack(transforms_list, dim=0)
                if frame == "actor":
                    root_inv = torch.linalg.inv(self.get_poses((env,), frame="world").to_transformation_matrix()[0])
                    transforms = root_inv @ transforms
                elif frame == "env":
                    transforms = transforms.clone()
                    transforms[..., :3, 3] -= origins[env].to(transforms)
            elif frame == "actor":
                transforms = mats.to(self.world.device)
            else:
                root = self.get_poses((env,), frame="world").to_transformation_matrix()[0]
                transforms = root @ mats.to(root)
                if frame == "env":
                    transforms = transforms.clone()
                    transforms[..., :3, 3] -= origins[env].to(transforms)
            rows.append(Pose.from_matrix(transforms)[:])
        values, starts = _pack_rows(rows)
        return Pose(values), starts

    def particles(self, env_ids: Any = None) -> torch.Tensor:
        """Return packed soft positions as ``[selected_env, particles, 3]`` on device."""

        if getattr(self.entity, "kind", None) != "soft":
            raise ValueError(f"Actor {self.name!r} is not deformable")

        ids = self._ids(env_ids)
        values = ektro_to_torch(self.world.physics.soft_positions_array(self.name))
        return values.index_select(
            0,
            torch.tensor(ids, dtype=torch.long, device=values.device),
        )

    def velocities(self, env_ids: Any = None) -> torch.Tensor:
        """Return packed soft velocities as ``[selected_env, particles, 3]``."""

        if getattr(self.entity, "kind", None) != "soft":
            raise ValueError(f"Actor {self.name!r} is not deformable")

        ids = self._ids(env_ids)
        values = ektro_to_torch(self.world.physics.soft_velocities_array(self.name))
        return values.index_select(
            0,
            torch.tensor(ids, dtype=torch.long, device=values.device),
        )

    def attach(self, interaction: AttachParticles) -> None:
        """Create this actor's named XPBD particle attachment."""

        if getattr(self.entity, "kind", None) != "soft":
            raise TypeError(f"Actor {self.name!r} does not support particle attachments")
        self.world._add_xpbd_attachment(
            actor_name=self.name,
            name=interaction.name,
            parent_link=interaction.parent_link,
            particle_ids=interaction.particle_ids,
            env_ids=self._ids(interaction.env_ids),
        )

    def release(self, interaction: ReleaseParticles) -> None:
        """Release one named XPBD particle attachment."""

        if getattr(self.entity, "kind", None) != "soft":
            raise TypeError(f"Actor {self.name!r} does not support particle attachments")
        self.world._remove_xpbd_attachment(
            actor_name=self.name,
            name=interaction.name,
            env_ids=self._ids(interaction.env_ids),
        )




class _LambdaSimFluidActor:
    """Actor facade backed by a LambdaSim DFSPH ParticleEntity."""

    POINTS = ()

    def __init__(
        self,
        *,
        world: "LambdaSimWorld",
        cfg: Any,
        entity: Any,
        particle_count: int,
        material_ids: tuple[str, ...],
        appearance_ids: tuple[str, ...],
        particle_size_m: float,
        rest_density: float,
    ) -> None:
        self.world = world
        self.cfg = cfg
        self.name = cfg.name
        self.entity = entity
        self.native = entity
        self.is_initialized = True
        self.is_static = False
        self.is_articulation = False
        self.is_kinematic = False
        self.has_surface = False
        self.present_env_ids = tuple(range(world.num_envs))
        self.scale = torch.tensor((1.0, 1.0, 1.0), dtype=torch.float32)
        self.bbox = torch.zeros((world.num_envs, 2, 3), dtype=torch.float32)
        self.particle_count = int(particle_count)
        self.material_ids = tuple(material_ids)
        self.appearance_ids = tuple(appearance_ids)
        self.particle_size_m = float(particle_size_m)
        self.geometric_volume_ml = tuple((self.particle_size_m ** 3) * 1.0e6 for _ in self.material_ids)
        self.solver_volume_ml = tuple(0.8 * (self.particle_size_m ** 3) * 1.0e6 for _ in self.material_ids)
        self.particle_mass_kg = tuple(0.8 * float(rest_density) * (self.particle_size_m ** 3) for _ in self.material_ids)

    def _ids(self, env_ids: Any) -> tuple[int, ...]:
        if env_ids is None:
            return tuple(range(self.world.num_envs))
        if isinstance(env_ids, torch.Tensor):
            return tuple(int(v) for v in env_ids.tolist())
        return tuple(int(v) for v in env_ids)

    def particles(self, env_ids: Any = None, *, velocities: bool = False) -> torch.Tensor:

        arr = (
            self.world.physics.particle_velocities_array(self.name)
            if velocities
            else self.world.physics.particle_positions_array(self.name)
        )
        t = ektro_to_torch(arr).reshape(self.world.num_envs, self.particle_count, 3)
        ids = self._ids(env_ids)
        if ids == tuple(range(self.world.num_envs)):
            return t.clone()
        return t[list(ids)].clone()

    def get_poses(self, env_ids: Any = None, *, frame: str = "world") -> Pose:
        ids = self._ids(env_ids)
        centers = self.particles(ids).mean(dim=1)
        if frame == "world":
            centers = centers + self.world.env_origins.to(centers.device)[list(ids)]
        elif frame != "env":
            raise ValueError(f"Unsupported frame: {frame!r}")
        quats = torch.zeros((len(centers), 4), device=centers.device, dtype=centers.dtype)
        quats[:, 3] = 1.0
        return Pose(torch.cat((centers, quats), dim=-1), device=centers.device)

    def set_poses(self, pose: Pose, env_ids: Any = None, *, frame: str = "world") -> None:
        del pose, env_ids, frame
        raise TypeError("Fluid has no rigid pose; reset its population through the engine")

    def zero_velocities(self, env_ids: Any = None) -> None:
        del env_ids

    def describe(self) -> dict[str, Any]:
        return {
            "type": "fluid",
            "solver": self.cfg.solver,
            "container": self.cfg.container,
            "support_surface": self.cfg.support_surface,
            "material": self.material_ids,
            "appearance_material": self.appearance_ids,
            "rigid_feedback": False,
            "particle_count": self.particle_count,
            "particle_volume_ml": self.geometric_volume_ml,
            "solver_particle_volume_ml": self.solver_volume_ml,
            "particle_mass_kg": self.particle_mass_kg,
        }


class _LambdaSimActorManager:
    """ObservationSource & container for rigid actors in LambdaSimWorld."""

    def __init__(self, world: "LambdaSimWorld") -> None:
        self.world = world
        self.cfg = world.cfg.actor_manager
        self._actors: dict[str, _LambdaSimActor] = {}

    def register(self, actor: _LambdaSimActor) -> None:
        self._actors[actor.name] = actor

    def get(self, name: str) -> _LambdaSimActor:
        return self._actors[name]

    def values(self) -> tuple[_LambdaSimActor, ...]:
        return tuple(self._actors.values())

    def items(self):
        return tuple(self._actors.items())

    def __contains__(self, name: str) -> bool:
        return name in self._actors

    def __getitem__(self, name: str) -> _LambdaSimActor:
        return self._actors[name]

    def __iter__(self) -> Iterator[_LambdaSimActor]:
        return iter(self._actors.values())

    def __len__(self) -> int:
        return len(self._actors)

    def descriptions(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, actor in self._actors.items():
            desc = actor.describe()
            if desc is not None:
                out[name] = desc
        return out

    def available_keys(self) -> tuple[str, ...]:
        keys: list[str] = []
        for name, actor in self._actors.items():
            keys.extend((f"{name}/pose", f"{name}/exists"))
            for kind in actor.POINTS:
                for frame in ("actor", "env", "world"):
                    keys.append(f"{name}/point/{kind}/{frame}")
            if actor.has_surface:
                keys.append(f"{name}/surface_pose")
            if actor.is_articulation:
                keys.extend((f"{name}/qpos", f"{name}/qvel", f"{name}/qlimits"))
                for link in actor.link_names:
                    keys.append(f"{name}/link/{link}/pose")
            if getattr(actor.entity, "kind", None) == "soft" or isinstance(actor, _LambdaSimFluidActor):
                keys.extend(
                    (
                        f"{name}/particles/env",
                        f"{name}/particle_velocities/env",
                    )
                )
        return tuple(keys)

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        pass

    def read_observation(self, key: str, *, env_ids: Any = None) -> Any:
        parts = key.split("/")
        name = parts[0]
        actor = self._actors[name]
        rest = parts[1:]
        if rest == ["exists"]:
            result = torch.zeros(self.world.num_envs, dtype=torch.bool, device=self.world.device)
            result[list(actor.present_env_ids)] = True
            return result if env_ids is None else result[list(env_ids)]
        if rest == ["pose"] or rest == ["pose", "env"]:
            return actor.get_poses(env_ids, frame="env")[:]
        if rest == ["pose", "world"]:
            return actor.get_poses(env_ids, frame="world")[:]
        if rest == ["surface_pose"]:
            return actor.get_surface_poses(env_ids)[:]
        if rest == ["qpos"]:
            return actor.get_qpos(env_ids)
        if rest == ["qvel"]:
            return actor.get_qvel(env_ids)
        if rest == ["qlimits"]:
            return actor.get_qlimits(env_ids)
        if len(rest) == 3 and rest[0] == "link" and rest[2] == "pose":
            return actor.get_link_poses(rest[1], env_ids=env_ids, frame="env")[:]
        if len(rest) == 4 and rest[0] == "link" and rest[2] == "pose":
            return actor.get_link_poses(rest[1], env_ids=env_ids, frame=rest[3])[:]
        if rest == ["particles", "env"] and isinstance(actor, _LambdaSimFluidActor):
            return actor.particles(env_ids, velocities=False)
        if rest == ["particle_velocities", "env"] and isinstance(actor, _LambdaSimFluidActor):
            return actor.particles(env_ids, velocities=True)
        if len(rest) == 2 and rest[0] == "point":
            return actor.get_points(rest[1], env_ids=env_ids, frame="env")
        if len(rest) == 3 and rest[0] == "point":
            return actor.get_points(rest[1], env_ids=env_ids, frame=rest[2])
        if rest == ["particles", "env"]:
            return actor.particles(env_ids)
        if rest == ["particle_velocities", "env"]:
            return actor.velocities(env_ids)
        raise KeyError(f"Unsupported actor observation key: {key!r}")

    def apply_interaction(self, interaction: Any) -> bool:
        """Apply particle attachments owned by this actor manager."""

        actor = self._actors.get(interaction.target)
        if actor is None:
            return False
        if isinstance(interaction, AttachParticles):
            actor.attach(interaction)
            return True
        if isinstance(interaction, ReleaseParticles):
            actor.release(interaction)
            return True
        return False

    def update(self, dt: float) -> None:
        pass

    def reset(self, env_ids: Any = None) -> None:
        pass


class _LambdaSimChassisController:
    """Batched mobile chassis controller for LambdaSim floating-root robots.

    Mirrors roboevolve.scene.robot.controller.mobile.ChassisController semantics:
    one-control-frame lease, planar POSE targets, holonomic / differential velocity
    ramping, and direct root velocity write to the floating base free joint.
    """

    def __init__(
        self,
        robot: "_LambdaSimRobot",
        *,
        max_linear: float = 0.22,
        max_angular: float = 0.7,
        min_linear: float = 0.035,
        min_angular: float = 0.15,
        linear_acceleration: float = 0.4,
        angular_acceleration: float = 1.4,
        position_tolerance: float = 0.015,
        yaw_tolerance: float = 0.025,
        holonomic: bool = False,
        chassis_deadband: Sequence[float] | None = None,
    ) -> None:
        self.robot = robot
        self.holonomic = bool(holonomic)
        self.max_linear = float(max_linear)
        self.max_angular = float(max_angular)
        self.min_linear = float(min_linear)
        self.min_angular = float(min_angular)
        self.linear_acceleration = float(linear_acceleration)
        self.angular_acceleration = float(angular_acceleration)
        self.position_tolerance = float(position_tolerance)
        self.yaw_tolerance = float(yaw_tolerance)
        if chassis_deadband is not None:
            if len(chassis_deadband) != 2:
                raise ValueError('chassis_deadband requires [linear, angular]')
            self.chassis_deadband: tuple[float, float] | None = (float(chassis_deadband[0]), float(chassis_deadband[1]))
        else:
            self.chassis_deadband = None
        self.target = self.pose().clone()
        self._kinematic_pose = self._planar_pose(self.pose())
        self._last_world_vel = self.target.new_zeros((len(self.target), 6))
        self.command = self.target.new_zeros((len(self.target), 3 if self.holonomic else 2))
        self.renewed = torch.zeros(len(self.target), dtype=torch.bool, device=self.target.device)
        self.position_arrived = torch.zeros_like(self.renewed)
        self.twist = torch.zeros_like(self.command)
        self.twist_active = torch.zeros_like(self.renewed)

    @classmethod
    def _planar_pose(cls, pose: torch.Tensor) -> torch.Tensor:
        out = pose.clone()
        out[:, 2] = 0.0
        half = 0.5 * cls._yaw(out)
        out[:, 3] = 0.0
        out[:, 4] = 0.0
        out[:, 5] = torch.sin(half)
        out[:, 6] = torch.cos(half)
        return out

    @staticmethod
    def _yaw(pose: torch.Tensor) -> torch.Tensor:
        x, y, z, w = pose[..., 3:].unbind(-1)
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @staticmethod
    def _wrap(angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def pose(self) -> torch.Tensor:
        return self.robot.get_root_pose(frame="env")

    def velocity(self) -> torch.Tensor:
        return self.robot.get_root_velocity()

    def set_target(self, target: torch.Tensor, mask: torch.Tensor | None = None, env_ids: Any = None) -> None:
        ids_tuple = tuple(range(len(self.target))) if env_ids is None else tuple(int(e) for e in env_ids)
        ids = torch.as_tensor(ids_tuple, dtype=torch.long, device=self.target.device)
        if not isinstance(target, torch.Tensor):
            raise TypeError("chassis target must be a Tensor")
        target = target.to(self.target)
        if target.ndim == 1:
            target = target.unsqueeze(0).expand(len(ids), -1)
        if target.shape != (len(ids), 7) or not torch.isfinite(target).all():
            raise ValueError("chassis pose requires finite [env, 7]")
        if mask is None:
            active = torch.ones((len(ids),), dtype=torch.bool, device=self.target.device)
        else:
            valid = mask.to(device=self.target.device, dtype=torch.bool)
            if valid.ndim == 1:
                valid = valid.unsqueeze(0).expand(len(ids), -1)
            if not torch.equal(valid, valid[:, :1].expand_as(valid)):
                raise ValueError("chassis pose mask must select whole poses")
            active = valid[:, 0]
        if bool(active.any()):
            if (
                not torch.allclose(
                    torch.linalg.vector_norm(target[active, 3:], dim=-1),
                    target.new_ones(int(active.sum())),
                    atol=1e-4,
                    rtol=0,
                )
                or bool((target[active, 3:5].abs() > 1e-4).any())
            ):
                raise ValueError("chassis targets require normalized planar xyzw rotation")
            target = target.clone()
            target[active, 2] = self.pose()[ids[active], 2]
            changed = (self.target[ids[active], :2] - target[active, :2]).abs().amax(dim=1) > 1e-6
            self.position_arrived[ids[active][changed]] = False
            self.target[ids[active]] = target[active]
            self.renewed[ids[active]] = True
            self.twist_active[ids[active]] = False

    def set_twist(self, rates, mask, env_ids):
        """Apply a policy's forward and yaw velocities for one control frame."""
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.command.device)
        rates = rates.to(self.command)
        if mask is not None:
            active = mask.to(device=ids.device, dtype=torch.bool).all(dim=-1)
            ids, rates = ids[active], rates[active]
        limits = rates.new_tensor([self.max_linear, self.max_angular])
        self.twist[ids, 0], self.twist[ids, -1] = rates.clamp(-limits, limits).unbind(-1)
        self.twist_active[ids] = True
        self.renewed[ids] = False

    def step(self, dt: float) -> None:
        pose = self.pose()
        heading = self._yaw(pose)
        delta = self.target[:, :2] - pose[:, :2]
        distance = torch.linalg.vector_norm(delta, dim=1)
        bearing = self._wrap(torch.atan2(delta[:, 1], delta[:, 0]) - heading)
        reverse = bearing.abs() > math.pi / 2.0
        error = torch.where(reverse, self._wrap(bearing + math.pi), bearing)
        arrived = torch.where(
            self.position_arrived,
            distance <= self.position_tolerance,
            distance <= self.position_tolerance * 0.5,
        )
        self.position_arrived = torch.where(self.twist_active.any() & ~self.renewed, self.position_arrived, arrived)
        goal_heading = self._yaw(self.target)
        final_turn = self._wrap(goal_heading - heading)
        lateral = (delta[:, 1] * goal_heading.cos() - delta[:, 0] * goal_heading.sin()).abs()
        straight = (lateral < self.position_tolerance / 3.0) & (final_turn.abs() <= self.yaw_tolerance)
        use_heading = arrived | straight | self.holonomic
        angle = torch.where(use_heading, final_turn, error)
        speed = (0.8 * distance).clamp(self.min_linear, self.max_linear)
        turn = angle.sign() * (2.0 * angle.abs()).clamp(self.min_angular, self.max_angular)
        turn = torch.where(use_heading & (angle.abs() <= self.yaw_tolerance * 0.5), 0.0, turn)
        if self.holonomic:
            direction = torch.nn.functional.normalize(delta, dim=1)
            linear = torch.where(arrived[:, None], 0.0, direction * speed[:, None])
            c, s = heading.cos(), heading.sin()
            desired = torch.stack(
                (c * linear[:, 0] + s * linear[:, 1], -s * linear[:, 0] + c * linear[:, 1], turn),
                dim=1,
            )
            change = desired - self.command
            norm = change[:, :2].norm(dim=1, keepdim=True)
            change[:, :2] *= (self.linear_acceleration * dt / norm.clamp_min(1e-8)).clamp_max(1.0)
            change[:, 2].clamp_(-self.angular_acceleration * dt, self.angular_acceleration * dt)
            self.command += change
        else:
            speed = torch.where(reverse, -speed, speed)
            speed = torch.where(arrived | (angle.abs() > 0.35), 0.0, speed)
            desired = torch.stack((speed, turn), dim=1)
            limits = self.command.new_tensor([self.linear_acceleration, self.angular_acceleration]) * dt
            self.command += (desired - self.command).clamp(-limits, limits)
        self.command[~self.renewed] = 0.0
        self.command[self.twist_active] = self.twist[self.twist_active]
        self.twist_active.zero_()
        self.write_velocity(self.command)
        self.renewed.zero_()

    def write_velocity(self, command: torch.Tensor) -> None:
        if self.chassis_deadband is not None:
            db_v, db_w = self.chassis_deadband
            command = command.clone()
            if db_v > 0.0:
                command[:, 0] = torch.where(command[:, 0].abs() < db_v, torch.zeros_like(command[:, 0]), command[:, 0])
            if db_w > 0.0:
                command[:, -1] = torch.where(command[:, -1].abs() < db_w, torch.zeros_like(command[:, -1]), command[:, -1])
        pose = self.pose()
        heading = self._yaw(pose)
        velocity = self.velocity().clone()
        lateral = command[:, 1] if self.holonomic else 0.0
        vx = command[:, 0] * torch.cos(heading) - lateral * torch.sin(heading)
        vy = command[:, 0] * torch.sin(heading) + lateral * torch.cos(heading)
        wz = command[:, -1]
        velocity[:, 0] = vx
        velocity[:, 1] = vy
        velocity[:, 2] = 0.0
        velocity[:, 3] = 0.0
        velocity[:, 4] = 0.0
        velocity[:, 5] = wz
        self._last_world_vel = velocity.clone()
        self.robot.set_root_velocity(velocity)

    def apply_planar_kinematic_step(self, dt: float) -> None:
        """Set commanded planar velocity before physics substeps; let MuJoCo integrate smoothly."""
        self.robot.set_root_velocity(self._last_world_vel)

    def reanchor_post_step(self) -> None:
        """Clamp root pose to the ground plane (z=0, roll=pitch=0) while preserving contact-resolved (x, y, yaw)."""
        cur = self.pose()
        self._kinematic_pose = self._planar_pose(cur)
        if float(cur[:, 2].abs().max().item()) > 1e-4 or float(cur[:, 3:5].abs().max().item()) > 1e-4:
            self.robot.world.physics.set_free_joint_pose(self.robot.name, self._kinematic_pose, defer_forward=False)
        self.robot.set_root_velocity(self._last_world_vel)

    def reset(self, env_ids: Any = None) -> None:
        ids_tuple = tuple(range(len(self.target))) if env_ids is None else tuple(int(e) for e in env_ids)
        ids = torch.as_tensor(ids_tuple, dtype=torch.long, device=self.target.device)
        cur = self._planar_pose(self.pose())
        self.target[ids] = cur[ids]
        self._kinematic_pose[ids] = cur[ids]
        self._last_world_vel[ids] = 0.0
        self.command[ids] = 0.0
        self.renewed[ids] = False
        self.twist_active[ids] = False
        self.position_arrived[ids] = False


class _LambdaSimRobot:
    """Robot facade backed by a LambdaSim articulated RigidEntity."""

    def __init__(
        self,
        *,
        world: "LambdaSimWorld",
        cfg: Any,
        entity: Any,
        root_pose_env: torch.Tensor,
        bbox: torch.Tensor,
        is_mobile: bool = False,
    ) -> None:
        self.world = world
        self.cfg = cfg
        self.name = cfg.name
        self.entity = entity
        self.native = entity
        self.is_mobile = bool(is_mobile)
        self.joint_names = tuple(cfg.joint_names)
        self._root_pose_env = root_pose_env.to(device=world.device, dtype=torch.float32).clone()
        self.bbox = bbox.clone()
        self._link_map: dict[str, str] = {}
        self.root_body_path: str | None = None
        if getattr(entity, "link_paths", None):
            self.root_body_path = entity.link_paths[0]
        # Different robots can have identically named camera links. Resolve
        # collapsed links against this robot's source paths before using short names.
        link_paths = list(getattr(entity, "link_paths", ()))
        aliases = world.physics.body_alias_map
        if aliases:
            domain = entity.geo_domain
            for i in range(domain.num_xform_nodes()):
                path = domain.get_xform_node(i).path
                if path in aliases:
                    link_paths.append(path)
        for lpath in link_paths:
            norm = lpath.lstrip("/")
            short = norm.rsplit("/", 1)[-1]
            self._link_map[lpath] = lpath
            self._link_map[norm] = lpath
            self._link_map.setdefault(short, lpath)
        self._qlimits = world.physics.get_joint_limits(self.joint_names)  # [D, 2]
        self.target_qpos = world.physics.get_joint_positions(self.joint_names).clone()
        self.target_qvel = torch.zeros_like(self.target_qpos)

        # Detect floating root free-joint dof index for mobile robots
        self._root_free_vadr: int | None = None
        if self.is_mobile and self.root_body_path is not None:
            solver = world.physics._rigid_solver
            if solver is not None:
                mj = solver.mujoco_model
                nr = self.root_body_path.lstrip("/")
                for j in range(int(mj.njnt)):
                    if int(mj.jnt_type[j]) == 0:
                        bid = int(mj.jnt_bodyid[j])
                        bname = str(mj.body(bid).name).lstrip("/")
                        if bname == nr or nr.endswith("/" + bname) or bname.endswith("/" + nr):
                            self._root_free_vadr = int(mj.jnt_dofadr[j])
                            break

        self.chassis_controller: _LambdaSimChassisController | None = None
        mb = (cfg.metadata or {}).get("mobile_base")
        if self.is_mobile or isinstance(mb, Mapping):
            ctrl_opts = dict((mb or {}).get("control") or {}) if isinstance(mb, Mapping) else {}
            valid_keys = {
                "max_linear", "max_angular", "min_linear", "min_angular",
                "linear_acceleration", "angular_acceleration",
                "position_tolerance", "yaw_tolerance", "holonomic",
            }
            filtered = {k: v for k, v in ctrl_opts.items() if k in valid_keys}
            rov = (world.cfg.sim.robot_overrides or {}).get(cfg.name) or (world.cfg.sim.robot_overrides or {}).get((cfg.metadata or {}).get("embodiment", "")) or {}
            if isinstance(rov, Mapping) and rov.get("chassis_deadband") is not None:
                filtered["chassis_deadband"] = rov["chassis_deadband"]
            self.chassis_controller = _LambdaSimChassisController(self, **filtered)

    def resolve_link(self, link_name: str) -> str:
        if link_name in self._link_map:
            return self._link_map[link_name]
        return link_name

    def get_root_pose(self, env_ids: Any = None, *, frame: str = "env") -> torch.Tensor:
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        if self._root_free_vadr is not None and self.root_body_path is not None:
            return self.world.physics.get_body_poses(self.root_body_path, env_ids=ids, frame=frame)
        vals = self._root_pose_env[list(ids)].clone()
        if frame == "world":
            vals[:, :3] = vals[:, :3] + self.world.env_origins.to(vals.device)[list(ids)]
        return vals

    def set_root_pose(self, pose: Pose, env_ids: Any = None, *, frame: str = "env") -> None:
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        vals = pose[:].to(device=self.world.device, dtype=torch.float32).clone()
        if vals.shape[0] == 1 and len(ids) > 1:
            vals = vals.expand(len(ids), 7).clone()
        if frame == "world":
            vals[:, :3] = vals[:, :3] - self.world.env_origins.to(vals.device)[list(ids)]
        self._root_pose_env[list(ids)] = vals
        if self._root_free_vadr is not None:
            self.world.physics.set_free_joint_pose(self.name, vals, env_ids=ids, defer_forward=False)
            self.set_root_velocity(torch.zeros((len(ids), 6), dtype=torch.float32, device=self.world.device), env_ids=ids)
            if self.chassis_controller is not None:
                self.chassis_controller.reset(ids)

    def get_root_velocity(self, env_ids: Any = None) -> torch.Tensor:
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        if self._root_free_vadr is None:
            return torch.zeros((len(ids), 6), dtype=torch.float32, device=self.world.device)
        solver = self.world.physics._rigid_solver
        if solver is None:
            return torch.zeros((len(ids), 6), dtype=torch.float32, device=self.world.device)

        qvel = ektro_to_torch(solver.runtime.ektro_data.qvel)
        row_idx = torch.as_tensor(ids, dtype=torch.long, device=qvel.device)
        vadr = self._root_free_vadr
        return qvel.index_select(0, row_idx)[:, vadr : vadr + 6].clone()

    def set_root_velocity(self, velocity: torch.Tensor, env_ids: Any = None) -> None:
        if self._root_free_vadr is None:
            return
        solver = self.world.physics._rigid_solver
        if solver is None:
            return

        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        qvel = ektro_to_torch(solver.runtime.ektro_data.qvel)
        val = velocity.to(device=qvel.device, dtype=torch.float32)
        row_idx = torch.as_tensor(ids, dtype=torch.long, device=qvel.device)
        vadr = self._root_free_vadr
        qvel[row_idx, vadr : vadr + 6] = val
        write_back(solver.runtime.ektro_data.qvel, qvel)

    def get_link_pose(self, link_name: str, env_ids: Any = None, *, frame: str = "env") -> torch.Tensor:
        bpath = self.resolve_link(link_name)
        return self.world.physics.get_body_poses(bpath, env_ids=env_ids, frame=frame)

    def apply_action(self, command: ActionCommand, *, substep: int = 0) -> None:
        chassis_group = command.group("chassis")
        if chassis_group is not None:
            if self.chassis_controller is None:
                raise RuntimeError(f"Robot {self.name!r} has no chassis controller")
            if chassis_group.action_type not in (ActionType.POSE, ActionType.TWIST):
                raise ValueError(f"Unsupported chassis ActionType: {chassis_group.action_type!r}")
            cvals = chassis_group.values
            if cvals.ndim == 1:
                cstep = cvals.unsqueeze(0).expand(len(command.envs), -1)
            elif cvals.ndim == 2:
                idx = min(substep, cvals.shape[0] - 1)
                cstep = cvals[idx].unsqueeze(0).expand(len(command.envs), -1)
            else:
                idx = min(substep, cvals.shape[0] - 1)
                cstep = cvals[idx]
            cmask = chassis_group.mask
            if cmask is not None:
                if cmask.ndim == 1:
                    cmstep = cmask.unsqueeze(0).expand(len(command.envs), -1)
                elif cmask.ndim == 2:
                    idx = min(substep, cmask.shape[0] - 1)
                    cmstep = cmask[idx].unsqueeze(0).expand(len(command.envs), -1)
                else:
                    idx = min(substep, cmask.shape[0] - 1)
                    cmstep = cmask[idx]
            else:
                cmstep = None
            if chassis_group.action_type == ActionType.TWIST:
                self.chassis_controller.set_twist(cstep, cmstep, command.envs)
            else:
                self.chassis_controller.set_target(cstep, mask=cmstep, env_ids=command.envs)

        group = command.group("joint")
        if group is None:
            return
        values = group.values
        if values.ndim == 1:
            step_vals = values.unsqueeze(0).expand(len(command.envs), -1)
        elif values.ndim == 2:
            idx = min(substep, values.shape[0] - 1)
            step_vals = values[idx].unsqueeze(0).expand(len(command.envs), -1)
        else:
            idx = min(substep, values.shape[0] - 1)
            step_vals = values[idx]
        step_vals = step_vals.to(device=self.world.device, dtype=torch.float32)

        mask = group.mask
        if mask is not None:
            if mask.ndim == 1:
                step_mask = mask.unsqueeze(0).expand(len(command.envs), -1)
            elif mask.ndim == 2:
                idx = min(substep, mask.shape[0] - 1)
                step_mask = mask[idx].unsqueeze(0).expand(len(command.envs), -1)
            else:
                idx = min(substep, mask.shape[0] - 1)
                step_mask = mask[idx]
            step_mask = step_mask.to(device=self.world.device, dtype=torch.bool)
        else:
            step_mask = None

        env_list = list(command.envs)
        if group.action_type == ActionType.QPOS:
            if command.set_state:
                base = self.world.physics.get_joint_positions(self.joint_names, env_ids=command.envs)
                merged = torch.where(step_mask, step_vals, base) if step_mask is not None else step_vals
                self.world.physics.set_joint_positions(self.joint_names, merged, env_ids=command.envs, sync_targets=True)
                self.target_qpos[env_list] = merged
            else:
                base = self.target_qpos[env_list]
                merged = torch.where(step_mask, step_vals, base) if step_mask is not None else step_vals
                self.world.physics.set_joint_targets(self.joint_names, merged, env_ids=command.envs)
                self.target_qpos[env_list] = merged
        elif group.action_type == ActionType.QVEL:
            base = self.target_qvel[env_list]
            merged = torch.where(step_mask, step_vals, base) if step_mask is not None else step_vals
            self.world.physics.set_joint_velocities(self.joint_names, merged, env_ids=command.envs)
            self.target_qvel[env_list] = merged
        else:
            raise ValueError(f"Unsupported ActionType on LambdaSimRobot: {group.action_type!r}")


class _LambdaSimRobotManager:
    """ObservationSource & action target for robots in LambdaSimWorld."""

    def __init__(self, world: "LambdaSimWorld") -> None:
        self.world = world
        self.cfg = world.cfg.robot_manager
        self._robots: dict[str, _LambdaSimRobot] = {}
        self._origin_poses: dict[str, torch.Tensor] = {}

    def record_origins(self) -> None:
        for name, robot in self._robots.items():
            for arm in (robot.cfg.metadata.get("manipulation") or {}).values():
                ee_link = arm.get("ee_link")
                if ee_link:
                    key = f"{name}/link/{ee_link}/origin_pose"
                    self._origin_poses[key] = robot.get_link_pose(ee_link, frame="env").clone()

    def register(self, robot: _LambdaSimRobot) -> None:
        self._robots[robot.name] = robot

    def get(self, name: str) -> _LambdaSimRobot:
        return self._robots[name]

    def values(self) -> tuple[_LambdaSimRobot, ...]:
        return tuple(self._robots.values())

    def items(self):
        return tuple(self._robots.items())

    def __contains__(self, name: str) -> bool:
        return name in self._robots

    def __getitem__(self, name: str) -> _LambdaSimRobot:
        return self._robots[name]

    def __iter__(self) -> Iterator[_LambdaSimRobot]:
        return iter(self._robots.values())

    def descriptions(self) -> dict[str, Any]:
        return {name: robot.cfg.describe() for name, robot in self._robots.items()}

    def available_keys(self) -> tuple[str, ...]:
        fields = ("qpos", "qvel", "effort", "qlimits", "origin/env", "target_qpos", "target_qvel")
        keys: list[str] = [f"{name}/{field}" for name in self._robots for field in fields]
        for name, robot in self._robots.items():
            for arm in (robot.cfg.metadata.get("manipulation") or {}).values():
                for field in ("base_link", "ee_link"):
                    if arm.get(field):
                        keys.append(f"{name}/link/{arm[field]}/pose")
            for group in robot.cfg.control_groups:
                opts = {} if group.planner is None else group.planner.options
                if opts.get("base_link"):
                    keys.append(f"{name}/link/{opts['base_link']}/pose")
            if robot.chassis_controller is not None:
                keys.extend(f"{name}/chassis/{f}" for f in ("pose", "velocity", "command", "target_pose"))
        keys.extend(self._origin_poses)
        return tuple(dict.fromkeys(keys))

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        pass

    def read_observation(self, key: str, *, env_ids: Any = None) -> Any:
        parts = key.split("/")
        name = parts[0]
        robot = self._robots[name]
        rest = parts[1:]
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        if rest == ["qpos"]:
            return self.world.physics.get_joint_positions(robot.joint_names, env_ids=ids)
        if rest == ["qvel"]:
            return self.world.physics.get_joint_velocities(robot.joint_names, env_ids=ids)
        if rest == ["effort"]:
            return torch.zeros((len(ids), len(robot.joint_names)), dtype=torch.float32, device=self.world.device)
        if rest == ["qlimits"]:
            return robot._qlimits.unsqueeze(0).expand(len(ids), -1, -1).clone()
        if rest == ["origin", "env"]:
            return robot.get_root_pose(ids, frame="env")
        if rest == ["target_qpos"]:
            return robot.target_qpos[list(ids)].clone()
        if rest == ["target_qvel"]:
            return robot.target_qvel[list(ids)].clone()
        if len(rest) == 2 and rest[0] == "chassis":
            ctrl = robot.chassis_controller
            if ctrl is None:
                raise KeyError(f"Robot {name!r} has no chassis controller")
            idx_t = torch.as_tensor(ids, dtype=torch.long, device=self.world.device)
            if rest[1] == "pose":
                return ctrl.pose().index_select(0, idx_t)
            if rest[1] == "velocity":
                return ctrl.velocity().index_select(0, idx_t)
            if rest[1] == "command":
                return ctrl.command.index_select(0, idx_t).clone()
            if rest[1] == "target_pose":
                return ctrl.target.index_select(0, idx_t).clone()
        if len(rest) == 3 and rest[0] == "link" and rest[2] == "pose":
            return robot.get_link_pose(rest[1], env_ids=ids, frame="env")
        if key in self._origin_poses:
            return self._origin_poses[key][list(ids)].clone()
        raise KeyError(f"Unsupported robot observation key: {key!r}")

    def apply_action(self, command: ActionCommand, *, substep: int = 0) -> None:
        self._robots[command.robot_name].apply_action(command, substep=substep)

    def pre_physics_step(self, dt: float) -> None:
        for robot in self._robots.values():
            if robot.chassis_controller is not None:
                robot.chassis_controller.step(dt)
                robot.chassis_controller.apply_planar_kinematic_step(dt)

    def update(self, dt: float) -> None:
        for robot in self._robots.values():
            if robot.chassis_controller is not None:
                robot.chassis_controller.reanchor_post_step()

    def reset(self, env_ids: Any = None) -> None:
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        for robot in self._robots.values():
            q = self.world.physics.get_joint_positions(robot.joint_names, env_ids=ids)
            robot.target_qpos[list(ids)] = q
            robot.target_qvel[list(ids)] = 0.0
            if robot.chassis_controller is not None:
                robot.chassis_controller.reset(ids)


class _LambdaSimContactSensor:
    """Native MuJoCo-Ektro contact sensor implementing IsaacLab ContactSensor observation keys."""

    def __init__(
        self,
        *,
        world: "LambdaSimWorld",
        name: str,
        source_prim: str,
        target_prims: Sequence[str],
        fields: Sequence[str] = ("contact_pos_w",),
    ) -> None:
        self.world = world
        self.name = name
        self.source_prim = str(source_prim)
        self.target_prims = tuple(str(t) for t in target_prims)
        self.fields = tuple(fields)
        self._source_body_ids: set[int] = set()
        self._target_body_ids: list[set[int]] = []
        self._resolve_bodies()

    @staticmethod
    def _match_body_ids(mj: Any, pattern: str) -> set[int]:
        import fnmatch
        cleaned = pattern.replace("{ENV_REGEX_NS}/", "").lstrip("/")
        # Strip leading actor/robot namespace prefix if needed (e.g. "laptop/Links/base" -> "Links/base")
        parts = cleaned.split("/")
        prefix = parts[0] if len(parts) > 1 else ""
        tail = "/".join(parts[1:]) if len(parts) > 1 else cleaned
        short = parts[-1]
        matched: set[int] = set()
        for b in range(int(mj.nbody)):
            bname = str(mj.body(b).name).lstrip("/")
            if not bname:
                continue
            bshort = bname.rsplit("/", 1)[-1]
            # Exact / full-path / actor-namespaced match first
            if (
                bname == cleaned
                or bname.endswith("/" + cleaned)
                or fnmatch.fnmatch(bname, cleaned)
            ):
                matched.add(b)
        if matched:
            return matched
        for b in range(int(mj.nbody)):
            bname = str(mj.body(b).name).lstrip("/")
            if not bname:
                continue
            bshort = bname.rsplit("/", 1)[-1]
            # If pattern has an actor prefix (like "cap/..." or "tube/..."), prefer bodies under that prefix
            if prefix and bname.startswith(prefix + "/") and (
                bname.endswith("/" + tail) or bshort == short or fnmatch.fnmatch(bname, prefix + "/*" + short)
            ):
                matched.add(b)
        if matched:
            return matched
        for b in range(int(mj.nbody)):
            bname = str(mj.body(b).name).lstrip("/")
            if not bname:
                continue
            bshort = bname.rsplit("/", 1)[-1]
            if (
                bname.endswith("/" + tail)
                or bname == tail
                or bshort == short
                or fnmatch.fnmatch(bname, "*" + tail)
            ):
                matched.add(b)
        return matched

    def _resolve_bodies(self) -> None:
        solver = self.world.physics._rigid_solver
        if solver is None:
            return
        mj = solver.mujoco_model
        self._source_body_ids = self._match_body_ids(mj, self.source_prim)
        self._target_body_ids = [self._match_body_ids(mj, t) for t in self.target_prims]

    def read_field(self, field: str, env_ids: Any = None) -> torch.Tensor:
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        n_envs = len(ids)
        n_targets = max(1, len(self._target_body_ids))
        dev = self.world.device
        if field == "pos_w":
            out = torch.zeros((n_envs, 1, 3), dtype=torch.float32, device=dev)
            if self._source_body_ids:
                bid = next(iter(self._source_body_ids))
                mj = self.world.physics._rigid_solver.mujoco_model
                bname = str(mj.body(bid).name)
                try:
                    p = self.world.physics.get_body_poses(bname, env_ids=ids, frame="world")
                    out[:, 0, :] = p[:, :3]
                except Exception:
                    pass
            return out

        if field != "contact_pos_w":
            raise KeyError(f"Unsupported contact sensor field {field!r} on {self.name!r}")

        # Output shape [n_envs, 1, n_targets, 3], NaN where no contact
        out = torch.full((n_envs, 1, n_targets, 3), float("nan"), dtype=torch.float32, device=dev)
        solver = self.world.physics._rigid_solver
        if solver is None or not self._source_body_ids:
            return out
        ed = solver.runtime.ektro_data
        mj = solver.mujoco_model
        nacon = int(ed.nacon.numpy().reshape(-1)[0])
        if nacon <= 0:
            return out
        geoms = ed.contact.geom.numpy()[:nacon]
        poss = ed.contact.pos.numpy()[:nacon]
        wids = ed.contact.worldid.numpy()[:nacon]
        geom_bodyid = mj.geom_bodyid
        env_to_row = {e: i for i, e in enumerate(ids)}
        origins_np = self.world.env_origins.detach().cpu().numpy()

        for c in range(nacon):
            wid = int(wids[c])
            row = env_to_row.get(wid)
            if row is None:
                continue
            b0 = int(geom_bodyid[int(geoms[c, 0])])
            b1 = int(geom_bodyid[int(geoms[c, 1])])
            other = None
            if b0 in self._source_body_ids:
                other = b1
            elif b1 in self._source_body_ids:
                other = b0
            if other is None:
                continue
            for ti, tbids in enumerate(self._target_body_ids):
                if other in tbids:
                    wp = poss[c] + origins_np[wid]
                    out[row, 0, ti, 0] = float(wp[0])
                    out[row, 0, ti, 1] = float(wp[1])
                    out[row, 0, ti, 2] = float(wp[2])
        return out


class _LambdaSimPairContactSensor:
    """Native MuJoCo-Ektro pair-count contact sensor (e.g. sensor/screw/contacts -> [N, len(pairs)])."""

    @staticmethod
    def _ref_to_body_pattern(ref: Any) -> str:
        if isinstance(ref, Mapping):
            if "actor" in ref:
                return str(ref["actor"])
            path = str(ref.get("path", ""))
            for link in ("fr_link7", "fr_link8", "fl_link7", "fl_link8"):
                if f"/{link}/" in path or path.endswith(f"/{link}"):
                    return link
            return path.rsplit("/", 1)[-1]
        return str(ref)

    @classmethod
    def _normalize_pairs(cls, pairs: Sequence[Any]) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for item in pairs:
            if isinstance(item, Mapping):
                out.append((cls._ref_to_body_pattern(item["first"]), cls._ref_to_body_pattern(item["second"])))
            else:
                a_pat, b_pat = item
                out.append((cls._ref_to_body_pattern(a_pat), cls._ref_to_body_pattern(b_pat)))
        return out

    def __init__(
        self,
        *,
        world: "LambdaSimWorld",
        name: str,
        pairs: Sequence[Any],
        fields: Sequence[str] = ("contacts",),
    ) -> None:
        self.world = world
        self.name = name
        self.fields = tuple(fields)
        self._pairs: list[tuple[set[int], set[int]]] = []
        norm_pairs = self._normalize_pairs(pairs)
        solver = world.physics._rigid_solver
        if solver is not None:
            mj = solver.mujoco_model
            for a_pat, b_pat in norm_pairs:
                a_ids = _LambdaSimContactSensor._match_body_ids(mj, a_pat)
                b_ids = _LambdaSimContactSensor._match_body_ids(mj, b_pat)
                self._pairs.append((a_ids, b_ids))
        else:
            self._pairs = [(set(), set()) for _ in norm_pairs]

    def read_field(self, field: str, env_ids: Any = None) -> torch.Tensor:
        if field not in self.fields:
            raise KeyError(f"Unsupported pair contact sensor field {field!r} on {self.name!r}")
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        out = torch.zeros((len(ids), len(self._pairs)), dtype=torch.float32, device=self.world.device)
        solver = self.world.physics._rigid_solver
        if solver is None or not self._pairs:
            return out
        ed = solver.runtime.ektro_data
        mj = solver.mujoco_model
        nacon = int(ed.nacon.numpy().reshape(-1)[0])
        if nacon <= 0:
            return out
        geoms = ed.contact.geom.numpy()[:nacon]
        wids = ed.contact.worldid.numpy()[:nacon]
        geom_bodyid = mj.geom_bodyid
        env_to_row = {e: i for i, e in enumerate(ids)}
        for c in range(nacon):
            wid = int(wids[c])
            row = env_to_row.get(wid)
            if row is None:
                continue
            b0 = int(geom_bodyid[int(geoms[c, 0])])
            b1 = int(geom_bodyid[int(geoms[c, 1])])
            for pi, (a_ids, b_ids) in enumerate(self._pairs):
                if (b0 in a_ids and b1 in b_ids) or (b1 in a_ids and b0 in b_ids):
                    out[row, pi] += 1.0
        return out


class _LambdaSimSensorManager:
    """ObservationSource wrapping CameraSensor (Mode A or Mode B), CameraMix3DGS, and ContactSensors."""

    def __init__(self, world: "LambdaSimWorld") -> None:
        self.world = world
        self.cfg = world.cfg.sensor_manager
        self._specs: dict[str, tuple[Any, NeutralCameraSpec]] = {}
        self._sensors: dict[str, Any] = {}  # underlying CameraSensor
        self._wrappers: dict[str, Any] = {}  # optional CameraMix3DGS
        self._contact_sensors: dict[str, _LambdaSimContactSensor] = {}
        self._rendered: set[str] = set()
        self._initialized_rtx_cameras: set[str] = set()
        self._mixed_cache: dict[str, Any] = {}
        self.invalid_camera_poses: dict[int, str] = {}
        self.invalid_actor_poses: dict[int, str] = {}
        self.isolate_invalid_poses = False

    def register(
        self,
        sensor_cfg: Any,
        spec: NeutralCameraSpec,
        sensor: Any,
        *,
        wrapper: Any | None = None,
    ) -> None:
        self._specs[spec.name] = (sensor_cfg, spec)
        self._sensors[spec.name] = sensor
        if wrapper is not None:
            self._wrappers[spec.name] = wrapper

    def items(self):
        for name, sensor in self._sensors.items():
            yield name, self._wrappers.get(name, sensor)
        yield from self._contact_sensors.items()

    def register_contact(self, sensor: _LambdaSimContactSensor, cfg: Any) -> None:
        sensor.cfg = cfg
        self._contact_sensors[sensor.name] = sensor

    def wrap(self, name: str, mix_cfg: Any, *, renderer: Any | None = None) -> Any:
        """Wrap an existing camera sensor with CameraMix3DGS at runtime."""
        from roboevolve.scene.sensor.sensors.camera_mix_3dgs import CameraMix3DGS

        sensor = self._sensors[name]
        wrapped = CameraMix3DGS(
            sensor,
            mix_cfg,
            world=self.world,
            env_origins=self.world.env_origins.to(self.world.device),
            renderer=renderer,
        )
        self._wrappers[name] = wrapped
        self._mixed_cache.pop(name, None)
        return wrapped

    def available_keys(self) -> tuple[str, ...]:
        keys: list[str] = []
        for name, (_, spec) in self._specs.items():
            if name in self._wrappers:
                for field in self._wrappers[name].cfg.data_types:
                    keys.append(f"{name}/{field}")
            else:
                for dt in spec.data_types:
                    keys.append(f"{name}/{dt}")
                if "depth" not in spec.data_types and "distance_to_image_plane" in spec.data_types:
                    keys.append(f"{name}/depth")
            keys.extend((f"{name}/pos_w", f"{name}/quat_w_world", f"{name}/intrinsic_matrices"))
        for name, cs in self._contact_sensors.items():
            for field in cs.fields:
                keys.append(f"{name}/{field}")
        return tuple(dict.fromkeys(keys))

    def begin_frame(self, state: WorldState) -> None:
        del state
        self._rendered.clear()
        self._mixed_cache.clear()

    def _ensure_rendered(self, names: Sequence[str]) -> None:
        if self.world.renderer is None:
            return
        pending = [n for n in names if n in self._sensors and n not in self._rendered]
        if pending:
            with profile_phase("sensor.prepare"):
                frame = self.world.engine.fabric.read()
                mask = torch.ones((self.world.num_envs,), dtype=torch.bool, device=self.world.device)
                cams = [self._sensors[n] for n in pending]
                if self.isolate_invalid_poses and self.world.renderer_backend_id == "lambdasim":
                    # Exclude the union of bad rows from every camera in this batch.
                    if self.invalid_actor_poses:
                        mask[list(self.invalid_actor_poses)] = False
                    if self.invalid_camera_poses:
                        mask[list(self.invalid_camera_poses)] = False
                    reqs = tuple(cam.prepare_capture(mask, frame, isolate_invalid_poses=True) for cam in cams)
                    for name, req in zip(pending, reqs, strict=True):
                        for row in req.invalid_env_ids:
                            self.invalid_camera_poses.setdefault(row, name)
                    if self.invalid_camera_poses:
                        mask[list(self.invalid_camera_poses)] = False
                        for req in reqs:
                            req.render_data.active_mask = mask
                else:
                    reqs = tuple(cam.prepare_capture(mask, frame) for cam in cams)
            with profile_phase("sensor.capture"):
                if self.world.renderer_backend_id == "isaac_rtx" and any(
                    name not in self._initialized_rtx_cameras for name in pending
                ):
                    # First activation populates Fabric. Reapply the mounted poses
                    # before publishing images from the same simulation state.
                    self.world.engine.capture(self.world.renderer, reqs, physics_step_count=self.world._physics_step_count)
                    reqs = tuple(cam.prepare_capture(mask, frame) for cam in cams)
                    self._initialized_rtx_cameras.update(pending)
                results = self.world.engine.capture(
                    self.world.renderer, reqs, physics_step_count=self.world._physics_step_count
                )
            with profile_phase("sensor.finish"):
                for cam, res in zip(cams, results):
                    cam.finish_capture(res)
                self._rendered.update(pending)

        pending_mix = [n for n in names if n in self._wrappers and n not in self._mixed_cache]
        if pending_mix:
            with profile_phase("sensor.mix_3dgs"):
                from roboevolve.scene.sensor.sensors.camera_mix_3dgs import CameraMix3DGS

                wrapped = [self._wrappers[n] for n in pending_mix]
                mixed_data = CameraMix3DGS.capture_batch(wrapped)
                for n, d in zip(pending_mix, mixed_data):
                    self._mixed_cache[n] = d

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        if self.world.renderer is None:
            return
        needed = tuple(dict.fromkeys(key.split("/", 1)[0] for key in keys if "/" in key))
        self._ensure_rendered(needed)

    def read_observation(self, key: str, *, env_ids: Any = None) -> torch.Tensor:
        name, _, field = key.partition("/")
        if name in self._contact_sensors:
            return self._contact_sensors[name].read_field(field, env_ids=env_ids)
        self._ensure_rendered((name,))
        data = self._mixed_cache[name] if name in self._mixed_cache else self._sensors[name].data
        if field in data.output:
            val = data.output[field]
        elif field == "depth" and "distance_to_image_plane" in data.output:
            val = data.output["distance_to_image_plane"]
        elif field == "pose":
            val = torch.cat((data.pos_w, data.quat_w_world), dim=-1)
        elif field == "pos_w":
            val = data.pos_w
        elif field == "quat_w_world":
            val = data.quat_w_world
        elif field in ("intrinsic", "intrinsic_matrices"):
            val = data.intrinsic_matrices
        else:
            raise KeyError(f"Sensor {name!r} has no field {field!r}")
        if env_ids is None:
            return val
        idx = torch.as_tensor(list(env_ids), dtype=torch.long, device=val.device)
        return val.index_select(0, idx)

    def update(self, dt: float) -> None:
        pass

    def reset(self, env_ids: Any = None) -> None:
        self._rendered.clear()
        self._mixed_cache.clear()
        for w in self._wrappers.values():
            w.invalidate()

    def close(self) -> None:
        for w in self._wrappers.values():
            try:
                w.close()
            except Exception:
                pass
        for s in self._sensors.values():
            if hasattr(s, "close"):
                try:
                    s.close()
                except Exception:
                    pass
        self._sensors.clear()
        self._wrappers.clear()
        self._mixed_cache.clear()


class _LambdaSimLayoutSource:
    """ObservationSource implementing RoboEvolve's scene_layout metadata & layout/* keys."""

    def __init__(self, world: "LambdaSimWorld") -> None:
        self.world = world
        self.areas: list[tuple[str, Any, str | None]] = []

    def metadata(self) -> dict[str, Any]:
        objects: dict[str, dict[str, Any]] = {}
        for actor in self.world.actor_manager.values():
            if getattr(actor.cfg, "actor_type", None) == "fluid":
                continue
            paths = tuple(str(p) for p in getattr(actor.cfg, "resource_paths", ()))
            objects[f"actor/{actor.name}"] = {
                "actor_type": getattr(actor.cfg, "resource_type", actor.cfg.actor_type),
                "paths": paths,
                "has_surface": actor.has_surface,
                "collision_spec": None,
            }
        for robot in self.world.robot_manager.values():
            objects[f"robot/{robot.name}"] = {
                "actor_type": "robot",
                "paths": (),
                "has_surface": False,
                "collision_spec": robot.cfg.metadata.get("layout_collision"),
            }
        return {
            "revision": self.world.revision,
            "seed": self.world.cfg.seed,
            "num_envs": self.world.num_envs,
            "assets_root": str(self.world.layout_manager.assets_root),
            "areas": tuple(self.areas),
            "background_collision": False,
            "objects": objects,
        }

    def available_keys(self) -> tuple[str, ...]:
        keys: list[str] = []
        for actor in self.world.actor_manager.values():
            if getattr(actor.cfg, "actor_type", None) == "fluid":
                continue
            fields = ["pose", "bbox", "scale", "exists"]
            if actor.has_surface:
                fields.extend(("surface_pose", "surface_bounds"))
            keys.extend(f"actor/{actor.name}/{f}" for f in fields)
        for robot in self.world.robot_manager.values():
            rfields = ["pose", "bbox", "scale", "exists"]
            if robot.cfg.metadata.get("layout_collision") is not None:
                rfields.append("collision_poses")
            keys.extend(f"robot/{robot.name}/{f}" for f in rfields)
        return tuple(keys)

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        pass

    def read_observation(self, key: str, *, env_ids: Any = None) -> torch.Tensor:
        kind, name, field = key.split("/")
        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(v) for v in env_ids)
        if kind == "actor":
            actor = self.world.actor_manager.get(name)
            if field == "pose":
                return actor.get_poses(ids, frame="env")[:]
            if field == "bbox":
                return actor.bbox.index_select(0, torch.tensor(ids, dtype=torch.long))
            if field == "scale":
                return actor.scale.expand(len(ids), 3).clone()
            if field == "exists":
                present = set(actor.present_env_ids)
                return torch.tensor([e in present for e in ids], dtype=torch.bool)
            if field == "surface_pose":
                return actor.get_surface_poses(ids)[:]
            if field == "surface_bounds":
                return actor._surface_bounds[list(ids)].clone()
        elif kind == "robot":
            robot = self.world.robot_manager.get(name)
            if field == "collision_poses":
                geom = self.world.layout_manager.get_robot_collision_geometry(robot.cfg.metadata["layout_collision"])
                unique_links = tuple(dict.fromkeys(geom.links))
                pose_by_link = {
                    link: robot.get_link_pose(link, env_ids=ids, frame="env").to("cpu")
                    for link in unique_links
                }
                poses = torch.stack([pose_by_link[link] for link in geom.links], dim=1)
                root = robot.get_root_pose(ids, frame="env").to("cpu")
                matrices = Pose(poses.reshape(-1, 7), device="cpu").to_transformation_matrix().reshape(len(ids), -1, 4, 4)
                local = torch.linalg.inv(Pose(root, device="cpu").to_transformation_matrix())[:, None] @ matrices
                return Pose.from_matrix(local.reshape(-1, 4, 4))[:].reshape(len(ids), -1, 7)
            if field == "pose":
                return robot.get_root_pose(ids, frame="env")
            if field == "bbox":
                # Match SceneLayout/BuildView: authored placement bounds take
                # precedence over the full visual bounds of the robot.
                bounds = robot.cfg.metadata.get("layout_bbox")
                if bounds is not None:
                    return torch.as_tensor(bounds, dtype=torch.float32).expand(len(ids), -1, -1).clone()
                return robot.bbox.index_select(0, torch.tensor(ids, dtype=torch.long))
            if field == "scale":
                return torch.ones((len(ids), 3), dtype=torch.float32)
            if field == "exists":
                return torch.ones((len(ids),), dtype=torch.bool)
        raise KeyError(f"Unsupported layout observation key: {key!r}")


class _LambdaSimBackgroundManager:
    """BackgroundManager facade supporting 3DGS per-env descriptors for CameraMix3DGS."""

    def __init__(self, world: "LambdaSimWorld") -> None:
        self.world = world
        self.cfg = world.cfg.background_manager
        self._revision = 0
        self._config: dict[str, Any] = {}
        self._env_3dgs: list[dict[str, Any] | None] = [None] * world.num_envs
        if isinstance(world.cfg.background, Mapping):
            self.replace_selected(world.cfg.background, None)

    def _resolve_ply_asset(self, asset: str | Path) -> str:
        path = Path(asset).expanduser()
        if not path.is_absolute():
            path = (self.world.layout_manager.assets_root / "background" / "3DGS" / "pointcloud" / path).resolve()
        if path.is_dir():
            for fname in ("3dgs_compressed.ply", "point_cloud.ply"):
                cand = path / fname
                if cand.is_file():
                    return str(cand)
            plys = sorted(path.glob("*.ply"))
            if len(plys) == 1:
                return str(plys[0])
        return str(path.resolve())

    def _parse_3dgs_entry(self, cfg: Mapping[str, Any]) -> dict[str, Any] | None:
        gs = cfg.get("3dgs")
        if not isinstance(gs, Mapping) or not gs.get("enabled", True):
            return None
        asset = gs.get("asset") or gs.get("ply_path")
        if not asset:
            return None
        from roboevolve.scene.sensor.sensors.utils.pipeline import render_options

        pose = tuple(float(v) for v in gs.get("pose", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)))
        raw_scale = gs.get("scale", 1.0)
        if isinstance(raw_scale, (int, float)):
            scale = (float(raw_scale), float(raw_scale), float(raw_scale))
        else:
            scale = tuple(float(v) for v in raw_scale)
            if len(scale) == 1:
                scale = (scale[0], scale[0], scale[0])
        opt_keys = {k: v for k, v in gs.items() if k not in {"enabled", "asset", "ply_path", "pose", "scale", "collision", "name"}}
        return {
            "name": str(gs.get("name", "gaussian")),
            "asset_path": self._resolve_ply_asset(asset),
            "pose": pose,
            "scale": scale,
            "options": render_options(opt_keys),
            "revision": self._revision,
        }

    def describe(self) -> dict[str, Any]:
        return deepcopy(self._config)

    def collision_descriptor(self) -> Any:
        return None

    def replace_selected(self, configuration: Any, env_ids: Any = None) -> None:
        if not isinstance(configuration, Mapping):
            return
        lights = None
        if self.world._lambdasim_scene is not None and not self.world._uses_usd_stage:
            from .lighting import build_lights, sync_lights
            lights = build_lights(configuration, self.world.layout_manager, device=self.world.physics_device)
            if env_ids is not None and set(env_ids) != set(range(self.world.num_envs)):
                if any(configuration.get(key) != self._config.get(key) for key in ("hdr", "lights")):
                    raise ValueError("Lighting is World-shared; replace it for all envs together")
            sync_lights(self.world._lambdasim_scene, lights)
            self.world._base_lights = tuple(lights)
        self._revision += 1
        self._config = deepcopy(dict(configuration))
        parsed = self._parse_3dgs_entry(configuration)
        ids = range(self.world.num_envs) if env_ids is None else [int(i) for i in env_ids]
        for env_i in ids:
            self._env_3dgs[env_i] = deepcopy(parsed)
        self.world._resource_generation += 1

    def get_env_info(self, env_ids: Any = None):
        """Return EnvBackgroundInfo records matching CameraMix3DGS._resolve_backgrounds()."""
        from roboevolve.scene.background.background_manager import BackgroundInfo, EnvBackgroundInfo

        ids = tuple(range(self.world.num_envs)) if env_ids is None else tuple(int(i) for i in env_ids)
        origins = self.world.env_origins.detach().cpu().tolist()
        records = []
        for env_i in ids:
            entry = self._env_3dgs[env_i]
            bgs = ()
            if entry is not None:
                bgs = (
                    BackgroundInfo(
                        name=entry["name"],
                        kind="3dgs",
                        prim_path=f"/World/envs/env_{env_i}/background/{entry['name']}",
                        asset_path=entry["asset_path"],
                        loaded=True,
                        coordinate_frame="env",
                        pose=entry["pose"],
                        scale=entry["scale"],
                        options=entry["options"],
                        revision=entry["revision"],
                    ),
                )
            records.append(EnvBackgroundInfo(env_id=env_i, env_prim_path=f"/World/envs/env_{env_i}", env_origin=tuple(origins[env_i]), backgrounds=bgs))
        return tuple(records)

    def available_keys(self) -> tuple[str, ...]:
        return ()

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        pass

    def read_observation(self, key: str, *, env_ids: Any = None) -> Any:
        raise KeyError(key)


class LambdaSimWorld:
    """Standalone BaseScene-compatible World running LambdaSim + Ektro."""

    def __init__(
        self,
        cfg: Any,
        *,
        world_id: str = "world",
        env_builder: LambdaSimEnvBuilder | None = None,
        scene_cfg_factory: Any | None = None,
        simulation_app: Any | None = None,
        device_id: str | None = None,
        action_manager: ActionManager | None = None,
        observation_manager: ObservationManager | None = None,
        perception_manager: Any | None = None,
        layout_manager: LayoutManager | None = None,
        runtime_cfg: Any | None = None,
        manage_observation: bool = True,
        renderer_backend: str | None = None,
        renderer_factory: Any | None = None,
        **_extra: Any,
    ) -> None:
        del scene_cfg_factory, runtime_cfg, _extra
        self.cfg = materialize_world_cfg(cfg)
        self.world_id = str(world_id)
        self.simulation_app = simulation_app
        requested = normalize_device(device_id or self.cfg.sim.device or default_device())
        self.device = torch_device(requested)
        self.physics_device = solver_device(requested)
        self.num_envs = int(self.cfg.scene.num_envs)
        self.env_origins = _compute_env_origins(self.num_envs, float(self.cfg.scene.env_spacing))
        self.scene = _LambdaSimSceneShim(self.env_origins)
        self.sim = _LambdaSimSimShim(self)
        self.manage_observation = bool(manage_observation)

        self._phase = "created"
        self._physics_step_count = 0
        self._simulation_time = 0.0
        self._topology_generation = 0
        self._resource_generation = 0
        self._revision = 0
        render_cfg_dict = dict(self.cfg.render or {}) if isinstance(self.cfg.render, Mapping) else {}
        self.renderer_backend_id = str(renderer_backend or render_cfg_dict.get("backend") or "lambdasim")
        self._uses_usd_stage = self.renderer_backend_id in ("isaac_rtx", "ovrtx")
        self._renderer_factory = renderer_factory
        self._isaac_object_paths: dict[str, str] = {}
        self._owned_isaac_sim: Any | None = None
        self._placement_sequence = 0
        self._episode_ids = [0] * self.num_envs
        self._metadata: dict[str, Any] = {}
        self._pending_mutations: list[Any] = []
        self._last_observation: Any = None
        self._owned_profiler: StepProfiler | None = None
        self._owned_profiler_token: Any = None
        if get_active_profiler() is None:
            pcfg = ProfilingConfig.from_env(
                device=self.physics_device,
                num_envs=self.num_envs,
                title=f"RoboEvolve ({self.world_id})",
                metadata={"renderer_backend": self.renderer_backend_id},
            )
            if pcfg.enabled:
                self._owned_profiler = StepProfiler(pcfg)
                self._owned_profiler_token = set_active_profiler(self._owned_profiler)
        self._initial_state: dict[str, Any] = {}
        self._initial_static_state: dict[str, torch.Tensor] = {}
        self.particle_grasp = None
        self._xpbd_cloth_name: str | None = None
        self._xpbd_canonical_positions: torch.Tensor | None = None
        self._xpbd_canonical_pose_env: torch.Tensor | None = None
        self._xpbd_attachments: dict[
            tuple[str, int, str], tuple[tuple[int, ...], str]
        ] = {}

        self._owns_action_manager = action_manager is None
        self.action_manager = action_manager if action_manager is not None else ActionManager()
        self.observation_manager = observation_manager if observation_manager is not None else ObservationManager()
        self.perception_manager = perception_manager
        self._owns_layout_manager = layout_manager is None
        from .lighting import StrictBackgroundResources
        self.layout_manager = StrictBackgroundResources(layout_manager if layout_manager is not None else LayoutManager(cfg=self.cfg.layout_manager))
        self.env_builder = env_builder if env_builder is not None else LambdaSimEnvBuilder()

        self._lambdasim_scene: Any = None
        self._xpbd_solver: Any = None
        self.physics: LambdaSimPhysics | None = None
        self.renderer: NativeLambdaSimRenderer | None = None
        self._engine: EngineContext | None = None
        self._fluid_surface_bridge: Any = None

        self.actor_manager = _LambdaSimActorManager(self)
        self.robot_manager = _LambdaSimRobotManager(self)
        self.sensor_manager = _LambdaSimSensorManager(self)
        self.layout_source = _LambdaSimLayoutSource(self)
        self.background_manager = _LambdaSimBackgroundManager(self)

        self._build_and_initialize()

    def _resolve_task_parameters(self) -> None:
        self._parameter_source, self._explicit_parameters, self._joint_stops = resolve_task_parameters(
            self.cfg, self.env_builder.robot_cfgs
        )

    def _build_and_initialize(self) -> None:
        from lambdasim import Scene as LambdaSimScene

        self.env_builder.build(self)
        self.env_builder.seal()
        self._resolve_task_parameters()
        # Architecture callbacks resolve the published room after managers exist.
        # Publish that final background before cameras consume per-env descriptors.
        self.background_manager.replace_selected(self.cfg.background)

        ls_scene = LambdaSimScene(num_envs=self.num_envs)
        self._lambdasim_scene = ls_scene

        actor_records: list[dict[str, Any]] = []
        cloth_actors: list[tuple[str, Mapping[str, Any]]] = []
        for pending in self.env_builder._pending_actors:
            acfg = pending["cfg"]
            popts = pending["options"]
            paths = pending["resolved_paths"]
            entries = pending["entries"]
            is_proc_table = bool(acfg.metadata.get("procedural_table"))
            is_proc_box = bool(acfg.metadata.get("procedural_box"))
            is_articulation = str(acfg.actor_type).lower() == "articulation"
            fix_root_link = bool(acfg.metadata.get("fix_root_link", popts.get("fix_root_link", False)))
            is_fixed = bool(acfg.metadata.get("fixed", False)) or is_proc_table
            # For articulated actors, fix_root_link fixes ONLY the root link via a USD FixedJoint
            # while keeping internal joints dynamic (static=False in add_rigid).
            add_static = is_fixed and not is_articulation
            wrapped_paths: list[Path] = []
            cfg_prim = popts.get("configure_prim")
            cfg_prim_name = getattr(cfg_prim, "__name__", "")
            is_kinematic = False
            if not is_fixed and not is_articulation and cfg_prim_name != "_configure_free_cup":
                if bool(getattr(acfg, "kinematic", False)) or bool(acfg.metadata.get("kinematic", False)):
                    is_kinematic = True
                elif paths and _usd_has_kinematic_rigid_body(paths[0]):
                    is_kinematic = True

            if is_proc_box:
                box_bbox = torch.tensor(acfg.metadata["bbox"], dtype=torch.float32)
                bbox_tensor = box_bbox.unsqueeze(0).expand(self.num_envs, -1, -1).clone()
            else:
                bboxes = [self.layout_manager.get_bbox(e.resource, include_root_transform=False) for e in entries]
                bbox_tensor = torch.stack(bboxes, dim=0).float()

            if acfg.actor_type == "cloth":
                model_dirs = [
                    Path(entry.resource.usd_path).parent
                    for entry in entries
                ]
                model_paths = [directory / "model_data.json" for directory in model_dirs]
                model_data = [json.loads(path.read_text(encoding="utf-8")) for path in model_paths]
                deformables = [item.get("deformable") for item in model_data]
                if any(not isinstance(item, Mapping) for item in deformables):
                    raise ValueError(f"Cloth actor {acfg.name!r} requires model_data.deformable")
                simulation_meshes = [
                    str(
                        item.get("simulation_mesh")
                        or item.get("mesh_prim_path")
                    )
                    for item in deformables
                ]
                if any(not path or path == "None" for path in simulation_meshes):
                    raise ValueError(
                        f"Cloth actor {acfg.name!r} requires deformable.simulation_mesh "
                        "or deformable.mesh_prim_path"
                    )
                simulation_mesh = simulation_meshes[0]
                if any(path != simulation_mesh for path in simulation_meshes[1:]):
                    raise ValueError(f"Cloth actor {acfg.name!r} variants require one SimMesh path")
                constraint_paths = [
                    directory / str(deformable["constraint_usd"])
                    for directory, deformable in zip(
                        model_dirs,
                        deformables,
                        strict=True,
                    )
                ]
                init_p = acfg.pose[:][0].detach().cpu().tolist()
                sources = [Path(path) for path in paths]
                if len(set(sources)) == 1:
                    entity = ls_scene.add_soft(
                        sources[0],
                        constraints=constraint_paths[0],
                        simulation_mesh=simulation_mesh,
                        name=acfg.name,
                        initial_transform=init_p,
                    )
                else:
                    unique_sources = list(dict.fromkeys(sources))
                    source_ids = {path: index for index, path in enumerate(unique_sources)}
                    entity = ls_scene.add_soft(
                        variants=unique_sources,
                        variant_ids=[source_ids[path] for path in sources],
                        constraints=constraint_paths[0],
                        simulation_mesh=simulation_mesh,
                        name=acfg.name,
                        initial_transform=init_p,
                    )
                _validate_xpbd_constraint_variants(
                    scene=ls_scene,
                    entity=entity,
                    actor_name=acfg.name,
                    constraint_paths=constraint_paths,
                )
                solver_name = str(pending["options"].get("solver", "verafiber_xpbd")).lower()
                if solver_name not in {"verafiber_xpbd", "xpbd"}:
                    raise ValueError(
                        f"Cloth actor {acfg.name!r} requires verafiber_xpbd, got {solver_name!r}"
                    )
                cloth_actors.append((acfg.name, pending["options"]))
            elif is_proc_table:
                surf = acfg.metadata.get("surface", {})
                surf_z = float(surf.get("pose", [0.0, 0.0, 0.74])[2])
                bounds = surf.get("bounds", [[-0.6, -0.4], [0.6, 0.4]])
                length = float(bounds[1][0] - bounds[0][0])
                width = float(bounds[1][1] - bounds[0][1])
                p0 = acfg.pose[:][0].detach().cpu().tolist() if acfg.pose is not None else [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                entity = ls_scene.add_table(
                    acfg.name,
                    pos=(float(p0[0]), float(p0[1]), float(p0[2]) + surf_z),
                    quat=(float(p0[3]), float(p0[4]), float(p0[5]), float(p0[6])),
                    length=length,
                    width=width,
                    height=surf_z,
                    thickness=0.04,
                    leg_spacing=0.1,
                    color=(0.78, 0.75, 0.70),
                )
            elif is_proc_box:
                size = tuple(float(v) for v in acfg.metadata["size"])
                half_extents = (0.5 * size[0], 0.5 * size[1], 0.5 * size[2])
                entity = ls_scene.add_box(
                    acfg.name,
                    pos=(0.0, 0.0, 0.0),
                    quat=(0.0, 0.0, 0.0, 1.0),
                    half_extents=half_extents,
                    static=is_fixed,
                    mass=float(acfg.metadata.get("mass", 0.05)),
                    color=tuple(float(v) for v in acfg.metadata.get("color", (0.35, 0.35, 0.35))),
                )
            else:
                acfg_scale = tuple(float(v) for v in (getattr(acfg, "scale", None) or (1.0, 1.0, 1.0)))
                cfg_prim_fn = popts.get("configure_prim")
                link_mass = getattr(acfg, "mass", None)
                if link_mass is None:
                    link_mass = acfg.metadata.get("mass", popts.get("mass"))
                wrapped_paths = [
                    ensure_zup_meter_usd(
                        p,
                        scale=acfg_scale,
                        fix_root_link=(is_articulation and fix_root_link),
                        link_mass=link_mass if (is_articulation or bool(self.cfg.sim.apply_rigid_mass)) else None,
                        configure_prim=cfg_prim_fn,
                        namespace=acfg.name,
                        tag=f"{acfg.name}_{i}",
                        env_index=i,
                    )
                    for i, p in enumerate(paths)
                ]
                # configure_prim may have fixed the rigid body in the overlay.
                if not add_static and not is_articulation and cfg_prim_fn is not None and wrapped_paths:
                    add_static = _usd_has_kinematic_rigid_body(wrapped_paths[0])
                unique_paths = list(dict.fromkeys(wrapped_paths))
                # Free rigid actors also need their task pose in the compiled reset snapshot.
                # Articulations keep their existing root-transform handling.
                init_p = acfg.pose[:].detach().cpu().tolist() if (add_static or not is_articulation or fix_root_link) else None
                if len(unique_paths) == 1:
                    entity = ls_scene.add_rigid(
                        unique_paths[0],
                        name=acfg.name,
                        static=add_static,
                        initial_transform=init_p,
                    )
                else:
                    idx_map = {p: i for i, p in enumerate(unique_paths)}
                    variant_ids = [idx_map[p] for p in wrapped_paths]
                    entity = ls_scene.add_rigid(
                        variants=unique_paths,
                        variant_ids=variant_ids,
                        name=acfg.name,
                        static=add_static,
                        initial_transform=init_p,
                    )
                if is_articulation:
                    self._apply_actor_articulation_options(entity, acfg, popts, usd_paths=wrapped_paths)
            if is_kinematic and not is_fixed and entity is not None:
                entity.set_body_properties(
                    mass=1.0e5,
                    inertia=np.diag([1.0e4, 1.0e4, 1.0e4]),
                    gravcomp=1.0,
                )
            actor_records.append(
                {
                    "cfg": acfg,
                    "entity": entity,
                    "entries": entries,
                    "options": popts,
                    "wrapped_paths": tuple(wrapped_paths),
                    "is_static": add_static or acfg.actor_type == "cloth",
                    "is_kinematic": is_kinematic,
                    "pose_env": acfg.pose[:].detach().cpu().float(),
                    "bbox": bbox_tensor,
                }
            )

        robot_overrides_root = dict(getattr(self.cfg.sim, "robot_overrides", None) or {})
        robot_records: list[dict[str, Any]] = []
        next_robot_collision_group = 1
        for rcfg in self.env_builder.robot_cfgs:
            if rcfg.asset_path is None:
                raise ValueError(f"Robot {rcfg.name!r} has no asset_path")
            rpose = Pose(rcfg.pose, device="cpu") if not isinstance(rcfg.pose, Pose) else rcfg.pose
            rpose_vals = rpose[:].detach().cpu().float()
            if rpose_vals.shape[0] == 1 and self.num_envs > 1:
                rpose_vals = rpose_vals.repeat(self.num_envs, 1)
            rmeta = dict(rcfg.metadata or {})
            emb_name = str(rmeta.get("embodiment") or "")
            rov = {}
            if emb_name and isinstance(robot_overrides_root.get(emb_name), Mapping):
                rov.update(dict(robot_overrides_root[emb_name]))
            if isinstance(robot_overrides_root.get(rcfg.name), Mapping):
                rov.update(dict(robot_overrides_root[rcfg.name]))
            asset_override = rov.get("usd_path") or rmeta.get("usd_path")
            is_mobile = bool(rov.get("mobile", rmeta.get("mobile", False)))
            # Fixed mounts are baked into each composition. Mobile robots share a
            # template and receive their per-env free joint poses after finalize().
            init_tf = rpose_vals[0].tolist() if is_mobile else rpose_vals.tolist()
            wrapped_robot = ensure_zup_meter_usd(
                asset_override if asset_override else rcfg.asset_path,
                free_root_link=is_mobile,
            )
            if is_mobile and "locked_joints" not in rov:
                locked_joints: tuple[str, ...] = ()
                collapse_fixed = bool(rov.get("collapse_fixed_joints", False))
            else:
                locked_joints = tuple(str(j) for j in (rov.get("locked_joints", rmeta.get("locked_joints", ())) or ()))
                collapse_fixed = bool(rov.get("collapse_fixed_joints", rmeta.get("collapse_fixed_joints", False)))
            entity = ls_scene.add_rigid(
                wrapped_robot,
                name=rcfg.name,
                initial_transform=init_tf,
                load_cameras=False,
            )
            if locked_joints:
                entity.lock_joints(locked_joints)
            if collapse_fixed:
                entity.collapse_fixed_joints(True)
            self_collision = rov.get("self_collision", rmeta.get("self_collision"))
            if self_collision is False:
                entity.set_contact_properties(collision_group=min(next_robot_collision_group, 31))
                next_robot_collision_group += 1
            self._apply_robot_dynamics_overrides(entity, rmeta, rov, locked_joints, has_oven=any(rec["cfg"].name == "oven" for rec in actor_records))
            r_res = self.layout_manager.load(rcfg.asset_path, name="layout_" + rcfg.name)
            r_bbox = self.layout_manager.get_bbox(r_res, include_root_transform=False).unsqueeze(0).expand(self.num_envs, -1, -1).clone()
            robot_records.append(
                {
                    "cfg": rcfg,
                    "entity": entity,
                    "pose_env": rpose_vals,
                    "bbox": r_bbox,
                    "is_mobile": is_mobile,
                }
            )

        # Add a low-friction static ground plane when any mobile robot is present.
        if any(r.get("is_mobile", False) for r in robot_records):
            gnd = ls_scene.add_box(
                "_lambdasim_ground_plane",
                pos=(0.0, 0.0, -0.05),
                quat=(0.0, 0.0, 0.0, 1.0),
                half_extents=(20.0, 20.0, 0.05),
                static=True,
                visible=False,
            )
            gnd.set_contact_properties(sliding_friction=0.0, torsional_friction=0.0, rolling_friction=0.0)
        elif self.cfg.sim.ground_plane:
            # Match the invisible IsaacSim floor at z=0 for tabletop objects.
            ls_scene.add_box(
                "_default_ground", pos=(0.0, 0.0, -0.05),
                half_extents=(50.0, 50.0, 0.05), static=True, visible=False,
            )

        rigid_entities = {
            record["cfg"].name: record["entity"]
            for record in (*actor_records, *robot_records)
            if record["entity"].kind == "rigid"
        }
        self._contact_rules = ContactRules(
            self.cfg.sim.contact_rules, self._joint_stops,
            {rec["cfg"].name: rec["entity"] for rec in robot_records},
        )
        solver = self._build_mujoco_solver()
        self._screw_extension = None
        if any((getattr(cfg, "metadata", None) or {}).get("kind") == "autobio_screw_contacts"
               for cfg in self.env_builder.sensor_cfgs):
            from .autobio_screw_loose.extension import ScrewExtension
            if self._contact_rules.priorities:
                raise ValueError("Link priority and screw contacts require separate model extensions")
            self._screw_extension = ScrewExtension.from_actors(
                actor_records, task_name=self.cfg.task_name
            )
            solver.model_extension = self._screw_extension
        ls_scene.add_solver(solver)

        fluid_records: list[dict[str, Any]] = []
        fluid_surfaces = []
        pending_fluids = list(getattr(self.env_builder, "_pending_fluids", ()))
        if pending_fluids:
            from lambdasim import AssetFilter, DFSPHConfig, DFSPHSolver, FluidParticleSource
            from lambdasim.geometry import ParticleSurface

            actor_by_name = {rec["cfg"].name: rec for rec in actor_records}
            catalog_root = Path(self.layout_manager.assets_root) / "objects" / "liquid"
            catalog = json.loads((catalog_root / "catalog.json").read_text(encoding="utf-8"))["materials"]

            for fitem in pending_fluids:
                fcfg = fitem["cfg"]
                if fcfg.solver != "lambdasim_df_sph":
                    raise ValueError(f"LambdaSimWorld only supports fluid solver 'lambdasim_df_sph', got {fcfg.solver!r}")
                container_rec = actor_by_name[fcfg.container]
                container_entity = container_rec["entity"]
                container_entries = container_rec["entries"]
                container_models = [
                    json.loads((Path(e.resource.usd_path).with_name("model_data.json")).read_text(encoding="utf-8"))["fluid_container"]
                    for e in container_entries
                ]
                mat_ids, app_ids = zip(*(fcfg.material_ids(m) for m in container_models))
                mat_entries = [catalog[mid] for mid in mat_ids]
                sizes = {float(m["initial"]["particle_size_m"]) for m in mat_entries}
                densities = {float(m["initial"]["rest_density_kg_m3"]) for m in mat_entries}
                viscosities = {float(m["initial"]["viscosity_coefficient"]) for m in mat_entries}
                if len(sizes) != 1 or len(densities) != 1 or len(viscosities) != 1:
                    raise ValueError("DFSPHSolver batch requires shared particle_size_m, rest_density, and viscosity across envs")
                particle_size_m = sizes.pop()
                particle_radius = 0.5 * particle_size_m
                rest_density = densities.pop()
                viscosity = viscosities.pop()
                particle_count = int(round(float(fcfg.volume_ml) / ((particle_size_m ** 3) * 1.0e6)))
                if particle_count < 1:
                    raise ValueError(f"Fluid {fcfg.name!r} resolved non-positive particle count {particle_count}")

                sopts = dict(fcfg.solver_options or {})
                w_min = tuple(float(v) for v in sopts.pop("neighbor_domain_lower", (-0.9, -1.0, -0.8)))
                w_max = tuple(float(v) for v in sopts.pop("neighbor_domain_upper", (0.9, 0.9, 1.9)))
                # Ensure vertical ceiling covers tabletop height + bottle height
                w_max = (w_max[0], w_max[1], max(w_max[2], 1.8))
                substeps = int(sopts.pop("substeps", 4))
                max_neighbors = int(sopts.pop("max_neighbors", sopts.pop("max_cached_neighbors", 96)))
                stagnation_patience = sopts.pop("stagnation_patience", 0)
                if type(stagnation_patience) is not int or stagnation_patience < 0:
                    raise ValueError("DFSPH stagnation_patience must be a non-negative integer")
                st_val = float(sopts.pop("surface_tension", mat_entries[0]["initial"].get("surface_tension", 0.0728)))
                st_model = str(sopts.pop("surface_tension_model", mat_entries[0]["initial"].get("surface_tension_model", "akinci2013")))
                if st_model not in ("becker2007", "akinci2013"):
                    st_model = "akinci2013"
                    st_val = 0.0
                st_bound = float(sopts.pop("boundary_surface_tension", mat_entries[0]["initial"].get("boundary_surface_tension", 0.0)))

                vol_scale = float(sopts.pop("particle_volume_scale", 0.8))
                dfsph_cfg = DFSPHConfig(
                    rest_density=rest_density,
                    particle_radius=particle_radius,
                    particle_volume_scale=vol_scale,
                    viscosity=viscosity,
                    viscosity_model=str(sopts.pop("viscosity_model", "explicit")),
                    boundary_viscosity=float(sopts.pop("boundary_viscosity", 0.0)),
                    surface_tension=st_val,
                    surface_tension_model=st_model,
                    surface_tension_boundary=st_bound,
                    xsph_coefficient=float(sopts.pop("xsph_coefficient", 0.05)),
                    xsph_boundary_coefficient=float(sopts.pop("xsph_boundary_coefficient", 0.0)),
                    substeps=substeps,
                    max_neighbors=max_neighbors,
                    max_density_iterations=int(sopts.pop("max_density_iterations", 30)),
                    max_divergence_iterations=int(sopts.pop("max_divergence_iterations", 30)),
                    density_error_percent=float(sopts.pop("density_error_percent", 0.05)),
                    divergence_error_percent=float(sopts.pop("divergence_error_percent", 0.1)),
                    stagnation_patience=stagnation_patience,
                    world_min=w_min,
                    world_max=w_max,
                    **{key: sopts[key] for key in (
                        "open_bottom",
                        "boundary_collision_mode",
                        "segment_sweep_max_samples",
                        "segment_sweep_max_contacts",
                        "segment_sweep_safety_factor",
                        "segment_sweep_slop_radius_fraction",
                    ) if key in sopts},
                )
                sph_solver = ls_scene.add_solver(DFSPHSolver(config=dfsph_cfg))

                bnames = tuple(fcfg.boundary_containers or ())
                if not bnames:
                    bnames = (fcfg.container,)
                if fcfg.container not in bnames:
                    raise ValueError("Fluid boundary_containers must include the source container")
                fluid_col_filter = AssetFilter(patterns=("/*sph_collision*", "/*fluid_collision*"))
                for bname in bnames:
                    b_ent = actor_by_name[bname]["entity"]
                    dom0 = b_ent.asset_for(0).geo_domain if b_ent is not None else None
                    use_flt = False
                    if dom0 is not None:
                        for vi in range(dom0.num_geo_views()):
                            vp = dom0.get_view(vi).path
                            if fluid_col_filter.matches(vp):
                                use_flt = True
                                break
                    sph_solver.bind_boundary(b_ent, filter=fluid_col_filter if use_flt else None)

                if fcfg.support_surface is not None and fcfg.support_surface in actor_by_name:
                    from roboevolve.engine.physics.particles.fluid_assets import surface_boundary

                    srec = actor_by_name[fcfg.support_surface]
                    entries = srec["entries"]
                    surfaces = ([entry.metadata.get("surface") for entry in entries] if entries else
                                [(srec['cfg'].metadata or {}).get('surface')] * self.num_envs)
                    if any(surface is not None for surface in surfaces):
                        if len(surfaces) != self.num_envs or any(s is None for s in surfaces):
                            raise ValueError(f"{fcfg.support_surface}: missing per-env support surface")
                        scale = getattr(srec['cfg'], 'scale', None)
                        scales = torch.as_tensor((1., 1., 1.) if scale is None else scale)
                        scales = scales.reshape(-1, 3).expand(self.num_envs, 3)
                        rows = []
                        for surface, scale, pose in zip(surfaces, scales.tolist(),
                                                        srec['pose_env'].tolist(), strict=True):
                            slab = surface_boundary(surface, scale, particle_size_m)
                            rows.append((slab.points.numpy(), slab.triangles.numpy(), pose[:3], pose[3:]))
                        sph_solver.bind_mesh_boundary_batch(rows, name=f"{fcfg.support_surface}_surface")

                surf_bounds = sopts.get("surface_bounds", (
                    (max(w_min[0], -0.6), max(w_min[1], -0.6), max(w_min[2], 0.5)),
                    (min(w_max[0], 0.6), min(w_max[1], 0.6), min(w_max[2], 1.5)),
                ))
                surface_cfg = (
                    ParticleSurface(
                        bounds=surf_bounds,
                        voxel_size=max(particle_size_m * 0.85, 0.003),
                        support_radius=4.0 * particle_radius,
                        iso_threshold=0.25,
                        smoothing_iterations=1,
                        field_smoothing_iterations=1,
                        min_neighbors=2,
                        sparse_fade_neighbors=6,
                        sparse=True,
                        max_blocks=16384,
                        ignore_out_of_bounds=True,
                    )
                    if not self._uses_usd_stage
                    else None
                )
                from roboevolve.engine.physics.particles.fluid_assets import FluidContainer
                from roboevolve.engine.physics.particles.fluid_assets import initialize_particles
                sampled = np.stack([initialize_particles(FluidContainer.load(Path(e.resource.usd_path)),
                                    particle_size_m, particle_count, fcfg.initialization_mode) for e in container_entries])
                fluid_source = FluidParticleSource(positions=sampled, container=container_entity)
                fluid_entity = ls_scene.add_particles(
                    name=fcfg.name,
                    source=fluid_source,
                    solver=sph_solver,
                    render_mode="particles" if self._uses_usd_stage else "surface",
                    surface=surface_cfg,
                    particle_radius=particle_radius,
                )
                if surface_cfg is not None:
                    fluid_surfaces.append(FluidSurfaceBinding(
                        fluid_entity.path, surface_cfg, particle_size_m ** 3,
                        fluid_materials_for_envs(catalog_root, catalog, app_ids),
                    ))
                fluid_records.append(
                    {
                        "name": fcfg.name,
                        "cfg": fcfg,
                        "entity": fluid_entity,
                        "solver": sph_solver,
                        "particle_count": particle_count,
                        "particle_size_m": particle_size_m,
                        "rest_density": rest_density,
                        "material_ids": tuple(mat_ids),
                        "appearance_ids": tuple(app_ids),
                        "material_usd_paths": tuple(str(catalog_root / catalog[aid]["usd"]) for aid in app_ids),
                        "material_prims": tuple(str(catalog[aid]["prim_path"]) for aid in app_ids),
                        "surface_bounds": surf_bounds,
                        "surface_voxel_size": max(particle_size_m * 0.85, 0.003),
                        "use_gpu_surface": self.renderer_backend_id == "isaac_rtx",
                        "env_origins": self.env_origins.detach().cpu().tolist(),
                    }
                )

        from .lighting import build_lights
        for light in build_lights(self.cfg.background, self.layout_manager, device=self.physics_device):
            ls_scene.add_light(light)
        self._base_lights = tuple(ls_scene.lights)

        if cloth_actors:
            if len(cloth_actors) != 1:
                raise NotImplementedError("LambdaSim XPBD supports one cloth actor")
            cloth_name, cloth_options = cloth_actors[0]
            self._xpbd_solver = self._build_xpbd_solver(
                cloth_name,
                cloth_options,
                rigid_entities=rigid_entities,
                actor_records={
                    record["cfg"].name: record
                    for record in actor_records
                },
            )
            ls_scene.add_solver(self._xpbd_solver)
        tf_fn = (
            (lambda e, p: f"/World/envs/env_{e}/{p.lstrip('/')}")
            if self._uses_usd_stage
            else None
        )
        # Keep the 60 Hz ALOHA screw timing local to LambdaSim.
        has_screw_sensor = any(
            (getattr(scfg, "metadata", None) or {}).get("kind") == "autobio_screw_contacts"
            for scfg in self.env_builder.sensor_cfgs
        )
        has_agilex_robot = any(
            "aloha" in str(rcfg.asset_path).lower() or "agilex" in str(rcfg.asset_path).lower()
            for rcfg in self.env_builder.robot_cfgs
        )
        if has_screw_sensor and has_agilex_robot and not self.cfg.sim.timing_override:
            timing = load_lambdasim_defaults()["simulation_overrides"]["aloha_screw"]
            self.cfg.sim.dt = float(timing["dt"])
            self.cfg.decimation = int(timing["decimation"])

        self.physics = LambdaSimPhysics(
            scene=ls_scene,
            physics_dt=float(self.cfg.sim.dt),
            decimation=int(self.cfg.decimation),
            device=self.physics_device,
            env_origins=self.env_origins,
            transform_id_fn=tf_fn,
            own_scene=True,
            publish_particle_geometry=self.renderer_backend_id != "isaac_rtx",
        )
        self._engine = EngineContext(self.physics).initialize()

        camera_specs: list[tuple[Any, NeutralCameraSpec]] = []
        for scfg in self.env_builder.sensor_cfgs:
            if isinstance(scfg.native_cfg, NeutralCameraSpec):
                camera_specs.append((scfg, scfg.native_cfg))

        render_cfg = dict(self.cfg.render or {})
        spp = int(render_cfg.get("spp", render_cfg.get("samples_per_pixel", 16)))
        max_bounce = int(render_cfg.get("max_bounce", render_cfg.get("max_bounces", 12)))
        enable_path_tracing = bool(render_cfg.get("enable_path_tracing", True))
        enable_denoising = bool(render_cfg.get("enable_denoising", True))
        enable_oidn_denoising = bool(render_cfg.get("enable_oidn_denoising", False))
        enable_taa = bool(render_cfg.get("enable_taa", True))
        if camera_specs:
            if self._uses_usd_stage:
                from .isaac_rtx_bridge import create_isaac_rtx_renderer

                self.renderer, self._isaac_object_paths, self._owned_isaac_sim = create_isaac_rtx_renderer(
                    num_envs=self.num_envs,
                    physics=self.physics,
                    actor_records=actor_records,
                    robot_records=robot_records,
                    fluid_records=fluid_records,
                    env_origins=self.env_origins,
                    device=self.device,
                    physics_dt=float(self.cfg.sim.dt),
                    render_options=dict(render_cfg, backend=self.renderer_backend_id),
                    transparent_foreground=any(
                        getattr(scfg.wrapper, "transparent_foreground", False) for scfg, _ in camera_specs
                    ),
                    background_cfg=self.cfg.background if isinstance(self.cfg.background, Mapping) else None,
                    renderer_factory=self._renderer_factory,
                )
                self._engine.connect_renderer(self.renderer)
                active_stage = self._owned_isaac_sim.stage if self._owned_isaac_sim is not None else None
                if active_stage is None:
                    try:
                        from isaaclab.sim import SimulationContext

                        sim_inst = SimulationContext.instance()
                        active_stage = sim_inst.stage if sim_inst is not None else None
                    except Exception:
                        active_stage = None
                prepare_hooks = []
                if active_stage is not None:
                    from .isaac_rtx_bridge import CollapsedBodyVisualSync

                    self._collapsed_visual_sync = CollapsedBodyVisualSync(
                        stage=active_stage,
                        physics=self.physics,
                        actor_records=actor_records,
                        robot_records=robot_records,
                        num_envs=self.num_envs,
                        device=self.device,
                    )
                    prepare_hooks.append(self._collapsed_visual_sync.update)
                if fluid_records and self.renderer_backend_id == "ovrtx":
                    from .isaac_rtx_bridge import ovrtx_fluid_update

                    prepare_hooks.append(ovrtx_fluid_update(
                        active_stage, self._engine.fabric, self._isaac_object_paths, self.physics, fluid_records
                    ))
                elif fluid_records and active_stage is not None:
                    from .isaac_rtx_bridge import LambdaSimFluidSurfaceBridge

                    self._fluid_surface_bridge = LambdaSimFluidSurfaceBridge(
                        stage=active_stage,
                        physics=self.physics,
                        fluid_records=fluid_records,
                        num_envs=self.num_envs,
                        device=self.device,
                    )
                    prepare_hooks.append(self._fluid_surface_bridge.update)
                if prepare_hooks:
                    def _prepare_capture_all(*, env_ids=None):
                        # LambdaSim publishes a single Fabric snapshot for all environments.
                        for update in prepare_hooks:
                            update()
                    self._engine._prepare_capture = _prepare_capture_all
            else:
                self.renderer = NativeLambdaSimRenderer(
                    scene=ls_scene,
                    device=self.device,
                    spp=spp,
                    max_bounce=max_bounce,
                    enable_path_tracing=enable_path_tracing,
                    enable_denoising=enable_denoising,
                    enable_oidn_denoising=enable_oidn_denoising,
                    enable_taa=enable_taa,
                    domelight=True,
                    env_origins=self.env_origins,
                    max_resident=render_cfg.get("max_resident"),
                    fluid_surfaces=tuple(fluid_surfaces),
                ).initialize()
                self._engine.connect_renderer(self.renderer)
                self.renderer.prepare_stage(ls_scene, self.num_envs)
        else:
            self.renderer = None

        for rec in actor_records:
            actor = _LambdaSimActor(
                world=self,
                cfg=rec["cfg"],
                entity=rec["entity"],
                entries=rec["entries"],
                is_static=rec["is_static"],
                static_pose_env=rec["pose_env"],
                bbox=rec["bbox"],
                options=rec.get("options"),
                wrapped_paths=rec.get("wrapped_paths", ()),
                is_kinematic=bool(rec.get("is_kinematic", False)),
            )
            self.actor_manager.register(actor)
            cfg_mass = getattr(rec["cfg"], "mass", None)
            if cfg_mass is None:
                cfg_mass = (rec["cfg"].metadata or {}).get("mass")
            if (cfg_mass is not None and not actor.is_static and not actor.is_articulation
                    and actor._has_free_joint and not (rec["cfg"].metadata or {}).get("procedural_box")):
                actor.set_mass(float(cfg_mass))
            if not actor.is_static and actor._has_free_joint:
                actor.set_poses(Pose(rec["pose_env"], device="cpu"), frame="env")
            if actor.is_articulation and actor.joint_paths:
                self._apply_actor_initial_qpos(actor, rec.get("options") or {})

        # Register contact sensors declared via task.contact_sensor(...) or pair contact sensors (e.g. screw)
        for scfg in self.env_builder.sensor_cfgs:
            if isinstance(scfg.native_cfg, NeutralCameraSpec):
                continue
            smeta = getattr(scfg, "metadata", None) or {}
            ncfg = getattr(scfg, "native_cfg", None)
            if smeta.get("kind") == "autobio_screw_contacts" or "pairs" in smeta:
                pairs = smeta.get("pairs") or ()
                fields = smeta.get("output_fields") or smeta.get("observation_fields") or ("contacts",)
                if smeta.get("kind") == "autobio_screw_contacts":
                    from .autobio_screw_loose.extension import ScrewSensor
                    self.sensor_manager.register_contact(ScrewSensor(self, scfg.name, pairs), scfg)
                    continue
                pcs = _LambdaSimPairContactSensor(
                    world=self,
                    name=scfg.name,
                    pairs=pairs,
                    fields=fields,
                )
                self.sensor_manager.register_contact(pcs, scfg)
            elif smeta.get("contact_sensor") or (ncfg is not None and hasattr(ncfg, "filter_prim_paths_expr")):
                targets = smeta.get("target_prims") or (getattr(ncfg, "filter_prim_paths_expr", ()) if ncfg is not None else ())
                fields = smeta.get("observation_fields") or ("contact_pos_w",)
                cs = _LambdaSimContactSensor(
                    world=self,
                    name=scfg.name,
                    source_prim=scfg.prim_path or (getattr(ncfg, "prim_path", "") if ncfg is not None else ""),
                    target_prims=targets,
                    fields=fields,
                )
                self.sensor_manager.register_contact(cs, scfg)

        for frec in fluid_records:
            f_actor = _LambdaSimFluidActor(
                world=self,
                cfg=frec["cfg"],
                entity=frec["entity"],
                particle_count=frec["particle_count"],
                material_ids=frec["material_ids"],
                appearance_ids=frec["appearance_ids"],
                particle_size_m=frec["particle_size_m"],
                rest_density=frec["rest_density"],
            )
            self.actor_manager.register(f_actor)
        if fluid_records:
            self.physics.forward()
            all_envs = tuple(range(self.num_envs))
            for frec in fluid_records:
                frec["solver"].on_rigid_reset_synced(env_ids=all_envs)

        for rec in robot_records:
            robot = _LambdaSimRobot(
                world=self,
                cfg=rec["cfg"],
                entity=rec["entity"],
                root_pose_env=rec["pose_env"],
                bbox=rec["bbox"],
                is_mobile=bool(rec.get("is_mobile", False)),
            )
            self.robot_manager.register(robot)
            if robot.is_mobile and robot._root_free_vadr is not None:
                robot.set_root_pose(Pose(rec["pose_env"], device="cpu"), frame="env")
            default_q = rec["cfg"].metadata.get("default_qpos")
            if default_q is not None and len(default_q) == len(robot.joint_names):
                q_tensor = torch.tensor(default_q, dtype=torch.float32, device=self.device).unsqueeze(0).expand(self.num_envs, -1)
                self.physics.set_joint_positions(robot.joint_names, q_tensor, sync_targets=True)
                robot.target_qpos = q_tensor.clone()
        self.robot_manager.record_origins()
        self.resolved_parameters = parameter_report(self, solver, self._contact_rules)

        if self.renderer is not None:
            origins_t = self.env_origins.to(device=self.device, dtype=torch.float32)
            for scfg, spec in camera_specs:
                if spec.kind == "static":
                    eye_local = torch.tensor(spec.position, dtype=torch.float32, device=self.device)
                    fwd = torch.tensor(spec.forward, dtype=torch.float32, device=self.device)
                    left = torch.tensor(spec.left, dtype=torch.float32, device=self.device)
                    up_v = torch.linalg.cross(fwd, left)
                    if float(torch.linalg.norm(up_v).item()) < 1e-6:
                        up_v = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=self.device)
                    else:
                        up_v = up_v / torch.linalg.norm(up_v)
                    eyes = origins_t + eye_local
                    targets = eyes + fwd
                    decl = make_camera_declaration(
                        num_envs=self.num_envs,
                        width=spec.width,
                        height=spec.height,
                        data_types=spec.data_types,
                        vfov_deg=spec.vfov_deg,
                        eyes=eyes,
                        targets=targets,
                        up=up_v,
                        clipping_range=spec.clipping_range,
                        device=self.device,
                    )
                elif spec.kind == "wrist":
                    parent_robot = scfg.parent or "robot"
                    robot = self.robot_manager.get(parent_robot)
                    link_path = robot.resolve_link(spec.parent_link)
                    target_body, alias_rel_pose = self.physics.resolve_mount_target(link_path)
                    local_m = _wxyz_pos_to_mat4(spec.local_position, spec.local_orientation_wxyz)
                    conv = _SAPIEN_TO_OPENGL if spec.frame_convention == "sapien_camera" else np.eye(4, dtype=np.float32)
                    local_tf = torch.as_tensor(local_m @ conv, dtype=torch.float32, device=self.device)
                    if alias_rel_pose is not None:
                        local_tf = pose_xyzw_to_matrix(alias_rel_pose) @ local_tf
                    mount_ids = None
                    if target_body is not None:
                        mount_ids = tuple(
                            self.physics.format_transform_id(e, target_body) for e in range(self.num_envs)
                        )
                    else:
                        # No live parent: this link is already in its env frame.
                        # Unmounted cameras need world coordinates, including the grid origin.
                        local_tf[:, :3, 3] += origins_t
                    decl = make_camera_declaration(
                        num_envs=self.num_envs,
                        width=spec.width,
                        height=spec.height,
                        data_types=spec.data_types,
                        vfov_deg=spec.vfov_deg,
                        mount_object_ids=mount_ids,
                        local_transforms=local_tf,
                        clipping_range=spec.clipping_range,
                        device=self.device,
                    )
                else:
                    raise ValueError(f"Unsupported camera kind: {spec.kind!r}")
                mix_cfg = scfg.wrapper
                if mix_cfg is not None and hasattr(mix_cfg, "prepare_native_cfg"):
                    decl = mix_cfg.prepare_native_cfg(decl, world=self)
                if self._uses_usd_stage:
                    from .isaac_rtx_bridge import IsaacRTXCameraAdapter

                    cam_paths = tuple(f"/World/envs/env_{e}/cameras/{spec.name}" for e in range(self.num_envs))
                    sensor = IsaacRTXCameraAdapter(
                        decl,
                        self.renderer,
                        name=spec.name,
                        camera_paths=cam_paths,
                        device=self.device,
                        vfov_deg=float(spec.vfov_deg),
                    )
                else:
                    sensor = self.renderer.create_camera(decl, device=self.device)
                wrapped_sensor = None
                if mix_cfg is not None:
                    from roboevolve.scene.sensor.sensors.camera_mix_3dgs import CameraMix3DGS

                    wrapped_sensor = CameraMix3DGS(
                        sensor,
                        mix_cfg,
                        world=self,
                        env_origins=self.env_origins.to(self.device),
                    )
                self.sensor_manager.register(scfg, spec, sensor, wrapper=wrapped_sensor)

        self._engine.forward()
        if cloth_actors:
            cloth_name, _ = cloth_actors[0]
            cloth_actor = self.actor_manager.get(cloth_name)
            self._xpbd_cloth_name = cloth_name
            compiled_positions = cloth_actor.particles().clone()
            compiled_pose = cloth_actor.cfg.pose[:][0].to(
                device=self.device,
                dtype=torch.float32,
            )
            compiled_pose_env = compiled_pose.expand(self.num_envs, 7).clone()
            target_pose_env = cloth_actor.cfg.pose[:].to(
                device=self.device,
                dtype=torch.float32,
            )
            if target_pose_env.shape[0] == 1 and self.num_envs > 1:
                target_pose_env = target_pose_env.expand(self.num_envs, 7).clone()
            if target_pose_env.shape != compiled_pose_env.shape:
                raise ValueError(
                    f"Cloth pose for {cloth_name!r} requires one row per environment"
                )
            self._xpbd_canonical_positions = compiled_positions
            self._xpbd_canonical_pose_env = compiled_pose_env
            initial_positions = self._xpbd_positions_for_episode_pose(
                canonical_pose_env=compiled_pose_env,
                new_pose_env=target_pose_env,
                env_ids=tuple(range(self.num_envs)),
            )
            self.physics.set_soft_episode_state(
                cloth_name,
                initial_positions,
                env_ids=tuple(range(self.num_envs)),
            )
            ls_scene.reset(env_ids=tuple(range(self.num_envs)))
            self.physics.forward()
            self._xpbd_canonical_positions = initial_positions
            self._xpbd_canonical_pose_env = target_pose_env
        self._initial_state = self.physics.get_state()
        self._initial_static_state = {
            a.name: a.get_poses(frame="world")[:].clone()
            for a in self.actor_manager.values()
            if a.is_static
        }

        self.action_manager.register_world(self)
        for manager in (self.observation_manager, self.perception_manager):
            if manager is None:
                continue
            if manager is self.perception_manager and self.world_id in getattr(manager, "world_ids", ()):
                continue
            manager.register_world(
                world_id=self.world_id,
                world=self,
                components=self.scene,
                env_nums=self.num_envs,
            )
            manager.initialize(
                world_id=self.world_id,
                env_nums=self.num_envs,
                sim=None,
                scene=self.scene,
            )
        if self.observation_manager is not None:
            for prefix, source in (
                ("layout", self.layout_source),
                ("actor", self.actor_manager),
                ("robot", self.robot_manager),
                ("sensor", self.sensor_manager),
                ("background", self.background_manager),
            ):
                self.observation_manager.register_source(
                    world_id=self.world_id, prefix=prefix, source=source
                )

        self._phase = "ready"
        self.physics.forward()
        self.sensor_manager.begin_frame(self.state)
        self._update_observation()

        if callable(self.env_builder.on_world_created):
            self.env_builder.on_world_created(self)

    def _apply_actor_articulation_options(
        self,
        entity: Any,
        acfg: Any,
        options: Mapping[str, Any],
        *,
        usd_path: Path | None = None,
        usd_paths: Sequence[Path] | None = None,
    ) -> None:
        """Apply compile-time joint_drives, joint_positions, and friction to articulated actors."""
        import re
        from lambdasim.assets.rigid.reader import read_geo_domain_records

        asset = entity.asset_for(0)
        if asset is None or asset.geo_domain is None:
            return
        records = read_geo_domain_records(entity.name, asset.geo_domain)
        if records is None:
            return

        movable_joints: list[tuple[str, str]] = []
        for rec in records.joints:
            jpath = str(rec.get("path") or "")
            if not jpath:
                continue
            jtype = str(rec.get("type_name") or "").lower()
            if "fixed" in jtype:
                continue
            short = jpath.rsplit("/", 1)[-1]
            movable_joints.append((jpath, short))

        if not movable_joints:
            return

        def _match_joints(exprs: Sequence[str] | str) -> list[str]:
            patterns = [exprs] if isinstance(exprs, str) else list(exprs)
            matched: list[str] = []
            for jpath, short in movable_joints:
                if any(re.fullmatch(pat, short) or re.fullmatch(pat, jpath) for pat in patterns):
                    matched.append(jpath)
            return matched

        joint_drives = options.get("joint_drives")
        if isinstance(joint_drives, Mapping):
            actor_ov = {}
            sim_cfg = getattr(getattr(self, "cfg", None), "sim", None)
            if sim_cfg is not None:
                actor_ov = (getattr(sim_cfg, "actor_joint_overrides", None) or {}).get(getattr(acfg, "name", ""), {}) or {}
            for drv_name, drv in joint_drives.items():
                if not isinstance(drv, Mapping):
                    continue
                if isinstance(actor_ov.get(drv_name), Mapping):
                    drv = {**drv, **actor_ov[drv_name]}
                exprs = drv.get("joint_names_expr") or (".*",)
                jpaths = _match_joints(exprs)
                if not jpaths:
                    continue
                kp = float(drv["stiffness"]) if drv.get("stiffness") is not None else None
                kd = float(drv["damping"]) if drv.get("damping") is not None else None
                eff = float(drv["effort_limit_sim"]) if drv.get("effort_limit_sim") is not None else (
                    float(drv["effort_limit"]) if drv.get("effort_limit") is not None else None
                )
                # MuJoCo has a single dof_frictionloss; prefer dynamic_friction when authored
                # alongside static friction so moving hinges do not incur static breakaway drag.
                fric_val = drv.get("dynamic_friction") if drv.get("dynamic_friction") is not None else drv.get("friction")
                fric = float(fric_val) if fric_val is not None else None
                if fric is not None:
                    entity.set_joint_properties(joints=jpaths, friction=fric)
                if any(v is not None for v in (kp, kd, eff)):
                    if kp == 0.0 and (kd is not None and kd > 0.0):
                        # Pure damping / passive resistance joint (e.g. door hinge, rocker, drawer)
                        entity.set_joint_properties(joints=jpaths, passive_damping=kd)
                        entity.set_actuator_properties(
                            joints=jpaths,
                            mode="position",
                            stiffness=0.0,
                            damping=0.0,
                            effort_limit=eff,
                        )
                    else:
                        entity.set_actuator_properties(
                            joints=jpaths,
                            mode="position",
                            stiffness=kp,
                            damping=kd,
                            effort_limit=eff,
                        )

        # Holding friction belongs to each asset variant, not to env 0.
        # Group identical sources so each USD is read once, but scope overrides
        # to the external environment IDs selecting that source.
        sources = list(usd_paths or getattr(acfg, "resource_paths", ()) or ())
        if not sources:
            source = usd_path or getattr(acfg, "asset_path", None)
            sources = [source] if source is not None else []
        grouped_sources: dict[str, list[int]] = {}
        for env_id, source in enumerate(sources):
            grouped_sources.setdefault(str(source), []).append(env_id)
        from pxr import Usd
        for source, env_ids in grouped_sources.items():
            st = Usd.Stage.Open(source)
            if st is None:
                raise RuntimeError(f"Cannot read articulation friction from {source}")
            asset = entity.asset_for(env_ids[0])
            variant_records = read_geo_domain_records(entity.name, asset.geo_domain)
            j_by_short = {
                str(rec["path"]).rsplit("/", 1)[-1]: str(rec["path"])
                for rec in variant_records.joints
                if rec.get("path") and "fixed" not in str(rec.get("type_name", "")).lower()
            }
            for prim in st.Traverse():
                pname = prim.GetName()
                if pname not in j_by_short:
                    continue
                for aname in ("newton:friction", "physxJointAxis:angular:staticFrictionEffort", "physxJointAxis:linear:staticFrictionEffort"):
                    attr = prim.GetAttribute(aname)
                    value = attr.Get() if attr else None
                    if value is not None and float(value) >= 0.0:
                        entity.set_joint_properties(
                            joints=[j_by_short[pname]], friction=float(value),
                            env_ids=env_ids if usd_paths else None,
                        )
                        break

        # Resolve per-environment initial state BEFORE compilation validates limits.
        # joint_positions is only a fallback; initial_qpos may calibrate each
        # asset differently, so never broadcast env 0 before applying that map.
        initial_by_joint = {}
        jpos_map = options.get("joint_positions")
        if isinstance(jpos_map, Mapping):
            for pat, val in jpos_map.items():
                if val is not None:
                    for jpath in _match_joints(pat):
                        initial_by_joint[jpath] = val
        init_q = options.get("initial_qpos")
        if isinstance(init_q, Mapping):
            for jpath, short in movable_joints:
                if short in init_q:
                    initial_by_joint[jpath] = init_q[short]
        for jpath, value in initial_by_joint.items():
            if isinstance(value, (list, tuple)):
                if len(value) != self.num_envs:
                    raise ValueError(
                        f"{jpath}: initial_qpos needs {self.num_envs} values, got {len(value)}"
                    )
                for env_id, position in enumerate(value):
                    entity.set_joint_properties(
                        joints=[jpath], initial_position=float(position), env_ids=[env_id],
                    )
            else:
                entity.set_joint_properties(joints=[jpath], initial_position=float(value))

    def _apply_actor_initial_qpos(self, actor: _LambdaSimActor, options: Mapping[str, Any]) -> None:
        """Apply initial_qpos / joint_positions to an articulated actor after finalize()."""
        import re

        n_envs = self.num_envs
        n_j = len(actor.joint_names)
        if n_j == 0:
            return
        q = actor.get_qpos().clone()
        changed = False

        jpos_map = options.get("joint_positions")
        if isinstance(jpos_map, Mapping):
            for pat, val in jpos_map.items():
                if val is None:
                    continue
                for idx, jname in enumerate(actor.joint_names):
                    if re.fullmatch(str(pat), jname) or re.fullmatch(str(pat), actor.joint_paths[idx]):
                        q[:, idx] = float(val)
                        changed = True

        init_q = options.get("initial_qpos")
        if init_q is not None:
            if isinstance(init_q, Mapping):
                for jname, vals in init_q.items():
                    if jname in actor.joint_names:
                        idx = actor.joint_names.index(jname)
                        if isinstance(vals, (list, tuple)):
                            for e in range(min(n_envs, len(vals))):
                                q[e, idx] = float(vals[e])
                        else:
                            q[:, idx] = float(vals)
                        changed = True
            else:
                t = torch.as_tensor(init_q, dtype=torch.float32, device=q.device)
                if t.ndim == 1 and t.numel() == n_j:
                    q[:] = t.unsqueeze(0).expand(n_envs, n_j)
                    changed = True
                elif t.ndim == 2 and t.shape == (n_envs, n_j):
                    q[:] = t
                    changed = True

        if changed:
            actor.set_qpos(q, sync_targets=True)

    @staticmethod
    def _pick_indexed_param(value: Any, index: int) -> float | None:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            if not value:
                return None
            return float(value[min(index, len(value) - 1)])
        return float(value)

    @classmethod
    def _apply_robot_dynamics_overrides(
        cls,
        entity: Any,
        rmeta: Mapping[str, Any],
        overrides: Mapping[str, Any],
        locked_joints: tuple[str, ...],
        *,
        has_oven: bool = False,
    ) -> None:
        """Apply compile-time robot gravcomp, armature, passive_damping, and PD gains before finalize()."""
        from lambdasim.assets.rigid.reader import read_geo_domain_records

        merged = dict(rmeta)
        merged.update(dict(overrides))
        if bool(merged.get("disable_gravity", False)):
            entity.set_body_properties(gravcomp=1.0)

        asset = entity.asset_for(0)
        if asset is None or asset.geo_domain is None:
            return
        records = read_geo_domain_records(entity.name, asset.geo_domain)
        if records is None:
            return
        base_mass = merged.get("base_mass")
        base_inertia_diag = merged.get("base_inertia_diag")
        if (base_mass is not None or base_inertia_diag is not None) and records.bodies:
            root_bpath = None
            for target_suffix in ("/inertial_link", "/base_link", "/footprint"):
                for rec in records.bodies:
                    bpath = str(rec.get("path") or "")
                    if bpath.endswith(target_suffix) or bpath == target_suffix:
                        root_bpath = bpath
                        break
                if root_bpath is not None:
                    break
            if root_bpath is None:
                root_bpath = str(records.bodies[0].get("path") or "")
            if root_bpath:
                kw: dict[str, Any] = {"links": [root_bpath]}
                if base_mass is not None:
                    kw["mass"] = float(base_mass)
                if base_inertia_diag is not None:
                    iv = float(base_inertia_diag)
                    kw["inertia"] = [[iv, 0.0, 0.0], [0.0, iv, 0.0], [0.0, 0.0, iv]]
                entity.set_body_properties(**kw)
        disabled_col_links = tuple(str(v) for v in (merged.get("disabled_collision_links") or ()))
        if disabled_col_links:
            dis_geoms = [
                str(grec.get("path") or "")
                for grec in records.colliders
                if any(
                    f"/{lname}/" in str(grec.get("path") or "") or str(grec.get("path") or "").endswith(f"/{lname}")
                    for lname in disabled_col_links
                )
            ]
            if dis_geoms:
                entity.set_contact_properties(geoms=dis_geoms, collision_enabled=False)
        locked_set = set(locked_joints)
        jpath_by_key: dict[str, str] = {}
        for rec in records.joints:
            jpath = str(rec.get("path") or "")
            if not jpath:
                continue
            jtype = str(rec.get("type_name") or "").lower()
            if "fixed" in jtype:
                continue
            short = jpath.rsplit("/", 1)[-1]
            if jpath in locked_set or short in locked_set:
                continue
            jpath_by_key[jpath] = jpath
            jpath_by_key.setdefault(short, jpath)

        arm_stiff = merged.get("joint_stiffness")
        arm_damp = merged.get("joint_damping")
        arm_force = merged.get("joint_max_force")
        arm_armature = merged.get("joint_armature")
        arm_pdamp = merged.get("joint_passive_damping")
        if has_oven:
            # Preserve the existing oven defaults unless a world explicitly overrides them.
            merged.update(gripper_stiffness=1000.0, gripper_damping=50.0, gripper_max_force=100.0)
            merged.update(overrides)
        grip_stiff = merged.get("gripper_stiffness")
        grip_damp = merged.get("gripper_damping")
        grip_force = merged.get("gripper_max_force")
        grip_armature = merged.get("gripper_armature")
        grip_pdamp = merged.get("gripper_passive_damping")

        manipulation = merged.get("manipulation") or {}
        for arm_info in manipulation.values():
            arm_joints = tuple(arm_info.get("arm_joints") or ())
            for idx, jname in enumerate(arm_joints):
                jpath = jpath_by_key.get(str(jname))
                if jpath is None:
                    continue
                arm_val = cls._pick_indexed_param(arm_armature, idx)
                pd_val = cls._pick_indexed_param(arm_pdamp, idx)
                if arm_val is not None or pd_val is not None:
                    entity.set_joint_properties(
                        joints=jpath,
                        armature=arm_val,
                        passive_damping=pd_val,
                    )
                kp = cls._pick_indexed_param(arm_stiff, idx)
                kd = cls._pick_indexed_param(arm_damp, idx)
                eff = cls._pick_indexed_param(arm_force, idx)
                if kp is not None or kd is not None or eff is not None:
                    entity.set_actuator_properties(
                        joints=jpath,
                        mode="position",
                        stiffness=kp,
                        damping=kd,
                        effort_limit=eff,
                    )

            grip_joints = tuple(arm_info.get("gripper_joints") or ())
            for idx, jname in enumerate(grip_joints):
                jpath = jpath_by_key.get(str(jname))
                if jpath is None:
                    continue
                g_arm_val = cls._pick_indexed_param(grip_armature, idx)
                g_pd_val = cls._pick_indexed_param(grip_pdamp, idx)
                if g_arm_val is not None or g_pd_val is not None:
                    entity.set_joint_properties(
                        joints=jpath,
                        armature=g_arm_val,
                        passive_damping=g_pd_val,
                    )
                kp = cls._pick_indexed_param(grip_stiff, idx)
                kd = cls._pick_indexed_param(grip_damp, idx)
                eff = cls._pick_indexed_param(grip_force, idx)
                if kp is not None or kd is not None or eff is not None:
                    entity.set_actuator_properties(
                        joints=jpath,
                        mode="position",
                        stiffness=kp,
                        damping=kd,
                        effort_limit=eff,
                    )

        grip_friction = merged.get("gripper_friction")
        grip_links = tuple(merged.get("gripper_links") or ())
        if grip_friction and grip_links:
            lpath_by_key: dict[str, str] = {}
            for rec in records.bodies:
                lpath = str(rec.get("path") or "")
                if not lpath:
                    continue
                lpath_by_key[lpath] = lpath
                lpath_by_key.setdefault(lpath.rsplit("/", 1)[-1], lpath)
            resolved_links = [lpath_by_key[k] for k in grip_links if k in lpath_by_key]
            if resolved_links:
                fric = list(grip_friction)
                entity.set_contact_properties(
                    links=resolved_links,
                    sliding_friction=float(fric[0]),
                    torsional_friction=float(fric[1]) if len(fric) > 1 else None,
                    rolling_friction=float(fric[2]) if len(fric) > 2 else None,
                )

        aux_drives = merged.get("auxiliary_joint_drives") or {}
        if isinstance(aux_drives, Mapping):
            for jname, drv in aux_drives.items():
                if not isinstance(drv, Mapping):
                    continue
                jpath = jpath_by_key.get(str(jname))
                if jpath is None:
                    continue
                kp = float(drv["stiffness"]) if drv.get("stiffness") is not None else None
                kd = float(drv["damping"]) if drv.get("damping") is not None else None
                eff = float(drv["max_force"]) if drv.get("max_force") is not None else None
                tpos = float(drv["target_position"]) if drv.get("target_position") is not None else None
                if any(v is not None for v in (kp, kd, eff, tpos)):
                    entity.set_actuator_properties(
                        joints=jpath,
                        mode="position",
                        stiffness=kp,
                        damping=kd,
                        effort_limit=eff,
                        target_position=tpos,
                    )

    def _build_mujoco_solver(self):
        """Construct MujocoEktroSolver from defaults.yml merged with sim.solver_cfg & sim.contact_cfg."""
        from dataclasses import fields as dc_fields, replace
        from lambdasim import MujocoBuildConfig, MujocoEktroSolver, MujocoPhysicsOptions

        defaults = load_lambdasim_defaults()
        solver_cfg = dict(defaults.get("solver") or {})
        raw_solver = getattr(self.cfg.sim, "solver_cfg", None)
        if isinstance(raw_solver, Mapping):
            solver_cfg.update(dict(raw_solver))

        contact_cfg = dict(defaults.get("contact") or {})
        raw_contact = getattr(self.cfg.sim, "contact_cfg", None)
        if isinstance(raw_contact, Mapping):
            contact_cfg.update(dict(raw_contact))

        phys_field_names = {f.name for f in dc_fields(MujocoPhysicsOptions)}
        phys_kwargs = {
            k: v for k, v in solver_cfg.items() if k in phys_field_names and v is not None
        }
        build_field_names = {f.name for f in dc_fields(MujocoBuildConfig)}
        build_kwargs = {
            k: v for k, v in solver_cfg.items() if k in build_field_names and v is not None
        }
        build_kwargs.setdefault("nconmax", 512)
        build_kwargs.setdefault("njmax", 2048)

        contact_dict: dict[str, Any] = {}
        condim = contact_cfg.get("condim", contact_cfg.get("default_condim"))
        if condim is not None:
            contact_dict["condim"] = int(condim)
        friction = contact_cfg.get("friction", contact_cfg.get("default_friction"))
        if friction is not None:
            contact_dict["friction"] = tuple(float(v) for v in friction)
        solref = contact_cfg.get("solref")
        if solref is not None:
            contact_dict["solref"] = tuple(float(v) for v in solref)
        elif contact_cfg.get("contact_ke") is not None and contact_cfg.get("contact_kd") is not None:
            contact_dict["solref"] = convert_contact_ke_kd_to_solref(
                float(contact_cfg["contact_ke"]),
                float(contact_cfg["contact_kd"]),
            )
        solimp = contact_cfg.get("solimp")
        if solimp is not None:
            contact_dict["solimp"] = tuple(float(v) for v in solimp)

        stops = defaults.get("joint_stops", {})

        rules = getattr(self, "_contact_rules", None)

        def configure_stops(desc):
            joints = []
            for joint in desc.joints:
                # Ignore the actor mount name when looking up its asset-local joint.
                profile = stops.get(joint.path.lstrip("/").partition("/")[2])
                if profile is not None:
                    joint = replace(joint, limit_solref=tuple(profile["solref"]),
                                    limit_solimp=tuple(profile["solimp"]))
                joints.append(joint)
            desc = replace(desc, joints=tuple(joints))
            if rules is not None and (rules.rules or rules.stops):
                return rules.apply(desc)
            return desc

        substep_count = int(solver_cfg.get("substep_count") or 1)
        use_graph = bool(solver_cfg.get("use_graph", True)) and supports_graph_capture(getattr(self, "physics_device", self.device))
        solver = MujocoEktroSolver(
            physics_options=MujocoPhysicsOptions(**phys_kwargs),
            build_config=MujocoBuildConfig(**build_kwargs),
            contact=contact_dict or None,
            configure_dynamics=configure_stops,
            substep_count=substep_count,
            use_graph=use_graph,
        )
        if rules is not None and rules.priorities:
            if not hasattr(solver, "model_extension"):
                raise RuntimeError("Link priorities require LambdaSim with per-solver model extensions")
            solver.model_extension = rules
        return solver

    def _build_xpbd_solver(
        self,
        cloth_name: str,
        cloth_options: Mapping[str, Any],
        *,
        rigid_entities: Mapping[str, Any],
        actor_records: Mapping[str, Mapping[str, Any]],
    ):
        """Construct packed XPBD cloth coupling from defaults and task overrides."""
        from lambdasim import (
            RigidCollisionProxy,
            SyntheticBoxCollider,
            XPBDCloth,
            XPBDConfig,
            XPBDContact,
            XPBDSolver,
        )

        defaults = load_lambdasim_defaults()
        config = dict(defaults.get("xpbd") or {})
        raw_overrides = cloth_options.get("solver_options") or {}
        if not isinstance(raw_overrides, Mapping):
            raise TypeError(f"Cloth actor {cloth_name!r} solver_options must be a mapping")
        config.update(dict(raw_overrides))

        cloth_config = dict(config.get("cloth") or {})
        cloth = XPBDCloth(
            contact_material=str(cloth_config["contact_material"]),
            collision_group=str(cloth_config["collision_group"]),
            distance_stiffness_scale=float(cloth_config["distance_stiffness_scale"]),
            bend_stiffness_scale=float(cloth_config["bend_stiffness_scale"]),
        )

        colliders = {}
        for name, values in dict(config.get("rigid_colliders") or {}).items():
            if not isinstance(values, Mapping):
                raise TypeError(f"XPBD rigid collider {name!r} must be a mapping")
            raw_selectors = values.get("geometry_selectors", ())
            if isinstance(raw_selectors, (str, bytes)) or not isinstance(raw_selectors, Sequence):
                raise TypeError(f"XPBD rigid collider {name!r} geometry_selectors must be a sequence")
            selectors = tuple(
                CollisionGeometrySelector.from_config(item)
                for item in raw_selectors
            )
            direct_geometry_paths = tuple(str(path) for path in values.get("geometry_paths", ()))
            if selectors and direct_geometry_paths:
                raise ValueError(
                    f"XPBD rigid collider {name!r} must use geometry_selectors or geometry_paths, not both"
                )
            geometry_paths = (
                resolve_collider_geometry_paths(
                    selectors,
                    rigid_entities,
                    num_envs=self.num_envs,
                )
                if selectors
                else direct_geometry_paths
            )
            colliders[str(name)] = RigidCollisionProxy(
                contact_material=str(values["contact_material"]),
                collision_group=str(values["collision_group"]),
                body_paths=tuple(str(path) for path in values.get("body_paths", ())),
                world_geom_paths=tuple(str(path) for path in values.get("world_geom_paths", ())),
                geometry_paths=geometry_paths,
            )

        synthetic_colliders = {}
        for name, values in dict(config.get("synthetic_colliders") or {}).items():
            if not isinstance(values, Mapping):
                raise TypeError(f"XPBD synthetic collider {name!r} must be a mapping")
            source_actor = str(values["source_actor"])
            actor_record = actor_records.get(source_actor)
            if actor_record is None:
                raise ValueError(f"XPBD synthetic collider {name!r} references unknown actor {source_actor!r}")
            surfaces = tuple(
                entry.metadata.get("surface")
                for entry in actor_record["entries"]
            )
            if any(surface is None for surface in surfaces):
                raise ValueError(f"XPBD synthetic collider {name!r} requires surface metadata on every actor variant")
            bounds = values["bounds"]
            thickness = float(values["thickness"])
            poses = resolve_surface_box_poses(
                actor_record["pose_env"],
                surfaces,
                bounds=bounds,
                thickness=thickness,
            )
            lower = tuple(float(value) for value in bounds[0])
            upper = tuple(float(value) for value in bounds[1])
            synthetic_colliders[str(name)] = SyntheticBoxCollider(
                contact_material=str(values["contact_material"]),
                collision_group=str(values["collision_group"]),
                half_extents=(
                    0.5 * (upper[0] - lower[0]),
                    0.5 * (upper[1] - lower[1]),
                    0.5 * thickness,
                ),
                poses=poses,
            )

        contact_config = dict(config.get("contact") or {})
        contact = XPBDContact(
            default_friction=float(contact_config["default_friction"]),
            enabled_group_pairs=tuple(
                (str(left), str(right)) for left, right in contact_config.get("enabled_group_pairs", ())
            ),
            disabled_group_pairs=tuple(
                (str(left), str(right)) for left, right in contact_config.get("disabled_group_pairs", ())
            ),
        )
        return XPBDSolver(
            XPBDConfig(
                cloths={cloth_name: cloth},
                rigid_colliders=colliders,
                synthetic_colliders=synthetic_colliders,
                contact=contact,
                src_paths=tuple(str(path) for path in config.get("src_paths", ())),
                src_tags=tuple(str(tag) for tag in config.get("src_tags", ())),
                substep_count=int(config["substep_count"]),
                constraint_iterations=int(config["constraint_iterations"]),
                collision_passes=int(config["collision_passes"]),
                collision_response_iterations=int(config["collision_response_iterations"]),
                post_collision_passes=int(config["post_collision_passes"]),
                post_collision_response_iterations=int(config["post_collision_response_iterations"]),
                collision_relaxation=float(config["collision_relaxation"]),
                enable_self_collision=bool(config["enable_self_collision"]),
                enable_bending=bool(config["enable_bending"]),
                pair_capacity=int(config["pair_capacity"]),
                contact_capacity=int(config["contact_capacity"]),
                use_graph=bool(config["use_graph"]) and supports_graph_capture(self.physics_device),
                attachment_capture_radius=float(config["attachment_capture_radius"]),
                attachment_stiffness=float(config["attachment_stiffness"]),
                attachment_damping_time=float(config["attachment_damping_time"]),
            )
        )

    def _add_xpbd_attachment(
        self,
        *,
        actor_name: str,
        name: str,
        parent_link: str,
        particle_ids: Sequence[int],
        env_ids: Sequence[int],
    ) -> None:
        """Add one named particle group and refresh the native attachment union."""

        if self._xpbd_solver is None:
            raise RuntimeError("XPBD attachment requires an initialized XPBD solver")
        ids = self._attachment_particle_ids(particle_ids)
        selected = tuple(int(env_id) for env_id in env_ids)
        if any(env_id < 0 or env_id >= self.num_envs for env_id in selected):
            raise ValueError(f"XPBD attachment env_ids must lie in [0, {self.num_envs})")
        proposed = dict(self._xpbd_attachments)
        for env_id in selected:
            key = (str(actor_name), int(env_id), str(name))
            if key in proposed:
                raise ValueError(
                    f"XPBD attachment {name!r} already exists for "
                    f"actor {actor_name!r} in env {env_id}"
                )
            proposed[key] = (ids, str(parent_link))
        self._apply_xpbd_attachment_registry(proposed)
        self._xpbd_attachments = proposed

    def _remove_xpbd_attachment(
        self,
        *,
        actor_name: str,
        name: str,
        env_ids: Sequence[int],
    ) -> None:
        """Remove one named particle group and refresh the native attachment union."""

        if self._xpbd_solver is None:
            raise RuntimeError("XPBD attachment requires an initialized XPBD solver")
        proposed = dict(self._xpbd_attachments)
        missing = []
        for env_id in env_ids:
            key = (str(actor_name), int(env_id), str(name))
            if key not in proposed:
                missing.append(env_id)
            else:
                proposed.pop(key)
        if missing:
            raise KeyError(
                f"XPBD attachment {name!r} does not exist for "
                f"actor {actor_name!r} in envs {missing}"
            )
        self._apply_xpbd_attachment_registry(proposed)
        self._xpbd_attachments = proposed

    def _clear_xpbd_attachments(self, env_ids: Sequence[int]) -> None:
        """Drop all attachment groups for selected environments."""

        selected = set(int(env_id) for env_id in env_ids)
        proposed = {
            key: attachment
            for key, attachment in self._xpbd_attachments.items()
            if key[1] not in selected
        }
        if proposed == self._xpbd_attachments:
            return
        self._apply_xpbd_attachment_registry(proposed)
        self._xpbd_attachments = proposed

    def _apply_xpbd_attachment_registry(
        self,
        attachments: Mapping[
            tuple[str, int, str], tuple[tuple[int, ...], str]
        ],
    ) -> None:
        """Publish the current named groups as Vera's one attachment per env."""

        if self._xpbd_solver is None:
            return
        actors = {key[0] for key in attachments}
        if len(actors) > 1:
            raise NotImplementedError(
                "LambdaSim supports XPBD attachments for one cloth actor"
            )
        particle_ids_by_env: dict[int, set[int]] = {}
        parent_links_by_env: dict[int, list[str]] = {}
        for (_, env_id, _), (ids, parent_link) in attachments.items():
            particle_ids_by_env.setdefault(int(env_id), set()).update(ids)
            links = parent_links_by_env.setdefault(int(env_id), [])
            if parent_link not in links:
                links.append(parent_link)
        # Each registry change replaces the native attachment state atomically.
        # Explicit particle IDs are already the capture result, so the runtime
        # must not run a second collider-distance filter over all colliders.
        self._xpbd_solver.release_attachment(env_ids=tuple(range(self.num_envs)))
        if not particle_ids_by_env:
            return
        self._xpbd_solver.set_attachment(
            env_ids=tuple(sorted(particle_ids_by_env)),
            particle_ids_by_env={
                env_id: tuple(sorted(ids))
                for env_id, ids in particle_ids_by_env.items()
            },
            parent_links_by_env={
                env_id: tuple(paths)
                for env_id, paths in parent_links_by_env.items()
            },
        )

    @staticmethod
    def _attachment_particle_ids(values: Sequence[int]) -> tuple[int, ...]:
        ids = tuple(int(value) for value in values)
        if not ids:
            raise ValueError("XPBD attachment requires at least one particle id")
        if any(value < 0 for value in ids) or len(set(ids)) != len(ids):
            raise ValueError("XPBD attachment particle ids must be unique and nonnegative")
        return ids

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def engine(self) -> EngineContext:
        assert self._engine is not None
        return self._engine

    @property
    def topology_generation(self) -> int:
        return self._topology_generation

    @property
    def resource_generation(self) -> int:
        return self._resource_generation

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def state(self) -> WorldState:
        metadata = {
            **self._metadata,
            "control_dt": float(self.cfg.sim.dt) * int(self.cfg.decimation),
            "episode_ids": list(self._episode_ids),
            "robots": self.robot_manager.descriptions(),
            "actors": self.actor_manager.descriptions(),
            "background": self.background_manager.describe(),
            "collision": self.background_manager.collision_descriptor(),
            "scene_layout": self.layout_source.metadata(),
        }
        return WorldState(self.world_id, self._physics_step_count, self._simulation_time, metadata)

    def initialize(self) -> "LambdaSimWorld":
        if self._phase not in {"created", "ready"}:
            raise RuntimeError(f"World {self.world_id!r} cannot initialize from {self._phase!r}.")
        return self

    def export_observation(self) -> Any:
        if self.observation_manager is None:
            raise RuntimeError("ObservationManager is required to export observations.")
        return self.observation_manager.export_world(
            world_id=self.world_id,
            state=self.state,
            revision=self._revision,
        )

    def _require_ready(self) -> None:
        if self._phase != "ready":
            raise RuntimeError(f"World {self.world_id!r} is not ready (phase={self._phase!r}).")

    def _env_indices(self, env_ids: Any) -> tuple[int, ...]:
        if env_ids is None:
            return tuple(range(self.num_envs))
        if isinstance(env_ids, slice):
            return tuple(range(*env_ids.indices(self.num_envs)))
        if isinstance(env_ids, torch.Tensor):
            return tuple(int(v) for v in env_ids.tolist())
        return tuple(int(v) for v in env_ids)

    def apply_action(self, command: ActionCommand) -> ActionCommand:
        self._require_ready()
        if command.world != self.world_id:
            raise ValueError(f"Action targets World {command.world!r}, expected {self.world_id!r}")
        if self.particle_grasp is not None:
            # Attach or release with the joint target, before the same solver step.
            view = self.observation_manager.create_observation(world_ids=(self.world_id,))
            observation = view.with_metadata({**self.state.metadata, "world_id": self.world_id})
            for interaction in self.particle_grasp(command, observation):
                self.apply_interaction(interaction)
        return self.action_manager.submit(command)

    def apply_interaction(self, interaction: Any) -> Any:
        self._require_ready()
        return self.action_manager.submit_interaction(self.world_id, interaction)

    def place_scene(self, command: PlaceScene) -> None:
        """Apply collision-checked batched poses without advancing physics_step_count."""
        self._require_ready()
        expected = getattr(command, "expected_revision", None)
        if expected is not None and int(expected) != self._revision:
            raise RuntimeError(f"Stale placement revision {expected} != {self._revision}")
        envs = self._env_indices(command.env_ids)
        names = tuple(name for _, name, _ in command.placements)
        if len(set(names)) != len(names):
            raise ValueError("A placement batch cannot repeat a component")

        for kind, name, pose in command.placements:
            if kind == "actor":
                actor = self.actor_manager.get(name)
                actor.set_poses(pose, env_ids=envs, frame="env")
                actor.zero_velocities(env_ids=envs)
            elif kind == "robot":
                robot = self.robot_manager.get(name)
                robot.set_root_pose(pose, env_ids=envs, frame="env")
            else:
                raise ValueError(f"Unknown scene object kind: {kind!r}")

        self.engine.forward()
        self.physics.forward()
        for solver in getattr(self._lambdasim_scene, "_solvers", ()):
            on_rigid_reset = getattr(solver, "on_rigid_reset_synced", None)
            if callable(on_rigid_reset):
                on_rigid_reset(env_ids=envs)
        self.sensor_manager.begin_frame(self.state)
        self._placement_sequence += 1
        self._metadata["placement"] = {"accepted": True, "names": names}
        self._revision += 1
        self._update_observation()

    def create_scene(self, command: Any) -> None:
        raise NotImplementedError("Dynamic topology CreateScene is not yet implemented for LambdaSimWorld")

    def _xpbd_positions_for_episode_pose(
        self,
        *,
        canonical_pose_env: torch.Tensor,
        new_pose_env: torch.Tensor,
        env_ids: tuple[int, ...],
    ) -> torch.Tensor:
        """Rigidly transform canonical cloth particles into a new episode pose."""

        if self._xpbd_canonical_positions is None:
            raise RuntimeError("XPBD canonical cloth positions are not initialized")
        ids = tuple(int(env_id) for env_id in env_ids)
        canonical_pose = canonical_pose_env[list(ids)].to(self.device).clone()
        new_pose = new_pose_env[list(ids)].to(self.device).clone()
        canonical_matrix = Pose(
            canonical_pose, device=self.device
        ).to_transformation_matrix()
        new_matrix = Pose(new_pose, device=self.device).to_transformation_matrix()
        rotation = (
            new_matrix[:, :3, :3]
            @ canonical_matrix[:, :3, :3].transpose(1, 2)
        )
        translation = (
            new_matrix[:, :3, 3]
            - torch.einsum(
                "nij,nj->ni",
                rotation,
                canonical_matrix[:, :3, 3],
            )
        )
        points = self._xpbd_canonical_positions[list(ids)].to(self.device)
        return (
            torch.einsum("nij,npj->npi", rotation, points)
            + translation[:, None, :]
        )

    def randomize_episode_in_place(
        self,
        *,
        pose_seed: int,
        light_seed: int | None = None,
        randomize_lighting: bool = True,
        env_ids: Any = None,
    ) -> dict[str, Any]:
        """Re-randomize movable/fixed-root actor poses and scene lights in place without rebuilding.

        Preserves the finalized Scene, MuJoCo solver, and resident RenderCache slots while
        sampling fresh actor poses for a new rollout episode/global step.
        Set randomize_lighting=False to preserve the authored scene lighting/HDR.
        """
        import math
        import random
        from dataclasses import replace as dc_replace
        from lambdasim.rendering.types import DirectionalLight, DomeLight

        self._require_ready()
        selected = self._env_indices(env_ids)
        if not selected:
            return {"pose_seed": int(pose_seed), "light_seed": None, "repositioned_actors": [], "lights_updated": 0}
        base_lights = getattr(self, "_base_lights", None)
        if randomize_lighting and base_lights and len(set(selected)) != self.num_envs:
            warnings.warn("Preserving world-shared lights during a partial reset", stacklevel=2)
            randomize_lighting = False
        repositioned: list[str] = []

        if self.env_builder is not None:
            for name, sample_pose in self.env_builder.pose_samplers.items():
                if name not in self.actor_manager:
                    continue
                actor = self.actor_manager.get(name)
                is_soft = getattr(actor.entity, "kind", None) == "soft"
                if actor.is_static and not is_soft:
                    continue
                new_pose = sample_pose(self.env_builder.scene_layout.observation(), seed=int(pose_seed))
                vals = new_pose[:].to(device=self.device, dtype=torch.float32)
                sub_vals = vals[list(selected)]
                actor.set_poses(Pose(sub_vals, device=self.device), env_ids=selected, frame="env")
                if is_soft:
                    if name != self._xpbd_cloth_name:
                        raise RuntimeError(
                            f"Soft actor {name!r} does not own the active XPBD solver"
                        )
                    if self._xpbd_canonical_pose_env is None:
                        raise RuntimeError(
                            "XPBD canonical cloth pose is not initialized"
                        )
                    episode_positions = self._xpbd_positions_for_episode_pose(
                        canonical_pose_env=self._xpbd_canonical_pose_env,
                        new_pose_env=sub_vals,
                        env_ids=selected,
                    )
                    self.physics.set_soft_episode_state(
                        name,
                        episode_positions,
                        env_ids=selected,
                    )
                if name in self._initial_static_state:
                    world_vals = sub_vals.clone()
                    world_vals[:, :3] = world_vals[:, :3] + self.env_origins.to(world_vals.device)[list(selected)]
                    self._initial_static_state[name][list(selected)] = world_vals.to(self._initial_static_state[name])
                # Keep the shared construction observation in sync for subsequent
                # placement checks, without recreating entities or render scenes.
                layout = self.env_builder.scene_layout
                if layout is not None and name in layout._actors:
                    from roboevolve.interface import PlaceScene
                    current = layout.actor(name).pose[:].clone()
                    current[list(selected)] = sub_vals.detach().cpu()
                    layout.execute(PlaceScene((("actor", name, Pose(current, device="cpu")),),
                                              expected_revision=layout.revision))
                repositioned.append(name)

        # In-place light randomization (updates scene.light_revision -> picked up automatically by renderer)
        lseed = int(pose_seed) + 10007 if light_seed is None else int(light_seed)
        lights_updated = 0
        if randomize_lighting and self._lambdasim_scene is not None and base_lights:
            rng = random.Random(lseed)
            tint = (
                rng.uniform(0.93, 1.07),
                rng.uniform(0.95, 1.05),
                rng.uniform(0.92, 1.08),
            )
            for idx, light in enumerate(base_lights):
                if isinstance(light, DomeLight):
                    c = tuple(max(0.05, min(1.0, float(light.color[k]) * tint[k])) for k in range(3))
                    new_l = dc_replace(light, intensity=float(light.intensity) * rng.uniform(0.75, 1.30), color=c)
                    self._lambdasim_scene.update_light(idx, new_l)
                    lights_updated += 1
                elif isinstance(light, DirectionalLight):
                    az = rng.uniform(0.0, 2.0 * math.pi)
                    elev = rng.uniform(0.55, 1.15)
                    dx = math.cos(elev) * math.cos(az)
                    dy = math.cos(elev) * math.sin(az)
                    dz = -math.sin(elev)
                    c = tuple(max(0.05, min(1.0, float(light.color[k]) * tint[k])) for k in range(3))
                    new_l = dc_replace(
                        light,
                        dir=(dx, dy, dz),
                        intensity=float(light.intensity) * rng.uniform(0.75, 1.30),
                        color=c,
                    )
                    self._lambdasim_scene.update_light(idx, new_l)
                    lights_updated += 1

        if repositioned:
            self.update_reset_state(selected)
        elif lights_updated:
            self._revision += 1
        self.sensor_manager.reset(selected)
        return {
            "pose_seed": int(pose_seed),
            "light_seed": lseed if randomize_lighting else None,
            "repositioned_actors": repositioned,
            "lights_updated": lights_updated,
        }

    def update_reset_state(self, env_ids: Any = None) -> None:
        """Commit current simulation state into reset snapshot without advancing time."""
        self._require_ready()
        envs = self._env_indices(env_ids)
        if not envs:
            return
        self.engine.forward()
        current = self.physics.get_state()
        baseline = deepcopy(self._initial_state)

        def merge(target: dict[str, Any], source: Mapping[str, Any]) -> None:
            for key, value in source.items():
                if isinstance(value, Mapping):
                    child = target.get(key)
                    if not isinstance(child, dict):
                        child = {}
                        target[key] = child
                    merge(child, value)
                elif isinstance(value, torch.Tensor):
                    existing = target.get(key)
                    if not isinstance(existing, torch.Tensor):
                        target[key] = value.clone()
                    else:
                        ids = torch.tensor(
                            envs,
                            device=value.device,
                            dtype=torch.long,
                        )
                        existing.index_copy_(
                            0,
                            ids,
                            value.index_select(0, ids),
                        )
                else:
                    target[key] = deepcopy(value)

        merge(baseline, current)
        for name, values in self._initial_static_state.items():
            curr = self.actor_manager.get(name).get_poses(envs, frame="world")[:]
            values[list(envs)] = curr.to(values)
        self._initial_state = baseline
        self._revision += 1

    def reset(self, env_ids: Any = None) -> WorldState:
        self._require_ready()
        full_reset = env_ids is None or (
            isinstance(env_ids, slice)
            and env_ids.start is None
            and env_ids.stop is None
            and env_ids.step is None
        )
        selected = tuple(range(self.num_envs)) if full_reset else self._env_indices(env_ids)
        try:
            self._clear_xpbd_attachments(selected)
            if self.particle_grasp is not None:
                self.particle_grasp.reset(selected)
            self.engine.reset(None if full_reset else selected, state=self._initial_state)
            for name, values in self._initial_static_state.items():
                actor = self.actor_manager.get(name)
                actor.set_poses(Pose(values[list(selected)]), selected, frame="world")
            for actor in self.actor_manager.values():
                if getattr(actor, "is_kinematic", False):
                    restored = actor.get_poses(selected, frame="env")[:]
                    actor._kinematic_pose_env[list(selected)] = restored.to(actor._kinematic_pose_env)
                    actor.zero_velocities(env_ids=selected)
            for env in selected:
                self._episode_ids[env] += 1
            if full_reset:
                self._physics_step_count = 0
                self._simulation_time = 0.0
            if full_reset and hasattr(self.action_manager, "reset_world"):
                self.action_manager.reset_world(self.world_id)
            self.actor_manager.reset(selected)
            self.robot_manager.reset(selected)
            self.sensor_manager.reset(selected)
            if self.observation_manager is not None:
                self.observation_manager.reset_world(
                    world_id=self.world_id,
                    env_ids=None if full_reset else torch.tensor(selected, device=self.device, dtype=torch.long),
                )
            self.physics.forward()
            self.sensor_manager.begin_frame(self.state)
            self._update_observation()
            self._revision += 1
            return self.state
        except BaseException:
            self._phase = "recovery_required"
            raise

    def step(self) -> WorldState:
        self._require_ready()
        own_step = self._owned_profiler is not None and not self._owned_profiler._in_step
        if own_step:
            assert self._owned_profiler is not None
            self._owned_profiler.begin_step()
        try:
            with profile_phase("world.step"):
                with profile_phase("world.action_apply"):
                    self.action_manager.begin_step(self.world_id)
                    interactions = self.action_manager.drain_interactions(self.world_id)
                    self.action_manager.apply(world_id=self.world_id, substep=0)
                    for interaction in interactions:
                        self._apply_interaction(interaction)
                    self.robot_manager.pre_physics_step(float(self.cfg.sim.dt) * int(self.cfg.decimation))
                with profile_phase("world.physics_step"):
                    result = self.engine.step()
                    self._physics_step_count += result.physics_steps
                    self._simulation_time += result.simulated_dt
                with profile_phase("world.kinematic_forward"):
                    locked_any = False
                    for actor in self.actor_manager.values():
                        if getattr(actor, "is_kinematic", False):
                            actor.set_poses(Pose(actor._kinematic_pose_env, device=self.device), frame="env")
                            actor.zero_velocities()
                            locked_any = True
                    if self.cfg.render_on_step or locked_any:
                        self.physics.forward()
                with profile_phase("world.state_update"):
                    control_dt = result.simulated_dt
                    self.actor_manager.update(control_dt)
                    self.robot_manager.update(control_dt)
                    self.sensor_manager.update(control_dt)
                    self.action_manager.finish_step(self.world_id, 1)
                    self.sensor_manager.begin_frame(self.state)
                with profile_phase("world.obs_update"):
                    self._update_observation()
                self._revision += 1
            return self.state
        except BaseException:
            self._phase = "recovery_required"
            raise
        finally:
            if own_step and self._owned_profiler is not None:
                self._owned_profiler.end_step(num_envs=self.num_envs)

    def render(self) -> None:
        self._require_ready()
        with profile_phase("world.render"):
            self.physics.forward()
            self.sensor_manager.begin_frame(self.state)
            self._update_observation()
            self._revision += 1

    def _apply_interaction(self, interaction: Any) -> None:
        if isinstance(interaction, SetPose):
            if interaction.target in self.actor_manager:
                self.actor_manager.get(interaction.target).set_poses(
                    interaction.pose, env_ids=interaction.env_ids, frame="world"
                )
                self.engine.forward()
                envs = self._env_indices(interaction.env_ids)
                for solver in getattr(self._lambdasim_scene, "_solvers", ()):
                    on_rigid_reset = getattr(solver, "on_rigid_reset_synced", None)
                    if callable(on_rigid_reset):
                        on_rigid_reset(env_ids=envs)
        elif isinstance(interaction, SetVelocity):
            if interaction.target in self.actor_manager:
                self.actor_manager.get(interaction.target).zero_velocities(env_ids=interaction.env_ids)
        elif isinstance(interaction, SetBackground):
            self.background_manager.replace_selected(interaction.configuration, interaction.env_ids)
        elif isinstance(interaction, PlaceScene):
            self.place_scene(interaction)
        elif isinstance(interaction, UpdateResetState):
            self.update_reset_state(interaction.env_ids)
        elif isinstance(interaction, Reset):
            self.reset(interaction.selected_env_ids)
        elif isinstance(interaction, (AttachParticles, ReleaseParticles)):
            if not self.actor_manager.apply_interaction(interaction):
                raise KeyError(f"Unknown particle attachment actor: {interaction.target!r}")

    def _capture_frame(self) -> WorldFrame:
        self._require_ready()
        return WorldFrame(
            world_id=self.world_id,
            physics_step_count=self._physics_step_count,
            simulation_time=self._simulation_time,
            topology_generation=self._topology_generation,
            actor=None,
            robot=None,
            sensor=None,
            revision=self._revision,
            metadata=self.state.metadata,
        )

    def _update_observation(self) -> None:
        if not self.manage_observation or self.observation_manager is None:
            self._last_observation = None
            return
        self._last_observation = self.observation_manager.update_world(
            world_id=self.world_id, state=self.state, frame=self._capture_frame()
        )

    def _close_owned_isaac_sim(self) -> None:
        sim = self._owned_isaac_sim
        if sim is None:
            return
        self._owned_isaac_sim = None
        try:
            sim.stop()
        finally:
            type(sim).clear_instance()

    def close(self) -> None:
        if self._phase == "closed":
            return
        errors: list[BaseException] = []
        for fn in (
            lambda: self.action_manager.unregister_world(self.world_id) if hasattr(self.action_manager, "unregister_world") else None,
            lambda: self.observation_manager.unregister_world(self.world_id) if self.observation_manager is not None and hasattr(self.observation_manager, "unregister_world") else None,
            lambda: self.perception_manager.unregister_world(self.world_id) if self.perception_manager is not None and hasattr(self.perception_manager, "unregister_world") else None,
            lambda: self.sensor_manager.close(),
            lambda: self._fluid_surface_bridge.close() if self._fluid_surface_bridge is not None else None,
            lambda: self.renderer.close() if self.renderer is not None else None,
            lambda: self._engine.close() if self._engine is not None else None,
            lambda: self._close_owned_isaac_sim(),
            lambda: self.layout_manager.close() if self._owns_layout_manager and self.layout_manager is not None else None,
            lambda: self.action_manager.close() if self._owns_action_manager and hasattr(self.action_manager, "close") else None,
        ):
            try:
                fn()
            except BaseException as exc:
                errors.append(exc)
        self._engine = None
        self.physics = None
        self.renderer = None
        self._fluid_surface_bridge = None
        self._lambdasim_scene = None
        if self._owned_profiler is not None:
            try:
                if self._owned_profiler_token is not None:
                    reset_active_profiler(self._owned_profiler_token)
                    self._owned_profiler_token = None
                self._owned_profiler.close()
            except BaseException as exc:
                errors.append(exc)
            finally:
                self._owned_profiler = None
        self._phase = "recovery_required" if errors else "closed"
        if errors:
            raise errors[0]


# Names consumed by the runtime scene loader.
BaseScene = LambdaSimWorld
EnvBuilder = LambdaSimEnvBuilder
NativeWorldCfg = LambdaSimWorldCfg
WorldCfg = LambdaSimWorldCfg
EvolveSceneCfg = LambdaSimSceneCfg
IsaacLabSceneCfgFactory = None
