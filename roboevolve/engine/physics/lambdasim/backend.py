"""LambdaSim PhysicsBackend adapter for Ektro devices."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..backend import PhysicsBackend, StepResult
from .ektro_utils import (
    ektro_to_torch, matrix_to_pose_xyzw, normalize_device, pose_xyzw_to_matrix,
    solver_device, synchronize_device, torch_device, torch_to_ektro, write_back,
)
from .scene_data import LambdaSimSceneData

if TYPE_CHECKING:
    import torch


def _normalize_env_ids(env_ids: Any, num_envs: int) -> tuple[int, ...]:
    if env_ids is None:
        return tuple(range(num_envs))
    if isinstance(env_ids, int) and not isinstance(env_ids, bool):
        rows = (env_ids,)
    elif hasattr(env_ids, "detach"):
        rows = tuple(int(v) for v in env_ids.detach().cpu().reshape(-1).tolist())
    elif hasattr(env_ids, "tolist"):
        raw = env_ids.tolist()
        rows = (int(raw),) if isinstance(raw, int) else tuple(int(v) for v in raw)
    else:
        rows = tuple(int(v) for v in env_ids)
    for row in rows:
        if row < 0 or row >= num_envs:
            raise ValueError(f"env_id {row} out of range [0, {num_envs})")
    return rows


def _clear_mujoco_empty_skip_cache(device: Any) -> None:
    """Drop stale graph-owned empty-skip scratch from mujoco_ektro before/after finalize/close."""
    if not str(device).startswith("cpu"):
        from mujoco_ektro._src.support import _EMPTY_SKIP_CACHE

        _EMPTY_SKIP_CACHE.pop(str(device), None)


class LambdaSimPhysics(PhysicsBackend):
    """PhysicsBackend driving a LambdaSim Scene on Vulkan, MUSA, CUDA, or CPU.

    The backend keeps LambdaSim's Scene as the single authority for rigid,
    articulated, and optional deformable dynamics while publishing canonical
    SceneFrame tensors to RoboEvolve's fabric.
    """

    backend_id = "lambdasim"
    eval_max_steps_overrides = {"autobio_screw_loose": 9500}

    @classmethod
    def make_isaaclab_config(cls, **options: Any) -> dict[str, Any]:
        """Return a backend-neutral physics config descriptor (no IsaacLab import required)."""
        return {"backend": cls.backend_id, **options}

    @classmethod
    def launch_config(cls, cfg: Any = None) -> Any:
        return cfg

    @staticmethod
    def simulation_options(sim, physics_options):
        """Keep solver overrides out of the Isaac Lab launcher, including in RTX mode."""
        unknown = set(physics_options) - {"solver_cfg"}
        if unknown:
            raise ValueError(f"Unsupported LambdaSim physics_options: {sorted(unknown)}")
        result = dict(sim or {})
        result["solver_cfg"] = {**(physics_options.get("solver_cfg") or {}),
                                **(result.get("solver_cfg") or {})}
        return result

    @classmethod
    def default_renderer(cls, device: str) -> str:
        """Choose the renderer for profiles requesting device-based routing."""
        platform = str(device).split(":", 1)[0]
        if platform in ("cuda", "vulkan"):
            return "isaac_rtx"
        if platform == "musa":
            return cls.backend_id
        raise ValueError(f"Automatic LambdaSim rendering requires CUDA, Vulkan or MUSA, got {device!r}")

    @classmethod
    def supports_standalone(cls, renderer: str | None = None) -> bool:
        """Standalone mode applies when using LambdaSim without Isaac Sim rendering."""
        return renderer in (None, "", cls.backend_id)

    @classmethod
    def standalone_scene_module(cls) -> str:
        return __package__ + ".world"

    scene_module = __package__ + ".world"
    capabilities = frozenset({"rigid_dynamics", "articulation", "scene_data", "subset_reset"})

    def __init__(
        self,
        *,
        scene: Any,
        physics_dt: float,
        decimation: int = 1,
        device: Any | None = None,
        env_origins: Any | None = None,
        transform_id_fn=None,
        own_scene: bool = False,
        publish_particle_geometry: bool = True,
    ):
        super().__init__(physics_dt=physics_dt, decimation=decimation)
        self.scene = scene
        requested = normalize_device(device)
        self.device = torch_device(requested)
        self.physics_device = solver_device(requested)
        self.own_scene = bool(own_scene)
        self.publish_particle_geometry = bool(publish_particle_geometry)
        self._raw_env_origins = env_origins
        self._transform_id_fn = transform_id_fn

        self.num_envs: int = int(scene.num_envs)
        self.env_origins = None
        self.rigid_group_id: str | None = None
        self.body_paths: tuple[str, ...] = ()
        self.body_index: dict[str, int] = {}
        self.joint_qpos_index: dict[str, int] = {}
        self.joint_qvel_index: dict[str, int] = {}
        self.joint_target_index: dict[str, int] = {}
        self.joint_limits_map: dict[str, tuple[float, float]] = {}
        self.body_index_map: dict[str, int] = {}
        self.body_alias_map: dict[str, tuple[str | None, torch.Tensor]] = {}
        self.soft_entity_specs: tuple[tuple[str, int], ...] = ()
        self.soft_render_specs: tuple[tuple[str, str, int, int], ...] = ()
        self.soft_render_entities: dict[str, Any] = {}
        self.particle_entity_specs: tuple[tuple[str, int], ...] = ()
        self._rigid_solver: Any = None
        self._scene_data: LambdaSimSceneData | None = None


    def format_transform_id(self, env_id: int, body_path: str) -> str:
        """Format a canonical SceneFrame transform ID (overridable for CUDA/IsaacSim Stage paths)."""
        if self._transform_id_fn is not None:
            return str(self._transform_id_fn(env_id, body_path))
        return f"env/{env_id}/{body_path.lstrip('/')}"

    def format_geometry_id(self, env_id: int, entity_path: str) -> str:
        """Format a canonical SceneFrame deformable geometry ID."""
        if self._transform_id_fn is not None:
            return str(self._transform_id_fn(env_id, entity_path))
        return f"env/{env_id}/{entity_path.lstrip('/')}"

    @property
    def body_q_array(self):
        self._require_ready()
        if self.rigid_group_id is None:
            raise RuntimeError("LambdaSimPhysics has no rigid physics group")
        return self.scene.sim_data.group_storage(self.rigid_group_id, "body_q")

    def soft_positions_array(self, entity_path: str):
        self._require_ready()
        entity = self.scene.get_entity(entity_path)
        for key in ("x", "positions"):
            try:
                return entity.read(key).array
            except KeyError:
                continue
        raise KeyError(f"Soft entity {entity_path!r} has no position storage in SimData")

    def soft_velocities_array(self, entity_path: str):
        self._require_ready()
        entity = self.scene.get_entity(entity_path)
        return entity.read("velocities").array

    def particle_positions_array(self, entity_path: str):
        self._require_ready()
        binding = self.scene.sim_data.binding(entity_path, "positions")
        return self.scene.sim_data.storage(binding)

    def particle_velocities_array(self, entity_path: str):
        self._require_ready()
        binding = self.scene.sim_data.binding(entity_path, "velocities")
        return self.scene.sim_data.storage(binding)

    def _initialize(self) -> None:
        import torch

        if not self.scene.finalized:
            _clear_mujoco_empty_skip_cache(self.physics_device)
            self.scene.finalize(device=self.physics_device)
        else:
            sim_data = getattr(self.scene, "sim_data", None)
            scene_device = (
                getattr(sim_data, "device", None)
                if sim_data is not None
                else getattr(self.scene, "device", None)
            )
            if scene_device is not None:
                self.physics_device = normalize_device(scene_device)
                self.device = torch_device(self.physics_device)

        if self._raw_env_origins is None:
            self.env_origins = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        else:
            origins = torch.as_tensor(self._raw_env_origins, dtype=torch.float32, device=self.device)
            if origins.shape != (self.num_envs, 3):
                raise ValueError(f"env_origins must have shape ({self.num_envs}, 3), got {tuple(origins.shape)}")
            self.env_origins = origins.contiguous()

        rigid_groups = [g for g in self.scene.physics_groups if getattr(g, "compositions", ())]
        if rigid_groups:
            group = rigid_groups[0]
            self.rigid_group_id = group.group_id
            desc0 = group.compositions[0]
            self.body_paths = tuple(body.path for body in desc0.bodies)
            self.body_index = {path: idx for idx, path in enumerate(self.body_paths)}
            self.body_alias_map.clear()
            # World-folded links already include the mount of their own environment.
            # Match by full path, not by alias order or a possibly shared short name.
            aliases = [
                {
                    path: (target, (*pos, *quat))
                    for path, target, (pos, quat) in getattr(desc, "body_alias_relative_poses", ())
                }
                for desc in group.compositions
            ]
            for alias_path, (target_path, _) in aliases[0].items():
                rows = []
                for env_id, row in enumerate(aliases):
                    if alias_path not in row or row[alias_path][0] != target_path:
                        raise ValueError(f"Inconsistent collapsed link {alias_path!r} in env {env_id}")
                    rows.append(row[alias_path][1])
                entry = (target_path, torch.tensor(rows, dtype=torch.float32, device=self.device))
                norm = alias_path.lstrip("/")
                short = norm.rsplit("/", 1)[-1]
                self.body_alias_map[alias_path] = entry
                self.body_alias_map[norm] = entry
                self.body_alias_map.setdefault(short, entry)
            # A fully collapsed group may provide camera mounts without any bodies.
            if self.body_paths:
                self._rigid_solver = self.scene.solver_for(group.group_id, kind="rigid")
                self._index_rigid_joints()

        soft_specs: list[tuple[str, int]] = []
        for entity in self.scene.entities:
            if getattr(entity, "kind", None) == "soft":
                for key in ("x", "positions"):
                    try:
                        arr = entity.read(key).array
                        n_verts = int(arr.shape[-2])
                        soft_specs.append((entity.path, n_verts))
                        break
                    except KeyError:
                        continue
        self.soft_entity_specs = tuple(soft_specs)
        render_specs: list[tuple[str, str, int, int]] = []
        for entity in self.scene.entities:
            if getattr(entity, "kind", None) != "soft":
                continue
            simulation_mesh = str(getattr(entity, "simulation_mesh_path", "") or "")
            render_meshes = tuple(getattr(entity, "render_mesh_paths", ()) or ())
            if not render_meshes or render_meshes == (simulation_mesh,):
                continue
            self.soft_render_entities[str(entity.path)] = entity
            from pxr import Usd, UsdGeom

            stage = Usd.Stage.Open(entity.asset_for(0).source_uri)
            if stage is None:
                raise RuntimeError(f"Unable to open soft render asset: {entity.asset_for(0).source_uri}")
            offset = 0
            for index, render_path in enumerate(render_meshes):
                mesh = UsdGeom.Mesh.Get(stage, render_path)
                if not mesh:
                    raise RuntimeError(f"High-resolution mesh not found: {render_path}")
                points = mesh.GetPointsAttr().Get()
                count = len(points) if points is not None else 0
                render_specs.append((entity.path, str(render_path), offset, count))
                offset += count
        self.soft_render_specs = tuple(render_specs)
        if self.soft_entity_specs:
            self.capabilities = self.capabilities | {"deformable_surface"}

        particle_specs: list[tuple[str, int]] = []
        for entity in self.scene.entities:
            if getattr(entity, "kind", None) in ("particle", "fluid"):
                try:
                    binding = self.scene.sim_data.binding(entity.path, "positions")
                    counts = getattr(binding, "counts", ())
                    if counts and len(set(counts)) == 1 and counts[0] > 0:
                        particle_specs.append((entity.path, int(counts[0])))
                except KeyError:
                    continue
        self.particle_entity_specs = tuple(particle_specs)
        if self.particle_entity_specs:
            self.capabilities = self.capabilities | {"particle_fluid"}

        self._scene_data = LambdaSimSceneData(self)


    def _index_rigid_joints(self) -> None:
        """Build exact joint-name -> (qpos, qvel, joint_target_pos) column maps from MuJoCo runtime."""
        self.joint_qpos_index.clear()
        self.joint_qvel_index.clear()
        self.joint_target_index.clear()
        self.joint_limits_map.clear()
        self.body_index_map.clear()
        for bi, bpath in enumerate(self.body_paths):
            norm = bpath.lstrip("/")
            short = norm.rsplit("/", 1)[-1]
            self.body_index_map[bpath] = bi
            self.body_index_map[norm] = bi
            self.body_index_map.setdefault(short, bi)
        solver = self._rigid_solver
        if solver is None:
            return
        mj = solver.mujoco_model
        rt = solver.runtime
        for i in range(int(mj.njnt)):
            full = str(mj.joint(i).name)
            short = full.rsplit("/", 1)[-1]
            qadr = int(mj.jnt_qposadr[i])
            vadr = int(mj.jnt_dofadr[i])
            limited = bool(mj.jnt_limited[i])
            lim = (float(mj.jnt_range[i][0]), float(mj.jnt_range[i][1])) if limited else (float("-inf"), float("inf"))
            self.joint_qpos_index[full] = qadr
            self.joint_qvel_index[full] = vadr
            self.joint_limits_map[full] = lim
            self.joint_qpos_index.setdefault(short, qadr)
            self.joint_qvel_index.setdefault(short, vadr)
            self.joint_limits_map.setdefault(short, lim)
        q_target_idx = rt.actuator_q_target_indices.numpy().tolist()
        for act_i in range(int(mj.nu)):
            act_name = str(mj.actuator(act_i).name)
            jnt_path = act_name.split(".__drive_", 1)[0]
            short = jnt_path.rsplit("/", 1)[-1]
            col = int(q_target_idx[act_i])
            if col >= 0:
                self.joint_target_index[jnt_path] = col
                self.joint_target_index.setdefault(short, col)

    def get_joint_positions(self, joint_names: Sequence[str], *, env_ids=None):
        """Read [len(env_ids), len(joint_names)] joint positions on self.device."""
        import torch

        self._require_ready()
        if self._rigid_solver is None:
            raise RuntimeError("No rigid solver registered on LambdaSimPhysics")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        cols = [self.joint_qpos_index[name] for name in joint_names]
        qpos = ektro_to_torch(self._rigid_solver.runtime.ektro_data.qpos)
        row_idx = torch.as_tensor(selected, dtype=torch.long, device=qpos.device)
        col_idx = torch.as_tensor(cols, dtype=torch.long, device=qpos.device)
        return qpos.index_select(0, row_idx).index_select(1, col_idx).clone()

    def set_joint_targets(self, joint_names: Sequence[str], targets: Any, *, env_ids=None) -> None:
        """Write joint_target_pos for named joints across selected envs."""
        import torch

        self._require_ready()
        if self._rigid_solver is None:
            raise RuntimeError("No rigid solver registered on LambdaSimPhysics")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        cols = [self.joint_target_index[name] for name in joint_names]
        target = self._rigid_solver._field_values["joint_target_pos"]
        dst = ektro_to_torch(target)
        val = torch.as_tensor(targets, dtype=torch.float32, device=dst.device)
        if val.ndim == 1:
            val = val.unsqueeze(0).expand(len(selected), len(cols))
        if val.shape != (len(selected), len(cols)):
            raise ValueError(f"Expected joint targets shape ({len(selected)}, {len(cols)}), got {tuple(val.shape)}")
        row_idx = torch.as_tensor(selected, dtype=torch.long, device=dst.device)
        col_idx = torch.as_tensor(cols, dtype=torch.long, device=dst.device)
        dst[row_idx[:, None], col_idx[None, :]] = val
        write_back(target, dst)

    def get_joint_velocities(self, joint_names: Sequence[str], *, env_ids=None):
        """Read [len(env_ids), len(joint_names)] joint velocities on self.device."""
        import torch

        self._require_ready()
        if self._rigid_solver is None:
            raise RuntimeError("No rigid solver registered on LambdaSimPhysics")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        cols = [self.joint_qvel_index[name] for name in joint_names]
        qvel = ektro_to_torch(self._rigid_solver.runtime.ektro_data.qvel)
        row_idx = torch.as_tensor(selected, dtype=torch.long, device=qvel.device)
        col_idx = torch.as_tensor(cols, dtype=torch.long, device=qvel.device)
        return qvel.index_select(0, row_idx).index_select(1, col_idx).clone()

    def get_joint_targets(self, joint_names: Sequence[str], *, env_ids=None):
        """Read [len(env_ids), len(joint_names)] joint position targets on self.device."""
        import torch

        self._require_ready()
        if self._rigid_solver is None:
            raise RuntimeError("No rigid solver registered on LambdaSimPhysics")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        cols = [self.joint_target_index[name] for name in joint_names]
        dst = ektro_to_torch(self._rigid_solver._field_values["joint_target_pos"])
        row_idx = torch.as_tensor(selected, dtype=torch.long, device=dst.device)
        col_idx = torch.as_tensor(cols, dtype=torch.long, device=dst.device)
        return dst.index_select(0, row_idx).index_select(1, col_idx).clone()

    def get_joint_limits(self, joint_names: Sequence[str]):
        """Return [len(joint_names), 2] joint lower/upper limits on self.device."""
        import torch

        self._require_ready()
        limits = [self.joint_limits_map.get(name, (float("-inf"), float("inf"))) for name in joint_names]
        return torch.tensor(limits, dtype=torch.float32, device=self.device)

    def get_joint_limits_by_env(self, joint_names: Sequence[str]):
        """Return each compiled environment's lower and upper limits."""
        import torch

        self._require_ready()
        solver = self._rigid_solver
        host = solver.mujoco_model
        columns = [host.joint(name).id for name in joint_names]
        limits = solver.runtime.ektro_model.jnt_range.numpy()[:, columns].copy()
        limits[:, ~host.jnt_limited[columns].astype(bool)] = (float("-inf"), float("inf"))
        return torch.as_tensor(limits, dtype=torch.float32, device=self.device).expand(self.num_envs, -1, -1).clone()

    def set_joint_positions(self, joint_names: Sequence[str], positions: Any, *, env_ids=None, sync_targets: bool = True) -> None:
        """Write joint positions directly to qpos (and optionally sync joint_target_pos)."""
        import ektro as ek
        import torch

        self._require_ready()
        if self._rigid_solver is None:
            raise RuntimeError("No rigid solver registered on LambdaSimPhysics")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        cols = [self.joint_qpos_index[name] for name in joint_names]
        qpos = ektro_to_torch(self._rigid_solver.runtime.ektro_data.qpos)
        val = torch.as_tensor(positions, dtype=torch.float32, device=qpos.device)
        if val.ndim == 1:
            val = val.unsqueeze(0).expand(len(selected), len(cols))
        row_idx = torch.as_tensor(selected, dtype=torch.long, device=qpos.device)
        col_idx = torch.as_tensor(cols, dtype=torch.long, device=qpos.device)
        qpos[row_idx[:, None], col_idx[None, :]] = val
        if sync_targets:
            t_cols = [self.joint_target_index[name] for name in joint_names if name in self.joint_target_index]
            if len(t_cols) == len(joint_names):
                target = self._rigid_solver._field_values["joint_target_pos"]
                dst = ektro_to_torch(target)
                t_idx = torch.as_tensor(t_cols, dtype=torch.long, device=dst.device)
                dst[row_idx[:, None], t_idx[None, :]] = val.to(dst.device)
                write_back(target, dst)
        write_back(self._rigid_solver.runtime.ektro_data.qpos, qpos)
        if sync_targets:
            rows = self._rigid_solver._device_rows(selected)
            self._rigid_solver.upload_control(env_ids=selected)
            self._rigid_solver._seed_position_targets(rows)
            ek.synchronize(self.physics_device)

    def set_joint_velocities(self, joint_names: Sequence[str], velocities: Any, *, env_ids=None) -> None:
        """Write joint velocities directly to qvel."""
        import torch

        self._require_ready()
        if self._rigid_solver is None:
            raise RuntimeError("No rigid solver registered on LambdaSimPhysics")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        cols = [self.joint_qvel_index[name] for name in joint_names]
        qvel = ektro_to_torch(self._rigid_solver.runtime.ektro_data.qvel)
        val = torch.as_tensor(velocities, dtype=torch.float32, device=qvel.device)
        if val.ndim == 1:
            val = val.unsqueeze(0).expand(len(selected), len(cols))
        row_idx = torch.as_tensor(selected, dtype=torch.long, device=qvel.device)
        col_idx = torch.as_tensor(cols, dtype=torch.long, device=qvel.device)
        qvel[row_idx[:, None], col_idx[None, :]] = val
        write_back(self._rigid_solver.runtime.ektro_data.qvel, qvel)

    def resolve_body_index(self, body_key: str) -> int:
        norm = body_key.lstrip("/")
        if body_key in self.body_index_map:
            return self.body_index_map[body_key]
        if norm in self.body_index_map:
            return self.body_index_map[norm]
        # Suffix match on path segments
        suffix = "/" + norm
        for idx, bpath in enumerate(self.body_paths):
            if bpath.endswith(suffix) or bpath.lstrip("/") == norm:
                return idx
        raise KeyError(f"Unknown body path {body_key!r}; available sample: {self.body_paths[:8]}")

    def resolve_mount_target(self, body_key: str) -> tuple[str | None, torch.Tensor | None]:
        """Return the live parent and optional [N, 7] link poses relative to it (env frame if parentless)."""
        try:
            idx = self.resolve_body_index(body_key)
            return self.body_paths[idx], None
        except KeyError:
            pass
        norm = body_key.lstrip("/")
        if body_key in self.body_alias_map:
            return self.body_alias_map[body_key]
        if norm in self.body_alias_map:
            return self.body_alias_map[norm]
        suffix = "/" + norm
        for key, entry in self.body_alias_map.items():
            if key.endswith(suffix) or key.lstrip("/") == norm:
                return entry
        raise KeyError(f"Unknown body or alias path {body_key!r}; available sample: {self.body_paths[:8]}")

    def get_body_poses(self, body_key: str, *, env_ids=None, frame: str = "world"):
        """Read [len(env_ids), 7] (xyzw) body poses in world or env frame (supports collapsed aliases)."""
        import torch

        self._require_ready()
        if frame not in ("world", "env"):
            raise ValueError(f"frame must be 'world' or 'env', got {frame!r}")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        target_body, rel_pose = self.resolve_mount_target(body_key)
        row_idx = torch.as_tensor(selected, dtype=torch.long, device=self.device)
        if target_body is None:
            assert rel_pose is not None
            poses = rel_pose.index_select(0, row_idx)
            if frame == "world" and self.env_origins is not None:
                origins = torch.as_tensor(self.env_origins, dtype=poses.dtype, device=poses.device)
                poses[:, :3] = poses[:, :3] + origins.index_select(0, row_idx)
            return poses

        bi = self.resolve_body_index(target_body)
        body_q = ektro_to_torch(self.body_q_array)  # [W, B, 7] xyzw in env-local coords
        poses = body_q.index_select(0, row_idx.to(body_q.device))[:, bi, :].clone()
        if rel_pose is not None:
            rel_t = rel_pose.index_select(0, row_idx).to(poses)
            composed = pose_xyzw_to_matrix(poses) @ pose_xyzw_to_matrix(rel_t)
            poses = matrix_to_pose_xyzw(composed)
        if frame == "world" and self.env_origins is not None:
            origins = torch.as_tensor(self.env_origins, dtype=poses.dtype, device=poses.device)
            poses[:, :3] = poses[:, :3] + origins.index_select(0, row_idx.to(poses.device))
        return poses

    def _step(self) -> StepResult:
        # Flush any pending Torch reads/writes on borrowed Ektro storage before Ektro mutates buffers.
        synchronize_device(self.device)
        for _ in range(self.decimation):
            self.scene.step(dt=self.physics_dt)
        return StepResult(self.decimation, self.physics_dt * self.decimation)

    def _step_single(self) -> StepResult:
        synchronize_device(self.device)
        self.scene.step(dt=self.physics_dt)
        return StepResult(1, self.physics_dt)

    def _forward(self) -> None:
        synchronize_device(self.device)
        self.scene.forward()

    def _restore_rigid_state(self, selected: tuple[int, ...], state: Mapping[str, Any]) -> None:
        import ektro as ek
        import torch

        solver = self._rigid_solver
        if solver is None:
            return
        runtime = solver.runtime
        rows = solver._device_rows(selected)
        keep_alive: list[Any] = []

        def _prepare_rows(tensor_or_arr, target_cols: int):
            t = torch.as_tensor(tensor_or_arr, dtype=torch.float32, device=self.device)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            if t.shape[0] == self.num_envs and len(selected) != self.num_envs:
                idx = torch.as_tensor(selected, dtype=torch.long, device=self.device)
                t = t.index_select(0, idx)
            if t.shape != (len(selected), target_cols):
                raise ValueError(
                    f"State tensor shape {tuple(t.shape)} does not match ({len(selected)}, {target_cols})"
                )
            return t.contiguous()

        def _scatter_subset(source, target_ek):
            if len(selected) == self.num_envs and selected == tuple(range(self.num_envs)):
                source_ek = torch_to_ektro(source, device=self.physics_device)
                keep_alive.append((source, source_ek))
                ek.copy(target_ek, source_ek)
                ek.synchronize(self.physics_device)
                return

            dst_t = ektro_to_torch(target_ek)
            idx = torch.as_tensor(selected, dtype=torch.long, device=dst_t.device)
            dst_t.index_copy_(0, idx, source)
            write_back(target_ek, dst_t)

        if "qpos" in state and state["qpos"] is not None:
            _scatter_subset(_prepare_rows(state["qpos"], int(runtime.ektro_data.qpos.shape[1])), runtime.ektro_data.qpos)
        if "qvel" in state and state["qvel"] is not None:
            _scatter_subset(_prepare_rows(state["qvel"], int(runtime.ektro_data.qvel.shape[1])), runtime.ektro_data.qvel)
        for field_name in ("ctrl", "joint_target_pos", "joint_target_vel"):
            if field_name in state and state[field_name] is not None and field_name in solver._field_values:
                field_arr = solver._field_values[field_name]
                if int(field_arr.shape[1]) > 0:
                    _scatter_subset(_prepare_rows(state[field_name], int(field_arr.shape[1])), field_arr)

        solver.upload_control(env_ids=selected)
        solver._seed_position_targets(rows)
        solver.forward(env_ids=selected)
        ek.synchronize(self.physics_device)
        keep_alive.clear()

    def _reset(self, env_ids, *, state) -> None:
        selected = _normalize_env_ids(env_ids, self.num_envs)
        if not selected:
            return
        synchronize_device(self.device)
        self.scene.reset(env_ids=selected)
        if state is not None:
            if not isinstance(state, Mapping):
                raise TypeError("LambdaSimPhysics.reset(state=...) expects a mapping from get_state()")
            self._restore_rigid_state(selected, state)
            for solver in getattr(self.scene, "_solvers", ()):
                on_rigid_reset = getattr(solver, "on_rigid_reset_synced", None)
                if callable(on_rigid_reset):
                    on_rigid_reset(env_ids=selected)

    def set_soft_episode_state(
        self,
        entity_path: str,
        positions,
        *,
        velocities=None,
        env_ids=None,
    ) -> None:
        """Stage deformable state used by the next selected environment reset."""

        import torch

        self._require_ready()
        selected = _normalize_env_ids(env_ids, self.num_envs)
        solvers = [
            solver
            for solver in getattr(self.scene, "_solvers", ())
            if callable(getattr(solver, "set_episode_state", None))
        ]
        if len(solvers) != 1:
            raise RuntimeError(
                "Soft episode state requires exactly one stateful soft solver"
            )
        values = torch.as_tensor(
            positions,
            dtype=torch.float32,
            device=self.device,
        )
        velocity_values = (
            None
            if velocities is None
            else torch.as_tensor(
                velocities,
                dtype=torch.float32,
                device=self.device,
            )
        )
        order = torch.argsort(
            torch.as_tensor(selected, dtype=torch.long, device=self.device)
        )
        sorted_ids = tuple(sorted(selected))
        # LambdaSim 1.0 stages XPBD resets from host arrays. Omitted velocities
        # are zeroed by the solver without an extra device-to-host transfer.
        solvers[0].set_episode_state(
            env_ids=sorted_ids,
            positions=values.index_select(0, order).detach().cpu().numpy(),
            velocities=(
                None
                if velocity_values is None
                else velocity_values.index_select(0, order).detach().cpu().numpy()
            ),
            entity_path=entity_path,
        )

    def get_state(self, env_ids=None) -> dict[str, Any]:
        import torch

        self._require_ready()
        selected = _normalize_env_ids(env_ids, self.num_envs)
        idx = torch.as_tensor(selected, dtype=torch.long, device=self.device)
        out: dict[str, Any] = {"env_ids": selected, "body_paths": self.body_paths}

        solver = self._rigid_solver
        if solver is not None:
            runtime = solver.runtime
            out["qpos"] = ektro_to_torch(runtime.ektro_data.qpos).index_select(0, idx).clone()
            out["qvel"] = ektro_to_torch(runtime.ektro_data.qvel).index_select(0, idx).clone()
            out["body_q"] = ektro_to_torch(self.body_q_array).index_select(0, idx).clone()
            body_qd_arr = self.scene.sim_data.group_storage(self.rigid_group_id, "body_qd")
            out["body_qd"] = ektro_to_torch(body_qd_arr).index_select(0, idx).clone()
            for field_name in ("ctrl", "joint_target_pos", "joint_target_vel"):
                if field_name in solver._field_values:
                    arr = solver._field_values[field_name]
                    out[field_name] = ektro_to_torch(arr).index_select(0, idx).clone()

        if self.soft_entity_specs:
            soft_out = {}
            for entity_path, _ in self.soft_entity_specs:
                arr = ektro_to_torch(self.soft_positions_array(entity_path))
                if arr.ndim == 2:
                    arr = arr.unsqueeze(0)
                soft_out[entity_path] = arr.index_select(0, idx).clone()
            out["soft"] = soft_out

        synchronize_device(self.device)
        return out

    def set_control(
        self,
        values_by_entity: Mapping[str, Any],
        *,
        env_ids=None,
        target: str = "joint_target_pos",
    ) -> None:
        """Apply control targets to 1.0 entities (accepts Torch tensors or arrays)."""
        import torch

        self._require_ready()
        selected = None if env_ids is None else _normalize_env_ids(env_ids, self.num_envs)
        for entity_path, value in values_by_entity.items():
            entity = self.scene.get_entity(entity_path)
            if isinstance(value, Mapping):
                for field_name, field_val in value.items():
                    arr = field_val.detach().cpu().numpy() if isinstance(field_val, torch.Tensor) else field_val
                    entity.set_control(arr, env_ids=selected, target=field_name)
            else:
                arr = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value
                entity.set_control(arr, env_ids=selected, target=target)

    def set_free_joint_pose(
        self,
        body_path: str,
        poses_xyzw: Any,
        *,
        env_ids=None,
        defer_forward: bool = False,
    ) -> None:
        """Write free-joint poses [selected, 7] (xyzw) without advancing physics."""
        import ektro as ek
        import torch

        self._require_ready()
        if self._rigid_solver is None:
            raise RuntimeError("No rigid solver registered on LambdaSimPhysics")
        selected = _normalize_env_ids(env_ids, self.num_envs)
        tensor = torch.as_tensor(poses_xyzw, dtype=torch.float32, device=self.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        contig = tensor.contiguous()
        ek_poses = torch_to_ektro(contig, device=self.physics_device)
        self._rigid_solver.set_free_joint_pose(
            body_path, ek_poses, env_ids=selected, defer_forward=defer_forward
        )
        # Keep borrowed Torch buffer alive until the async Ektro scatter kernel finishes.
        ek.synchronize(self.physics_device)
        del ek_poses, contig
        self.revision += 1

    def get_scene_data_source(self) -> LambdaSimSceneData:
        self._require_ready()
        assert self._scene_data is not None
        return self._scene_data

    def _close(self) -> None:
        if self.own_scene and self.scene is not None:
            self.scene.close()
        self._scene_data = None
        self._rigid_solver = None
        _clear_mujoco_empty_skip_cache(self.physics_device)
        self.body_alias_map.clear()
        self.env_origins = None
