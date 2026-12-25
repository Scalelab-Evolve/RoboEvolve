"""LambdaSim RendererBackend backed by mt-lambdarender-ektro."""
from __future__ import annotations

from collections import OrderedDict
import math
import os
from dataclasses import replace
from typing import Any

from ...contracts import SceneDataSource, SceneFrame
from ...physics.lambdasim.ektro_utils import (
    ektro_to_torch,
    matrix_to_pose_xyzw,
    normalize_device,
    synchronize_device,
    torch_device,
    write_back,
)
from ..backend import RendererBackend, RenderResult
from .camera import LambdaSimCameraSensor, LambdaCameraRenderData
from .fluid_surface import FluidSurfaceBinding, scene_with_fluid_surfaces


def _opengl_matrix_to_lambdasim_camera(matrix_4x4, intrinsic_3x3, height: int, clipping_range: tuple[float, float], origin_3):
    """Convert one 4x4 OpenGL camera-to-world matrix + 3x3 intrinsics into a 1.0 Camera."""
    from lambdasim.rendering.types import Camera

    mat = matrix_4x4.detach().cpu().numpy()
    orig = origin_3.detach().cpu().numpy()
    pos = mat[:3, 3] - orig
    fwd = -mat[:3, 2]
    fwd_norm = float((fwd[0] ** 2 + fwd[1] ** 2 + fwd[2] ** 2) ** 0.5)
    if fwd_norm > 1e-8:
        fwd = fwd / fwd_norm
    up = mat[:3, 1]
    up_norm = float((up[0] ** 2 + up[1] ** 2 + up[2] ** 2) ** 0.5)
    if up_norm > 1e-8:
        up = up / up_norm
    lookat = pos + fwd

    fy = float(intrinsic_3x3[1, 1].item())
    if fy <= 0.0:
        raise ValueError(f"Camera intrinsic fy must be positive, got {fy}")
    vfov = 2.0 * math.degrees(math.atan(float(height) / (2.0 * fy)))
    return Camera(
        pos=(float(pos[0]), float(pos[1]), float(pos[2])),
        lookat=(float(lookat[0]), float(lookat[1]), float(lookat[2])),
        up=(float(up[0]), float(up[1]), float(up[2])),
        vfov=vfov,
        near=float(clipping_range[0]),
        far=float(clipping_range[1]),
    )


class _CompiledEnvSlot:
    """Resident RenderTemplate + RenderBackend for a homogeneous subset of envs."""

    def __init__(self, *, template, backend, desc, env_ids: tuple[int, ...], device: str, initial_config):
        self.template = template
        self.backend = backend
        self.desc = desc
        self.env_ids = env_ids
        self.device = device
        self.config = initial_config
        self.active_config_key: tuple[int, int, bool, bool] = (
            initial_config.width,
            initial_config.height,
            bool(initial_config.enable_depth),
            bool(initial_config.enable_segmentation),
        )
        self.last_sync_key: Any = None
        self._geom_mapping_cache: dict[tuple[int, int], tuple[Any, Any]] = {}

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()
            self.backend = None
        self.template = None
        self._geom_mapping_cache.clear()


class NativeLambdaSimRenderer(RendererBackend):
    """RendererBackend driving LambdaSim's RenderTemplate + Ektro.

    Consumes RoboEvolve's common SceneDataSource (SceneFrame) without bypassing
    fabric. Static visual assets, materials, and lights come from a finalized
    LambdaSim Scene; dynamic rigid poses, deformable vertices, and camera
    mounts are updated strictly from the bound SceneFrame on every capture.
    """

    backend_id = "lambdasim"

    def __init__(
        self,
        *,
        scene: Any,
        device: Any | None = None,
        spp: int = 16,
        max_bounce: int = 12,
        enable_path_tracing: bool = True,
        enable_denoising: bool = True,
        enable_oidn_denoising: bool = False,
        enable_taa: bool = True,
        domelight: bool = True,
        warmup_frames: int = 0,
        render_group: str = "visual",
        backend: str = "ektro",
        env_origins: Any | None = None,
        max_resident: int | None = None,
        fluid_surfaces: tuple[FluidSurfaceBinding, ...] = (),
    ):
        self.scene = scene
        requested = normalize_device(device if device is not None else getattr(scene, "device", None))
        self.device = torch_device(requested)
        self.spp = int(spp)
        self.max_bounce = int(max_bounce)
        self.enable_path_tracing = bool(enable_path_tracing)
        self.enable_denoising = bool(enable_denoising)
        self.enable_oidn_denoising = bool(enable_oidn_denoising)
        self.enable_taa = bool(enable_taa)
        self.domelight = bool(domelight)
        self.warmup_frames = int(warmup_frames)
        self.render_group = str(render_group)
        self.backend_name = str(backend)
        self._raw_env_origins = env_origins
        self._fluid_surfaces = tuple(fluid_surfaces)

        self._phase = "created"
        self._source: SceneDataSource | None = None
        self._env_origins = None
        self._static_cache = None
        if max_resident is None:
            env_mr = os.environ.get("ROBOEVOLVE_RENDER_MAX_RESIDENT")
            max_resident = int(env_mr) if env_mr else 16
        self.max_resident = max(1, int(max_resident))
        self._slot_specs_by_key: dict[Any, dict[str, Any]] = {}
        self._env_key_by_env: dict[int, Any] = {}
        self._resident_slots: OrderedDict[Any, _CompiledEnvSlot] = OrderedDict()
        self._slots_by_env: dict[int, _CompiledEnvSlot] = {}
        self._unique_slots: list[_CompiledEnvSlot] = []
        self._slot_cache_hits = 0
        self._slot_cache_created = 0
        self._slot_cache_evicted = 0
        self._camera_slot_count = 0
        self._prepared_camera_slots = 0

    def register_camera_slot(self) -> int:
        slot = self._camera_slot_count
        self._camera_slot_count += 1
        return slot

    def create_camera(self, declaration, *, device: Any | None = None) -> LambdaSimCameraSensor:
        """Create a CameraSensor bound to this renderer."""
        return LambdaSimCameraSensor(declaration, self, device=device or self.device)

    def initialize(self) -> NativeLambdaSimRenderer:
        import torch
        from lambdasim.rendering.template import RenderStaticCache

        if self._phase == "closed":
            raise RuntimeError("NativeLambdaSimRenderer is closed")
        if self._phase == "ready":
            return self
        if not self.scene.finalized:
            raise RuntimeError("Finalize the LambdaSim Scene before initializing NativeLambdaSimRenderer")

        num_envs = int(self.scene.num_envs)
        if self._raw_env_origins is None:
            self._env_origins = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        else:
            origins = torch.as_tensor(self._raw_env_origins, dtype=torch.float32, device=self.device)
            if origins.shape != (num_envs, 3):
                raise ValueError(f"env_origins must have shape ({num_envs}, 3), got {tuple(origins.shape)}")
            self._env_origins = origins.contiguous()

        self.render_device = self.scene.sim_data.device
        self._static_cache = RenderStaticCache(device=self.render_device)
        self._phase = "ready"
        return self

    def _require_ready(self) -> None:
        if self._phase != "ready":
            raise RuntimeError(f"NativeLambdaSimRenderer is not ready (phase={self._phase})")

    def bind_scene_data(self, source: SceneDataSource) -> None:
        self._require_ready()
        if source is None:
            raise ValueError("SceneDataSource must not be None")
        self._source = source
        for slot in self._resident_slots.values():
            slot._geom_mapping_cache.clear()
            slot.last_sync_key = None

    def prepare_stage(self, stage, num_envs: int) -> None:
        self._require_ready()
        if stage is not None and stage is not self.scene:
            raise ValueError("Pass the LambdaSim Scene (or None) to prepare_stage")
        if int(self.scene.num_envs) != int(num_envs):
            raise ValueError(f"Scene num_envs ({self.scene.num_envs}) != requested num_envs ({num_envs})")

    def _make_render_config(self, width: int, height: int, *, enable_depth: bool, enable_segmentation: bool):
        from lambdasim.rendering.config import RenderConfig

        return RenderConfig(
            width=int(width),
            height=int(height),
            spp=self.spp,
            max_bounce=self.max_bounce,
            enable_depth=bool(enable_depth),
            enable_segmentation=bool(enable_segmentation),
            enable_path_tracing=self.enable_path_tracing,
            enable_denoising=self.enable_denoising,
            enable_oidn_denoising=self.enable_oidn_denoising,
            enable_taa=self.enable_taa,
            domelight=self.domelight,
            warmup_frames=self.warmup_frames,
        )

    @staticmethod
    def _static_transform_key(spec: Any, env_id: int) -> Any:
        rows = getattr(spec, "initial_transforms_by_env", None)
        tf = rows[env_id] if rows is not None else getattr(spec, "initial_transform", None)
        if tf is None:
            return None
        if isinstance(tf, (list, tuple)) and tf and isinstance(tf[0], (list, tuple)):
            row = tf[env_id] if env_id < len(tf) else tf[0]
            return tuple(round(float(x), 6) for x in row)
        return tuple(round(float(x), 6) for x in tf)

    def _ensure_slots_prepared(self, width: int, height: int, *, enable_depth: bool, enable_segmentation: bool) -> None:
        from lambdasim.rendering.types import Camera

        needed_cameras = max(1, self._camera_slot_count)
        if self._slot_specs_by_key and self._prepared_camera_slots >= needed_cameras:
            return

        # Close any previously built slots if new camera slots were registered after first capture.
        self._close_slots()

        scene = self.scene
        num_envs = int(scene.num_envs)
        rigid_groups = [g for g in scene.physics_groups if getattr(g, "compositions", None) is not None]
        has_rigid = bool(rigid_groups) and any(e.kind == "rigid" for e in scene.entities)
        compositions = rigid_groups[0].compositions if has_rigid else None
        entities_map = getattr(scene, "_entities", {})

        sources_by_env = tuple(scene.render_sources_for(self.render_group, env_id=e) for e in range(num_envs))
        groups: dict[Any, list[int]] = {}
        desc_by_key: dict[Any, Any] = {}
        sources_by_key: dict[Any, Any] = {}
        for env_id in range(num_envs):
            env_sources = sources_by_env[env_id]
            source_sig = []
            for s in env_sources:
                ent = entities_map.get(s.path)
                spec = getattr(ent, "_spec", None)
                is_static = bool(getattr(spec, "static", False))
                # RenderTemplate bakes world-folded robot links into the static geometry.
                baked = is_static or getattr(ent, "_collapse_fixed_joints", False)
                static_tf = self._static_transform_key(spec, env_id) if baked else None
                soft_paths = tuple(getattr(ent, "render_mesh_paths", ())) if getattr(ent, "kind", None) == "soft" else ()
                source_sig.append((s.path, s.asset.key, s.filter, is_static, static_tf, soft_paths))
            body_topology = (
                tuple(body.path for body in compositions[env_id].bodies)
                if compositions is not None
                else ()
            )
            key = (tuple(source_sig), body_topology)
            groups.setdefault(key, []).append(env_id)
            desc_by_key[key] = None if compositions is None else compositions[env_id]
            sources_by_key[key] = env_sources
            self._env_key_by_env[env_id] = key

        cam_names = tuple(f"cam_{i}" for i in range(needed_cameras))
        placeholder_cam = Camera(pos=(0.0, -2.0, 1.0), lookat=(0.0, 0.0, 0.5), up=(0.0, 0.0, 1.0))

        def cameras_fn(_env_id: int):
            return tuple(replace(placeholder_cam) for _ in range(needed_cameras))

        init_cfg = self._make_render_config(
            width, height, enable_depth=enable_depth, enable_segmentation=enable_segmentation
        )

        for key, env_rows in groups.items():
            self._slot_specs_by_key[key] = {
                "rows": tuple(env_rows),
                "desc": desc_by_key[key],
                "sources": sources_by_key[key],
                "cam_names": cam_names,
                "cameras_fn": cameras_fn,
                "init_cfg": init_cfg,
            }

        # Eagerly admit up to max_resident slots when total groups fit in cache;
        # otherwise admit lazily via LRU in _admit_slot().
        if len(self._slot_specs_by_key) <= self.max_resident:
            for key in self._slot_specs_by_key:
                self._admit_slot(key)

        self._prepared_camera_slots = needed_cameras

    def _admit_slot(self, key: Any) -> _CompiledEnvSlot:
        """Return a resident slot for key, evicting the least-recently-used slot if over capacity."""
        if key in self._resident_slots:
            self._slot_cache_hits += 1
            self._resident_slots.move_to_end(key)
            return self._resident_slots[key]

        if len(self._resident_slots) >= self.max_resident:
            evicted_key, oldest = self._resident_slots.popitem(last=False)
            for eid in oldest.env_ids:
                if self._slots_by_env.get(eid) is oldest:
                    self._slots_by_env.pop(eid, None)
            oldest.close()
            self._slot_cache_evicted += 1
            del evicted_key

        from lambdasim.rendering.backend import LambdaRenderBackend, create_render_backend
        from lambdasim.rendering.template import RenderTemplate
        from lambdasim.rendering.types import project_lights_for_backend

        spec = self._slot_specs_by_key[key]
        rows = spec["rows"]
        template = RenderTemplate.from_scene(
            self.scene,
            spec["desc"],
            spec["cameras_fn"],
            device=self.render_device,
            env_ids=(rows[0],),
            names=spec["cam_names"],
            static_cache=self._static_cache,
            sources=spec["sources"],
        )
        template.lights = project_lights_for_backend(self.scene.lights)
        backend = (
            LambdaRenderBackend()
            if self.backend_name.lower() in ("native", "ektro")
            else create_render_backend(self.backend_name)
        )
        if not self._fluid_surfaces:
            backend.prepare(template, config=spec["init_cfg"], device=self.render_device)
        slot = _CompiledEnvSlot(
            template=template,
            backend=backend,
            desc=spec["desc"],
            env_ids=rows,
            device=self.render_device,
            initial_config=spec["init_cfg"],
        )
        self._resident_slots[key] = slot
        self._unique_slots = list(self._resident_slots.values())
        for env_id in rows:
            self._slots_by_env[env_id] = slot
        self._slot_cache_created += 1
        return slot

    def _resolve_geom_mapping(self, slot: _CompiledEnvSlot, env_id: int, frame: SceneFrame):
        import torch

        cache_key = (id(frame.layout), env_id)
        cached = slot._geom_mapping_cache.get(cache_key)
        if cached is not None:
            return cached

        template = slot.template
        if not template.base_geoms or slot.desc is None or template.trans_indexes is None:
            empty = (
                torch.empty((0,), dtype=torch.long, device=self.device),
                torch.empty((0,), dtype=torch.long, device=self.device),
            )
            slot._geom_mapping_cache[cache_key] = empty
            return empty

        id_to_row = {name: idx for idx, name in enumerate(frame.layout.transform_ids)}
        body_paths = tuple(body.path for body in slot.desc.bodies)
        rigid_groups = [g for g in self.scene.physics_groups if getattr(g, "compositions", None) is not None]
        base_body_paths = (
            tuple(body.path for body in rigid_groups[0].compositions[0].bodies)
            if rigid_groups and rigid_groups[0].compositions
            else body_paths
        )
        trans_idx = template.trans_indexes.numpy()

        geom_rows: list[int] = []
        frame_rows: list[int] = []
        for g_idx, body_slot in enumerate(trans_idx.tolist()):
            if body_slot <= 0:
                continue
            body_path = body_paths[body_slot - 1]
            canon_path = base_body_paths[body_slot - 1] if body_slot - 1 < len(base_body_paths) else body_path
            stripped = body_path.lstrip("/")
            canon_stripped = canon_path.lstrip("/")
            candidates = (
                f"env/{env_id}/{stripped}",
                f"env/{env_id}/{body_path}",
                f"/World/envs/env_{env_id}/{stripped}",
                f"env/{env_id}/{canon_stripped}",
                f"env/{env_id}/{canon_path}",
                f"/World/envs/env_{env_id}/{canon_stripped}",
            )
            row = None
            for cand in candidates:
                row = id_to_row.get(cand)
                if row is not None:
                    break
            if row is None and env_id == 0:
                row = id_to_row.get(body_path) or id_to_row.get(stripped)
            if row is None:
                raise KeyError(
                    f"SceneFrame missing rigid transform for env={env_id}, body={body_path!r}"
                )
            geom_rows.append(g_idx)
            frame_rows.append(row)

        mapping = (
            torch.tensor(geom_rows, dtype=torch.long, device=self.device),
            torch.tensor(frame_rows, dtype=torch.long, device=self.device),
        )
        slot._geom_mapping_cache[cache_key] = mapping
        return mapping

    def _sync_slot_from_frame(self, slot: _CompiledEnvSlot, env_id: int, frame: SceneFrame) -> None:
        import ektro as ek
        import torch
        from lambdasim.profiling import profile_phase
        from lambdasim.rendering.types import project_lights_for_backend

        light_rev = int(getattr(self.scene, "light_revision", 0))
        sync_key = (env_id, frame.transform_revision, frame.geometry_revision, light_rev)
        if slot.last_sync_key == sync_key:
            return

        template = slot.template
        template.lights = project_lights_for_backend(self.scene.lights)

        geom_idx, frame_idx = self._resolve_geom_mapping(slot, env_id, frame)
        if geom_idx.numel() > 0:
            with profile_phase("render.sync_rigid_mat2pose"):
                mats = frame.transforms.to(device=self.device, dtype=torch.float32).index_select(0, frame_idx)
                poses = matrix_to_pose_xyzw(mats)  # [K, 7] xyzw
                poses[:, :3] = poses[:, :3] - self._env_origins[env_id]
                dst = ektro_to_torch(template.rigid_transforms)
                dst.index_copy_(0, geom_idx, poses)
                write_back(template.rigid_transforms, dst)

        if frame.geometry and getattr(template, "soft_render_positions", None) is not None:
            # Match env-prefixed soft geometry from SceneFrame when present.
            prefix = f"env/{env_id}/"
            for geom_id, pts in frame.geometry.items():
                if geom_id.startswith(prefix):
                    del pts
                    # RenderTemplate owns the authoritative UV-corner expansion.
                    # The physics view has one row per SimMesh point, while face-
                    # varying UV rendering can have a different corner count.
                    template.sync_soft_positions(env_id)
                    template.sync_soft_normals(env_id)
                    synchronize_device(self.device)
                    ek.synchronize(self.render_device)
                    break

        if self._fluid_surfaces:
            # Native update_scene only updates instances/cameras, not mesh topology.
            # Prepare once per env/frame, shared by all cameras below.
            with profile_phase("render.sync_fluid_surfaces"):
                scene = scene_with_fluid_surfaces(template, self._fluid_surfaces, frame, env_id, self._env_origins[env_id])
                slot.backend.prepare(scene, config=slot.config, device=self.render_device)

        slot.last_sync_key = sync_key

    def capture(self, requests, *, physics_step_count: int = 0) -> tuple[RenderResult, ...]:
        import numpy as np
        import torch
        from lambdasim.profiling import profile_phase

        self._require_ready()
        requests = tuple(requests)
        if not requests:
            return ()
        if len({id(r.render_data) for r in requests}) != len(requests):
            raise ValueError("Duplicate LambdaSim camera request")
        if self._source is None:
            raise RuntimeError("Bind common SceneDataSource before NativeLambdaSimRenderer.capture()")

        with profile_phase("render.read_frame"):
            frame = self._source.read()
            frame.ready.wait()

        parsed_requests: list[tuple[LambdaCameraRenderData, Any, bool, bool, tuple[int, int, bool, bool]]] = []
        env_to_reqs: dict[int, list[int]] = {}
        for req_idx, request in enumerate(requests):
            rdata = request.render_data
            if not isinstance(rdata, LambdaCameraRenderData):
                raise TypeError(
                    f"NativeLambdaSimRenderer expects LambdaCameraRenderData, got {type(rdata).__name__}"
                )
            decl = rdata.declaration
            need_depth = any(t in ("distance_to_image_plane", "depth") for t in decl.data_types)
            need_seg = "semantic_segmentation" in decl.data_types
            self._ensure_slots_prepared(
                decl.width, decl.height, enable_depth=need_depth, enable_segmentation=need_seg
            )
            cfg_key = (decl.width, decl.height, need_depth, need_seg)
            parsed_requests.append((rdata, decl, need_depth, need_seg, cfg_key))
            active_envs = (
                torch.nonzero(rdata.active_mask, as_tuple=False).reshape(-1).detach().cpu().tolist()
                if rdata.active_mask is not None
                else list(range(int(self.scene.num_envs)))
            )
            for env_id in active_envs:
                env_to_reqs.setdefault(env_id, []).append(req_idx)

        # Group envs by slot_key so all envs sharing a slot execute consecutively
        # (maximizes RenderCache hit rate and prevents LRU thrashing when groups > max_resident).
        ordered_envs: list[tuple[Any, int, list[int]]] = []
        by_key: dict[Any, list[tuple[int, list[int]]]] = {}
        for env_id, req_indices in env_to_reqs.items():
            skey = self._env_key_by_env[env_id]
            by_key.setdefault(skey, []).append((env_id, req_indices))
        for skey, items in by_key.items():
            for env_id, req_indices in items:
                ordered_envs.append((skey, env_id, req_indices))

        # Env-outer loop: sync each env slot and push all its cameras once, so
        # update_scene()/BVH refresh runs once per env instead of once per camera
        # (cuts render.native_update_scene from 24x to 8x on 8-env 3-cam, saving ~10 ms/step).
        for skey, env_id, req_indices in ordered_envs:
            slot = self._admit_slot(skey)
            with profile_phase("render.sync_slot"):
                self._sync_slot_from_frame(slot, env_id, frame)

            with profile_phase("render.camera_setup"):
                for req_idx in req_indices:
                    rdata, decl, _nd, _ns, _ck = parsed_requests[req_idx]
                    slot.template.cameras_sensor[rdata.camera_id] = _opengl_matrix_to_lambdasim_camera(
                        rdata.world_transforms[env_id],
                        decl.intrinsic_matrices[env_id],
                        decl.height,
                        decl.clipping_range,
                        self._env_origins[env_id],
                    )

            env_scene_pushed = False
            for req_idx in req_indices:
                rdata, decl, need_depth, need_seg, cfg_key = parsed_requests[req_idx]
                if slot.active_config_key != cfg_key:
                    new_cfg = self._make_render_config(
                        decl.width, decl.height, enable_depth=need_depth, enable_segmentation=need_seg
                    )
                    slot.backend.set_config(new_cfg)
                    slot.config = new_cfg
                    slot.active_config_key = cfg_key
                    env_scene_pushed = False

                with profile_phase("render.backend_render"):
                    raw = slot.backend.render(
                        camera_index=rdata.camera_id,
                        scene_changed=not env_scene_pushed,
                    )
                env_scene_pushed = True

                with profile_phase("render.copy_output"):
                    if "rgb" in rdata.outputs:
                        color = np.ascontiguousarray(raw["color"])
                        rdata.outputs["rgb"][env_id].copy_(torch.from_numpy(color).to(device=rdata.device))
                    if need_depth and "depth" in raw:
                        depth_np = np.ascontiguousarray(raw["depth"], dtype=np.float32)
                        depth_np = np.where(depth_np < 0.0, np.float32(np.inf), depth_np)
                        depth_t = torch.from_numpy(depth_np).unsqueeze(-1).to(device=rdata.device)
                        if "distance_to_image_plane" in rdata.outputs:
                            rdata.outputs["distance_to_image_plane"][env_id].copy_(depth_t)
                        if "depth" in rdata.outputs:
                            rdata.outputs["depth"][env_id].copy_(depth_t)
                    if need_seg and "segmentation" in raw and "semantic_segmentation" in rdata.outputs:
                        seg_np = np.ascontiguousarray(raw["segmentation"], dtype=np.int32)
                        rdata.outputs["semantic_segmentation"][env_id].copy_(
                            torch.from_numpy(seg_np).to(device=rdata.device)
                        )

        seen_devices: set[str] = set()
        with profile_phase("render.post_sync"):
            for rdata, *_ in parsed_requests:
                dev_key = str(rdata.device)
                if dev_key not in seen_devices:
                    synchronize_device(rdata.device)
                    seen_devices.add(dev_key)

        results = [
            RenderResult(
                outputs=dict(rdata.outputs),
                info={
                    "physics_step_count": int(physics_step_count),
                    "transform_revision": int(frame.transform_revision),
                    "geometry_revision": int(frame.geometry_revision),
                },
            )
            for rdata, *_ in parsed_requests
        ]
        return tuple(results)

    def reset(self, requests, env_ids=None) -> None:
        self._require_ready()
        for slot in self._resident_slots.values():
            slot.last_sync_key = None

    def _close_slots(self) -> None:
        for slot in self._resident_slots.values():
            try:
                slot.close()
            except Exception:
                pass
        self._resident_slots.clear()
        self._slot_specs_by_key.clear()
        self._env_key_by_env.clear()
        self._unique_slots.clear()
        self._slots_by_env.clear()
        self._prepared_camera_slots = 0

    def close(self) -> None:
        if self._phase == "closed":
            return
        try:
            self._close_slots()
        finally:
            if self._static_cache is not None:
                self._static_cache.clear()
                self._static_cache = None
            self._source = None
            self._env_origins = None
            self._phase = "closed"
