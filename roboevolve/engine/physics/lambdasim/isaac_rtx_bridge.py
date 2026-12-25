"""Connect LambdaSim physics to the USD stage shared by Isaac RTX and OVRTX."""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import torch

from roboevolve.engine.renderer.backend import CameraCapture
from roboevolve.engine.renderer.camera import CameraData, CameraDeclaration, CameraSensor
from roboevolve.engine.renderer.lambdasim import opengl_matrix_to_world_quat_xyzw
from .ektro_utils import normalize_device


def build_isaac_object_paths(
    *,
    num_envs: int,
    physics: Any,
    actor_records: Sequence[Mapping[str, Any]],
    robot_records: Sequence[Mapping[str, Any]],
    fluid_records: Sequence[Mapping[str, Any]] = (),
    env_root_template: str = "/World/envs/env_{env_id}",
) -> dict[str, str]:
    """Build SceneFrame transform_id / geometry_id -> Isaac Sim USD prim path mapping.

    Matches the prim hierarchy created by spawn_visual_usd(stage, f"/World/envs/env_{e}/{name}", ...)
    and create_fluid_points(stage, f"/World/envs/env_{e}/{fluid_name}/particles", ...).
    """
    object_paths: dict[str, str] = {}
    for env_id in range(num_envs):
        env_root = env_root_template.format(env_id=env_id).rstrip("/")
        for rec in (*actor_records, *robot_records):
            name = rec["cfg"].name
            entity = rec.get("entity")
            link_paths = tuple(getattr(entity, "link_paths", ())) if entity is not None else ()
            entries = rec.get("entries") or ()
            soft_entity_path = str(getattr(entity, "path", "")).lstrip("/")
            simulation_mesh_path = getattr(entity, "simulation_mesh_path", None)
            src_root = ""
            if entries:
                entry = entries[env_id] if env_id < len(entries) else entries[0]
                src_prim = getattr(getattr(entry, "resource", None), "source_prim_path", None)
                if src_prim:
                    src_root = str(src_prim).strip("/")
            if soft_entity_path and simulation_mesh_path:
                render_meshes = tuple(getattr(entity, "render_mesh_paths", ()) or ())
                if render_meshes and render_meshes != (str(simulation_mesh_path),):
                    for render_path in render_meshes:
                        relative_mesh = str(render_path).strip("/")
                        if src_root and (
                            relative_mesh == src_root
                            or relative_mesh.startswith(src_root + "/")
                        ):
                            relative_mesh = relative_mesh[len(src_root):].lstrip("/")
                        geometry_id = physics.format_geometry_id(
                            env_id,
                            f"{soft_entity_path}::render::{render_path}",
                        )
                        object_paths[geometry_id] = f"{env_root}/{name}/{relative_mesh}"
                else:
                    relative_mesh = str(simulation_mesh_path).strip("/")
                    if src_root and (
                        relative_mesh == src_root
                        or relative_mesh.startswith(src_root + "/")
                    ):
                        relative_mesh = relative_mesh[len(src_root):].lstrip("/")
                    geometry_id = physics.format_geometry_id(env_id, soft_entity_path)
                    object_paths[geometry_id] = f"{env_root}/{name}/{relative_mesh}"
            # When per-env USD variants differ in child body names (e.g. cup_nescafe vs cup_thin_glass),
            # physics transform_id uses env 0s body path while the visual stage uses env_ids USD hierarchy.
            variant_body_paths = None
            if len(entries) > 1 and env_id > 0 and link_paths:
                try:
                    group = physics.scene.physics_groups[0]
                    start = physics.body_index.get(link_paths[0])
                    if start is not None and env_id < len(group.compositions):
                        comp = group.compositions[env_id]
                        variant_body_paths = tuple(
                            comp.bodies[start + i].path for i in range(len(link_paths))
                        )
                except Exception:
                    variant_body_paths = None
            for idx, bpath in enumerate(link_paths):
                tid = physics.format_transform_id(env_id, bpath)
                target_bpath = variant_body_paths[idx] if variant_body_paths is not None else bpath
                rel = target_bpath.lstrip("/")
                # Rigid USD overlays already replace the source root with the actor
                # name. Fabric must target /env_N/laptop/Links/lid, not
                # /env_N/laptop/laptop/Links/lid (which silently freezes the lid).
                if rec.get("wrapped_paths") and (rel == name or rel.startswith(name + "/")):
                    rel = rel[len(name):].lstrip("/")
                elif src_root and (rel == src_root or rel.startswith(src_root + "/")):
                    rel = rel[len(src_root):].lstrip("/")
                elif rel == "World" or rel.startswith("World/"):
                    rel = rel[len("World"):].lstrip("/")
                prim_path = f"{env_root}/{name}/{rel}" if rel and rel != name else f"{env_root}/{name}"
                object_paths[tid] = prim_path
        if getattr(physics, "publish_particle_geometry", True):
            for rec in fluid_records:
                fname = rec["name"]
                gid = physics.format_geometry_id(env_id, fname)
                object_paths[gid] = f"{env_root}/{fname}/particles"
    return object_paths


def _hide_non_visual_proxies(root: Any) -> None:
    """Hide LambdaSim/Ektro collision/guide proxies on spawned visual USD prims."""
    from pxr import Usd, UsdGeom

    from roboevolve.engine.physics.particles.fluid_assets import mesh_role

    non_visual_roles = {"rigid_collision", "fluid_collision", "vessel_interior", "sph_collision"}
    for prim in Usd.PrimRange(root):
        role = mesh_role(prim)
        purp = prim.GetAttribute("purpose").Get()
        pname = prim.GetName().lower()
        if role in non_visual_roles or pname in non_visual_roles or purp == UsdGeom.Tokens.guide:
            img = UsdGeom.Imageable(prim)
            if img:
                img.MakeInvisible()


def spawn_visual_stage_for_world(
    stage: Any,
    *,
    num_envs: int,
    actor_records: Sequence[Mapping[str, Any]],
    robot_records: Sequence[Mapping[str, Any]],
    fluid_records: Sequence[Mapping[str, Any]] = (),
    env_origins: Any | None = None,
    env_root_template: str = "/World/envs/env_{env_id}",
    background_cfg: Mapping[str, Any] | None = None,
) -> list[Any]:
    """Populate a Kit USD stage with render-only visual assets using isaac_rtx.assets.spawn_visual_usd."""
    from pxr import Gf, UsdGeom, UsdLux
    from roboevolve.engine.renderer.isaac_rtx.assets import spawn_visual_usd

    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/envs")

    origins = env_origins.detach().cpu().tolist() if isinstance(env_origins, torch.Tensor) else (list(env_origins) if env_origins is not None else None)
    spawned: list[Any] = []
    for env_id in range(num_envs):
        env_root = env_root_template.format(env_id=env_id).rstrip("/")
        UsdGeom.Xform.Define(stage, env_root)
        ox, oy, oz = (float(v) for v in origins[env_id]) if origins is not None and env_id < len(origins) else (0.0, 0.0, 0.0)
        for rec in actor_records:
            name = rec["cfg"].name
            entries = rec.get("entries") or ()
            if not entries:
                continue
            entry = entries[env_id] if env_id < len(entries) else entries[0]
            usd_path = getattr(getattr(entry, "resource", None), "usd_path", None)
            if usd_path is None:
                continue
            src_prim = getattr(getattr(entry, "resource", None), "source_prim_path", None)
            # Task callbacks can add visible parts and relocate links (e.g. a
            # switch pedestal). Reference the same composed articulation as
            # physics. Keep cloth and ordinary asset material libraries intact.
            wrapped = rec.get("wrapped_paths")
            if (wrapped and rec["cfg"].actor_type == "articulation"
                    and rec.get("options", {}).get("configure_prim") is not None):
                usd_path = wrapped[env_id] if env_id < len(wrapped) else wrapped[0]
                src_prim = None
            prim = spawn_visual_usd(stage, f"{env_root}/{name}", usd_path, source_prim=src_prim)
            _hide_non_visual_proxies(prim)
            # Ensure initial world pose (pose_env + env_origin) and scale on static assets.
            pose_env = rec.get("pose_env")
            if pose_env is not None and env_id < len(pose_env):
                px, py, pz, qx, qy, qz, qw = (float(v) for v in pose_env[env_id].tolist())
                xform = UsdGeom.Xformable(prim)
                xform.ClearXformOpOrder()
                xform.AddTranslateOp().Set(Gf.Vec3d(px + ox, py + oy, pz + oz))
                xform.AddOrientOp().Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))
                scale = getattr(rec["cfg"], "scale", None)
                if scale is not None:
                    sx, sy, sz = (float(v) for v in (scale[env_id] if hasattr(scale, "__len__") and len(scale) > 0 and hasattr(scale[0], "__len__") else scale))
                    if (sx, sy, sz) != (1.0, 1.0, 1.0):
                        xform.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
            spawned.append(prim)
        for rec in robot_records:
            rcfg = rec["cfg"]
            if rcfg.asset_path is None:
                continue
            prim = spawn_visual_usd(stage, f"{env_root}/{rcfg.name}", rcfg.asset_path)
            _hide_non_visual_proxies(prim)
            pose_env = rec.get("pose_env")
            if pose_env is not None and env_id < len(pose_env):
                px, py, pz, qx, qy, qz, qw = (float(v) for v in pose_env[env_id].tolist())
                xform = UsdGeom.Xformable(prim)
                xform.ClearXformOpOrder()
                xform.AddTranslateOp().Set(Gf.Vec3d(px + ox, py + oy, pz + oz))
                xform.AddOrientOp().Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))
            spawned.append(prim)

        for rec in fluid_records:
            fname = rec["name"]
            mat_path = rec["material_usd_paths"][env_id]
            mat_prim = rec["material_prims"][env_id]
            bounds = rec.get("surface_bounds")
            origin = rec["env_origins"][env_id]
            if rec.get("use_gpu_surface", True):
                from roboevolve.engine.renderer._isaaclab.gpu_mesh_surface import (
                    DEFAULT_MAX_SURFACE_TRIS,
                    DEFAULT_MAX_SURFACE_VERTS,
                    create_gpu_surface_mesh,
                )

                create_gpu_surface_mesh(
                    stage,
                    f"{env_root}/{fname}/surface",
                    max_verts=int(rec.get("max_surface_verts", DEFAULT_MAX_SURFACE_VERTS)),
                    max_tris=int(rec.get("max_surface_tris", DEFAULT_MAX_SURFACE_TRIS)),
                    material_path=mat_path,
                    material_prim=mat_prim,
                    bounds=bounds,
                    env_origin=origin,
                )
            else:
                from roboevolve.engine.renderer._isaaclab.geometry import create_fluid_points

                count = int(rec["particle_count"])
                diameter = float(rec["particle_size_m"])
                env_bounds = None
                if bounds is not None:
                    env_bounds = [
                        [float(bounds[0][k] + origin[k]) for k in range(3)],
                        [float(bounds[1][k] + origin[k]) for k in range(3)],
                    ]
                create_fluid_points(
                    stage,
                    f"{env_root}/{fname}/particles",
                    count=count,
                    diameter=diameter,
                    material_path=mat_path,
                    material_prim=mat_prim,
                    surface_bounds=env_bounds,
                )

    if background_cfg is not None:
        from roboevolve.scene.background import BackgroundManager
        from roboevolve.scene.background.background_manager import read_background_config
        from roboevolve.scene.layout import LayoutManager

        resources = LayoutManager(stage)
        config = read_background_config(background_cfg, assets_root=resources.assets_root)
        # The camera compositor manages 3DGS. Author only native lights on this stage.
        rig = {key: config[key] for key in ("hdr", "lights") if key in config}
        BackgroundManager(resources).configure(rig)
    elif not any(prim.HasAPI(UsdLux.LightAPI) for prim in stage.Traverse()):
        dome = UsdLux.DomeLight.Define(stage, "/World/EvolveDomeLight")
        dome.CreateIntensityAttr(1800.0)
        dome.CreateColorAttr(Gf.Vec3f(0.8, 0.8, 0.8))
    return spawned


def _ensure_usd_camera_prims(
    stage: Any,
    camera_paths: Sequence[str],
    *,
    width: int,
    height: int,
    vfov_deg: float,
    clipping_range: tuple[float, float],
) -> None:
    """Define UsdGeom.Camera prims before IsaacRtxRenderer.create_render_data()."""
    from pxr import Gf, UsdGeom

    focal_length = 24.0
    vertical_aperture = 2.0 * focal_length * math.tan(math.radians(float(vfov_deg)) * 0.5)
    horizontal_aperture = vertical_aperture * float(width) / float(height)
    clip_near, clip_far = float(clipping_range[0]), float(clipping_range[1])

    for path in camera_paths:
        parts = [seg for seg in path.split("/") if seg]
        cur = ""
        for seg in parts[:-1]:
            cur = f"{cur}/{seg}"
            if not stage.GetPrimAtPath(cur).IsValid():
                UsdGeom.Xform.Define(stage, cur)
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr(focal_length)
        cam.CreateVerticalApertureAttr(vertical_aperture)
        cam.CreateHorizontalApertureAttr(horizontal_aperture)
        cam.CreateClippingRangeAttr(Gf.Vec2f(clip_near, clip_far))
        prim = cam.GetPrim()
        xform = UsdGeom.Xformable(prim)
        if not xform.GetOrderedXformOps():
            xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
            xform.AddOrientOp().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
            xform.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))


@dataclass
class _IsaacCameraSpec:
    """CameraRenderSpec-compatible descriptor passed to IsaacRTXRenderer.create_render_data()."""

    name: str
    width: int
    height: int
    data_types: tuple[str, ...]
    camera_paths: tuple[str, ...]
    clipping_range: tuple[float, float]
    device: str = "cuda:0"
    vfov_deg: float = 58.0

    def __post_init__(self) -> None:
        focal_length = 24.0
        vertical_aperture = 2.0 * focal_length * math.tan(math.radians(float(self.vfov_deg)) * 0.5)
        horizontal_aperture = vertical_aperture * float(self.width) / float(self.height)
        self.cfg = SimpleNamespace(
            width=int(self.width),
            height=int(self.height),
            data_types=list(self.data_types),
            isp_cfg=None,
            background_color=None,
            colorize_semantic_segmentation=True,
            colorize_instance_segmentation=True,
            colorize_instance_id_segmentation=True,
            semantic_filter="class:*",
            spawn=SimpleNamespace(
                clipping_range=tuple(self.clipping_range),
                focal_length=focal_length,
                vertical_aperture=vertical_aperture,
                horizontal_aperture=horizontal_aperture,
            ),
        )

    @property
    def num_instances(self) -> int:
        return len(self.camera_paths)

    @property
    def view_count(self) -> int:
        return len(self.camera_paths)

    @property
    def camera_prim_paths(self) -> tuple[str, ...]:
        return self.camera_paths


class IsaacRTXCameraAdapter(CameraSensor):
    """CameraSensor adapter driving IsaacRTXRenderer while exposing the exact CameraData contract.

    Works seamlessly with both EngineContext.capture() and CameraMix3DGS depth-merge compositing,
    and bridges both mock test renderers and live IsaacRtxRenderer (FrameView + ProxyArray + Warp).
    """

    def __init__(
        self,
        cfg: CameraDeclaration,
        renderer: Any,
        *,
        name: str,
        camera_paths: Sequence[str],
        device: Any | None = None,
        stage: Any | None = None,
        vfov_deg: float = 58.0,
    ) -> None:
        dev = normalize_device(device if device is not None else cfg.intrinsic_matrices.device)
        cfg.intrinsic_matrices = cfg.intrinsic_matrices.to(device=dev, dtype=torch.float32)
        cfg.mount.local_transforms = cfg.mount.local_transforms.to(device=dev, dtype=torch.float32)
        super().__init__(cfg, renderer)

        self.name = str(name)
        self.device = dev
        self.camera_paths = tuple(camera_paths)
        if len(self.camera_paths) != self.num_instances:
            raise ValueError(f"Expected {self.num_instances} camera_paths, got {len(self.camera_paths)}")

        self._is_ovrtx = getattr(renderer, "backend_id", None) == "ovrtx"
        self._is_real_isaac = hasattr(renderer, "native") and hasattr(renderer.native, "_read_annotator_output")
        self._stage = stage
        self._view = None
        if self._is_real_isaac or self._is_ovrtx:
            if self._stage is None:
                from isaaclab.sim import SimulationContext
                sim = SimulationContext.instance()
                if sim is not None:
                    self._stage = sim.stage
            if self._stage is not None:
                _ensure_usd_camera_prims(
                    self._stage,
                    self.camera_paths,
                    width=int(cfg.width),
                    height=int(cfg.height),
                    vfov_deg=float(vfov_deg),
                    clipping_range=cfg.clipping_range,
                )

        self._frame = torch.zeros((self.num_instances,), dtype=torch.int64, device=dev)
        self._pos_w = torch.zeros((self.num_instances, 3), dtype=torch.float32, device=dev)
        self._quat_w_world = torch.zeros((self.num_instances, 4), dtype=torch.float32, device=dev)
        self._quat_w_world[:, 3] = 1.0
        self._quat_w_opengl = torch.zeros((self.num_instances, 4), dtype=torch.float32, device=dev)
        self._quat_w_opengl[:, 3] = 1.0

        spec = _IsaacCameraSpec(
            name=self.name,
            width=int(cfg.width),
            height=int(cfg.height),
            data_types=tuple(cfg.data_types),
            camera_paths=self.camera_paths,
            clipping_range=cfg.clipping_range,
            device=dev,
            vfov_deg=float(vfov_deg),
        )
        self._spec = spec

        if self._is_real_isaac:
            from isaaclab.sensors.camera.camera_data import CameraData as IsaacCameraData
            from isaaclab.sim.views import FrameView
            from isaaclab.utils.warp import ProxyArray
            import isaaclab.sim as sim_utils
            import warp as wp

            if self._stage is not None:
                for cp in self.camera_paths:
                    prim = self._stage.GetPrimAtPath(cp)
                    if prim.IsValid():
                        sim_utils.standardize_xform_ops(prim)
            if hasattr(renderer, "prepare_cameras") and self._stage is not None:
                renderer.prepare_cameras(self._stage, spec)
            if self._stage is not None:
                if hasattr(renderer, "native") and hasattr(renderer.native, "prepare_stage"):
                    renderer.native.prepare_stage(self._stage, self.num_instances)
                elif hasattr(renderer, "prepare_stage"):
                    renderer.prepare_stage(self._stage, self.num_instances)
            cam_pattern = f"/World/envs/env_.*/cameras/{re.escape(self.name)}" if len(self.camera_paths) > 1 else self.camera_paths[0]
            self._view = FrameView(cam_pattern, device=dev, stage=self._stage) if self._stage is not None else None
            supported_specs = renderer.supported_output_types
            if callable(supported_specs):
                supported_specs = supported_specs()
            self._isaac_data = IsaacCameraData.allocate(
                data_types=list(cfg.data_types),
                height=int(cfg.height),
                width=int(cfg.width),
                num_views=self.num_instances,
                device=dev,
                supported_specs=supported_specs,
            )
            self._isaac_data.create_buffers(self.num_instances, dev)
            self._isaac_data.intrinsic_matrices.torch.copy_(cfg.intrinsic_matrices)
            self._isaac_frame = ProxyArray(wp.zeros((self.num_instances,), dtype=wp.int64, device=dev))
            outputs = {k: v.torch for k, v in self._isaac_data.output.items()}
            self._render_data = renderer.create_render_data(spec)
            renderer.set_outputs(self._render_data, self._isaac_data.output)
            self._intrinsic_Dirty = False
            # Seed initial world pose on USD + flush initial FrameView/Fabric sync
            # so step_i=0 sees the exact camera pose immediately.
            self._sync_initial_view(cfg)
        else:
            outputs = self._allocate_outputs()
            self._isaac_data = None
            self._isaac_frame = None
            self._render_data = renderer.create_render_data(spec)
            if hasattr(renderer, "set_outputs"):
                renderer.set_outputs(self._render_data, outputs)
            self._intrinsic_Dirty = False

        self._data = CameraData(
            output=outputs,
            pos_w=self._pos_w,
            quat_w_world=self._quat_w_world,
            intrinsic_matrices=cfg.intrinsic_matrices,
            image_shape=(cfg.height, cfg.width),
            info={},
        )


    def _sync_initial_view(self, cfg: CameraDeclaration) -> None:
        if self._view is None:
            return
        from roboevolve.utils.pose import Pose
        import omni.kit.app
        from isaaclab.sim import SimulationContext
        import warp as wp

        mats = cfg.mount.local_transforms
        # Static cameras store world-relative or env-relative lookat transforms; if unmounted,
        # local_transforms IS the initial world OpenGL transform.
        pose_gl = Pose.from_matrix(mats.to(device=self.device, dtype=torch.float32))
        pos_w = pose_gl.p
        quat_gl = pose_gl.q
        idx = torch.arange(self.num_instances, dtype=torch.int32, device=self.device)
        # First update flushes any pending Replicator/USD->Fabric stage population for this prim.
        sim = SimulationContext.instance()
        if sim is not None:
            prev = sim.get_setting("/app/player/playSimulations")
            sim.set_setting("/app/player/playSimulations", False)
            try:
                # Trigger FabricFrameView lazy init BEFORE the flush update so USD->Fabric runs now.
                _ = self._view.get_world_poses()
                omni.kit.app.get_app().update()
                with self._view.xform_world_space_writer() as writer:
                    writer.set_poses(
                        wp.from_torch(pos_w.contiguous(), dtype=wp.vec3f),
                        wp.from_torch(quat_gl.contiguous(), dtype=wp.vec4f),
                        wp.from_torch(idx, dtype=wp.int32),
                    )
            finally:
                sim.set_setting("/app/player/playSimulations", prev)

    def _allocate_outputs(self) -> dict[str, torch.Tensor]:
        n, h, w = self.num_instances, int(self.cfg.height), int(self.cfg.width)
        out: dict[str, torch.Tensor] = {}
        for dtype_name in self.cfg.data_types:
            if dtype_name == "rgb":
                out["rgb"] = torch.zeros((n, h, w, 3), dtype=torch.uint8, device=self.device)
            elif dtype_name == "rgba":
                out["rgba"] = torch.zeros((n, h, w, 4), dtype=torch.uint8, device=self.device)
            elif dtype_name in ("distance_to_image_plane", "depth"):
                out[dtype_name] = torch.full((n, h, w, 1), float("inf"), dtype=torch.float32, device=self.device)
            elif dtype_name == "semantic_segmentation":
                out[dtype_name] = torch.zeros((n, h, w, 2), dtype=torch.int32, device=self.device)
            else:
                raise ValueError(f"Unsupported camera data_type: {dtype_name!r}")
        return out

    @property
    def data(self) -> CameraData:
        return self._data

    @property
    def frame(self) -> torch.Tensor:
        return self._frame

    def prepare_capture(self, mask: torch.Tensor, scene_frame: Any) -> CameraCapture:
        from roboevolve.utils.pose import Pose

        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).reshape(self.num_instances)
        world_mats = self.cfg.mount.world_transforms(scene_frame).to(device=self.device, dtype=torch.float32)
        pose_gl = Pose.from_matrix(world_mats)
        pos_w = pose_gl.p
        quat_gl = pose_gl.q
        quat_world = opengl_matrix_to_world_quat_xyzw(world_mats)
        if mask_t.any():
            self._pos_w[mask_t] = pos_w[mask_t]
            prev = self._quat_w_world[mask_t]
            same_hemi = (quat_world[mask_t] * prev).sum(dim=-1, keepdim=True) >= 0
            self._quat_w_world[mask_t] = torch.where(same_hemi, quat_world[mask_t], -quat_world[mask_t])
            self._quat_w_opengl[mask_t] = quat_gl[mask_t]
            env_ids = mask_t.nonzero(as_tuple=False).flatten()

            if self._is_real_isaac:
                import warp as wp

                self._isaac_data.pos_w.torch[mask_t] = self._pos_w[mask_t]
                self._isaac_data.quat_w_world.torch[mask_t] = self._quat_w_world[mask_t]
                self._isaac_frame.torch.copy_(self._frame)
                if self._view is not None:
                    pos_wp = wp.from_torch(pos_w[mask_t].contiguous(), dtype=wp.vec3f)
                    ori_wp = wp.from_torch(quat_gl[mask_t].contiguous(), dtype=wp.vec4f)
                    idx_wp = wp.from_torch(env_ids.to(dtype=torch.int32).contiguous(), dtype=wp.int32)
                    with self._view.xform_world_space_writer() as writer:
                        writer.set_poses(pos_wp, ori_wp, idx_wp)
                if self._intrinsic_Dirty:
                    self._push_isaac_intrinsics()
                    self._intrinsic_Dirty = False
                return CameraCapture(
                    render_data=self._render_data,
                    camera_data=self._isaac_data,
                    frame=self._isaac_frame,
                )

            if self._is_ovrtx:
                self.renderer.update_camera(
                    self._render_data, self._pos_w, self._quat_w_world, self.cfg.intrinsic_matrices
                )
            else:
                self.renderer.update_camera(
                    self._render_data,
                    self._pos_w[mask_t],
                    self._quat_w_world[mask_t],
                    env_ids,
                )
                self.renderer.update_camera_intrinsics(
                    self._render_data,
                    self.cfg.intrinsic_matrices[mask_t],
                    env_ids,
                )
        if self._is_real_isaac:
            return CameraCapture(
                render_data=self._render_data,
                camera_data=self._isaac_data,
                frame=self._isaac_frame,
            )
        return CameraCapture(
            render_data=self._render_data,
            camera_data=self._data,
            frame=self._frame,
        )

    def _push_isaac_intrinsics(self) -> None:
        import warp as wp

        intr = self.cfg.intrinsic_matrices.to(device=self.device, dtype=torch.float32).contiguous()
        n = self.num_instances
        w = float(self.cfg.width)
        h = float(self.cfg.height)
        mean_focal = 0.5 * (intr[:, 0, 0] + intr[:, 1, 1])
        pixel_size = 1.0 / w
        focal = pixel_size * mean_focal
        horiz = torch.full((n,), pixel_size * w, dtype=torch.float32, device=self.device)
        vert = torch.full((n,), pixel_size * h, dtype=torch.float32, device=self.device)
        zeros = torch.zeros((n,), dtype=torch.float32, device=self.device)
        params = torch.stack((focal, horiz, vert, zeros, zeros), dim=0).contiguous()
        self.renderer.update_camera_intrinsics(
            self._render_data,
            wp.from_torch(intr, dtype=wp.mat33f),
            wp.from_torch(params, dtype=wp.float32),
        )

    def finish_capture(self, result: Any) -> None:
        if result is not None and getattr(result, "outputs", None):
            for key, val in result.outputs.items():
                if key in self._data.output and val is not self._data.output[key]:
                    self._data.output[key].copy_(val.to(self._data.output[key].device))
                elif key not in self._data.output:
                    self._data.output[key] = val.to(self.device)
        if result is not None and getattr(result, "info", None):
            self._data.info = dict(result.info)
        self._frame += 1
        if self._isaac_frame is not None:
            self._isaac_frame.torch.copy_(self._frame)

    def set_world_poses_from_view(self, eyes, targets, *, env_ids) -> None:
        from roboevolve.engine.renderer.lambdasim import lookat_to_opengl_matrix

        mats = lookat_to_opengl_matrix(eyes, targets).to(device=self.device, dtype=torch.float32)
        idx = torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)
        self.cfg.mount.local_transforms[idx] = mats

    def set_intrinsic_matrices(self, matrices, *, env_ids) -> None:
        idx = torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)
        self.cfg.intrinsic_matrices[idx] = torch.as_tensor(matrices, dtype=torch.float32, device=self.device)
        if self._isaac_data is not None:
            self._isaac_data.intrinsic_matrices.torch[idx] = self.cfg.intrinsic_matrices[idx]
            self._intrinsic_Dirty = True

    def close(self) -> None:
        if self._view is not None:
            try:
                self._view.close()
            except Exception:
                pass
            self._view = None



class LambdaSimFluidSurfaceBridge:
    """Extract particle surfaces on the solver device and stream meshes to RTX.

    CUDA shares mesh buffers with Torch. Vulkan stages each frame through
    host memory before the Fabric writer consumes it on CUDA.
    """

    def __init__(
        self,
        *,
        stage: Any,
        physics: Any,
        fluid_records: Sequence[Mapping[str, Any]],
        num_envs: int,
        device: str = "cuda:0",
        env_root_template: str = "/World/envs/env_{env_id}",
    ) -> None:
        from lambdasim.geometry import ParticleSurface
        from roboevolve.engine.renderer._isaaclab.gpu_mesh_surface import (
            DEFAULT_MAX_SURFACE_TRIS,
            DEFAULT_MAX_SURFACE_VERTS,
            GpuFabricMeshWriter,
        )

        self._physics = physics
        self._num_envs = int(num_envs)
        self._device = str(device)
        self._entries: list[dict[str, Any]] = []

        for idx, rec in enumerate(fluid_records):
            fname = str(rec["name"])
            count = int(rec["particle_count"])
            particle_size_m = float(rec["particle_size_m"])
            particle_radius = 0.5 * particle_size_m
            max_verts = int(rec.get("max_surface_verts", DEFAULT_MAX_SURFACE_VERTS))
            max_tris = int(rec.get("max_surface_tris", DEFAULT_MAX_SURFACE_TRIS))
            bounds = rec.get("surface_bounds") or ((-0.6, -0.6, 0.5), (0.6, 0.6, 1.5))
            surf_bounds = (
                tuple(float(bounds[0][k]) for k in range(3)),
                tuple(float(bounds[1][k]) for k in range(3)),
            )
            voxel_size = float(rec.get("surface_voxel_size", max(particle_size_m * 0.85, 0.003)))
            max_blocks = int(rec.get("surface_max_blocks", max(4096, 4096 * self._num_envs)))
            surface = ParticleSurface(
                bounds=surf_bounds,
                voxel_size=voxel_size,
                support_radius=4.0 * particle_radius,
                iso_threshold=0.25,
                smoothing_iterations=1,
                field_smoothing_iterations=1,
                min_neighbors=2,
                sparse_fade_neighbors=6,
                sparse=True,
                max_blocks=max_blocks,
                triangle_capacity=self._num_envs * max_tris,
                ignore_out_of_bounds=True,
            )
            mesh_paths = tuple(
                f"{env_root_template.format(env_id=e).rstrip('/')}/{fname}/surface"
                for e in range(self._num_envs)
            )
            writer = GpuFabricMeshWriter(
                stage,
                mesh_paths,
                max_verts=max_verts,
                max_tris=max_tris,
                bounds=surf_bounds,
                device=self._device,
                tag_namespace=f"roboevolve:fluidSurfaceEnv_{idx}",
            )
            self._entries.append(
                {
                    "name": fname,
                    "count": count,
                    "particle_volume": float((2.0 * particle_radius) ** 3),
                    "surface": surface,
                    "writer": writer,
                    "pos_ptr": None,
                    "pos_2d": None,
                    "batch_ptrs": None,
                    "batch_tensors": None,
                }
            )

    def _positions_2d(self, entry: dict[str, Any]):
        import ektro as ek
        from ektro.ext.torch import from_torch, to_torch

        pos_ek = self._physics.particle_positions_array(entry["name"])
        if pos_ek.ndim == 2:
            return pos_ek
        if str(pos_ek.device).startswith("vulkan"):
            return pos_ek.view(ek.vec3, shape=(self._num_envs, entry["count"]))
        ptr = int(pos_ek.ptr)
        if entry["pos_ptr"] == ptr and entry["pos_2d"] is not None:
            return entry["pos_2d"]
        # Zero-copy 2D view preserving exact device pointer for CUDA Graph capture reuse.
        pos_t = to_torch(pos_ek).reshape(self._num_envs, entry["count"], 3)
        pos_2d = from_torch(pos_t, dtype=ek.vec3)
        entry["pos_ptr"] = ptr
        entry["pos_2d"] = pos_2d
        return pos_2d

    def _batch_torch_views(self, entry: dict[str, Any], batch: Any):
        from ektro.ext.torch import to_torch

        arrays = (
            batch.vertices, batch.normals, batch.indices,
            batch.vertex_ranges, batch.triangle_ranges, batch.status,
        )
        if str(batch.vertices.device).startswith("vulkan"):
            from .ektro_utils import ektro_to_torch

            # Each transfer is a snapshot, even when the extractor reuses buffers.
            return tuple(ektro_to_torch(array, device=self._device) for array in arrays)
        ptrs = tuple(int(array.ptr) for array in arrays)
        if entry["batch_ptrs"] == ptrs and entry["batch_tensors"] is not None:
            return entry["batch_tensors"]
        tensors = tuple(to_torch(array) for array in arrays)
        entry["batch_ptrs"] = ptrs
        entry["batch_tensors"] = tensors
        return tensors

    def update(self) -> None:
        """Reconstruct all registered fluids on GPU and write directly to RTX Fabric."""
        for entry in self._entries:
            pos_2d = self._positions_2d(entry)
            batch = entry["surface"].extract(pos_2d, entry["particle_volume"])
            verts, nrms, idxs, v_ranges, t_ranges, status = self._batch_torch_views(entry, batch)
            entry["writer"].write_batch(
                vertices=verts,
                normals=nrms,
                indices=idxs,
                vertex_ranges=v_ranges,
                triangle_ranges=t_ranges,
                status=status,
            )

    def close(self) -> None:
        for entry in self._entries:
            entry["writer"].close()
            entry["pos_ptr"] = None
            entry["pos_2d"] = None
            entry["batch_ptrs"] = None
            entry["batch_tensors"] = None
        self._entries.clear()


def ovrtx_fluid_update(stage, fabric, paths, physics, records):
    """Publish liquid surfaces in USD before OVRTX snapshots the frame."""
    from roboevolve.engine.renderer._isaaclab.fluid_surface import LiquidSurfaceWriter

    writers = {}
    for record in records:
        for env in range(physics.num_envs):
            key = physics.format_geometry_id(env, record["name"])
            points = stage.GetPrimAtPath(paths[key])
            writers[key] = LiquidSurfaceWriter(
                stage, paths[key].rsplit("/", 1)[0] + "/surface", record["particle_size_m"],
                points.GetCustomDataByKey("fluid_surface_bounds"),
            )

    def update():
        frame = fabric.read()
        frame.ready.wait()
        for key, writer in writers.items():
            writer.write(frame.geometry[key])

    return update


def create_isaac_rtx_renderer(
    *,
    num_envs: int,
    physics: Any,
    actor_records: Sequence[Mapping[str, Any]],
    robot_records: Sequence[Mapping[str, Any]],
    fluid_records: Sequence[Mapping[str, Any]] = (),
    env_origins: Any | None = None,
    device: str,
    physics_dt: float = 1.0 / 120.0,
    background_cfg: Mapping[str, Any] | None = None,
    render_options: Mapping[str, Any] | None = None,
    transparent_foreground: bool = False,
    renderer_factory: Callable[..., Any] | None = None,
    stage: Any | None = None,
) -> tuple[Any, dict[str, str], Any | None]:
    """Construct & initialize an IsaacRTXRenderer bound to LambdaSimPhysics object paths."""
    object_paths = build_isaac_object_paths(
        num_envs=num_envs,
        physics=physics,
        actor_records=actor_records,
        robot_records=robot_records,
        fluid_records=fluid_records,
    )
    if renderer_factory is not None:
        renderer = renderer_factory(
            object_paths=object_paths,
            num_envs=num_envs,
            device=device,
            stage=stage,
        )
        return renderer, object_paths, None

    from isaaclab.app.settings_manager import get_settings_manager
    from isaaclab.sim import SimulationCfg, SimulationContext
    from roboevolve.engine.renderer.isaac_rtx import IsaacRTXRenderer

    sim = SimulationContext.instance()
    owned_sim = None
    if sim is None:
        settings = get_settings_manager()
        settings.set("/isaaclab/render/rtx_sensors", True)
        settings.set("/physics/fabricUpdateTransformations", True)
        sim = SimulationContext(SimulationCfg(dt=float(physics_dt), device=device, physics=None))
        owned_sim = sim
    else:
        settings = get_settings_manager()
        settings.set("/isaaclab/render/rtx_sensors", True)
        settings.set("/physics/fabricUpdateTransformations", True)

    active_stage = stage if stage is not None else sim.stage
    spawn_visual_stage_for_world(
        active_stage,
        num_envs=num_envs,
        actor_records=actor_records,
        robot_records=robot_records,
        fluid_records=fluid_records,
        env_origins=env_origins,
        background_cfg=background_cfg,
    )
    if owned_sim is not None:
        sim.reset()
    if render_options and render_options.get("backend") == "ovrtx":
        from roboevolve.engine.renderer.ovrtx import OVRTXRenderer
        from roboevolve.scene.rendering import _renderer_options

        _, options = _renderer_options(render_options, "ovrtx")
        if fluid_records:
            # A ray must cross both the container walls and the liquid.
            options.setdefault("extra_transmission_bounces", 4)
        cfg = OVRTXRenderer.make_isaaclab_config(**options)
        renderer = OVRTXRenderer.from_simulation(sim, cfg, object_paths=object_paths).initialize()
        renderer.prepare_stage(active_stage, num_envs)
        return renderer, object_paths, owned_sim

    rtx_cfg = IsaacRTXRenderer.make_isaaclab_config()
    if render_options:
        from dataclasses import fields
        from roboevolve.configs import decode_isaaclab_cfg

        # World render options can also contain settings for the LambdaSim renderer.
        template = rtx_cfg.global_settings
        options = {f.name: render_options[f.name] for f in fields(template) if f.name in render_options}
        rtx_cfg.global_settings = decode_isaaclab_cfg(options, expected_type=type(template))
    if transparent_foreground:
        # The 3DGS compositor consumes straight RGB and the renderer's coverage.
        prefix = "/rtx/post/backgroundZeroAlpha/"
        rtx_cfg.global_settings.carb_settings = {
            **(rtx_cfg.global_settings.carb_settings or {}),
            prefix + "enabled": True,
            prefix + "backgroundComposite": False,
            prefix + "outputAlphaInComposite": True,
            prefix + "premultiplyColorByAlpha": False,
        }
    renderer = IsaacRTXRenderer.from_simulation(
        sim, rtx_cfg, object_paths=object_paths,
        keep_render_products_enabled=(render_options or {}).get("keep_render_products_enabled", True),
    ).initialize()
    renderer.prepare_stage(active_stage, num_envs)
    import omni.kit.app
    omni.kit.app.get_app().update()
    return renderer, object_paths, owned_sim


class CollapsedBodyVisualSync:
    """Sync USD visual prims of fixed-joint bodies collapsed onto moving parents into Fabric."""

    def __init__(
        self,
        *,
        stage: Any,
        physics: Any,
        actor_records: Sequence[Mapping[str, Any]],
        robot_records: Sequence[Mapping[str, Any]],
        num_envs: int,
        device: str,
        env_root_template: str = "/World/envs/env_{env_id}",
    ) -> None:
        self._physics = physics
        self._num_envs = int(num_envs)
        self._device = normalize_device(device)
        self._entries: list[tuple[str, Any, torch.Tensor]] = []

        alias_map = getattr(physics, "body_alias_map", None)
        if not isinstance(alias_map, Mapping) or not alias_map:
            return
        from isaaclab.sim.views import FrameView
        import isaaclab.sim as sim_utils

        entity_prefixes: list[tuple[str, str]] = []
        for rec in (*robot_records, *actor_records):
            name = rec["cfg"].name
            entity = rec.get("entity")
            link_paths = tuple(getattr(entity, "link_paths", ())) if entity is not None else ()
            if not link_paths:
                continue
            first = link_paths[0].lstrip("/")
            if first.startswith("World/"):
                first = first[len("World/"):]
            root_seg = first.split("/", 1)[0]
            entity_prefixes.append((root_seg, name))

        seen_prim_sets: set[tuple[str, ...]] = set()
        for alias_bpath, (parent_bpath, _rel_pose) in alias_map.items():
            if parent_bpath is None:
                continue
            rel = str(alias_bpath).lstrip("/")
            if rel.startswith("World/"):
                rel = rel[len("World/"):]
            matched_name = None
            for root_seg, name in entity_prefixes:
                if rel == root_seg or rel.startswith(root_seg + "/"):
                    matched_name = name
                    break
            if matched_name is None:
                continue
            sub_rel = rel[len(matched_name):].lstrip("/") if (rel == matched_name or rel.startswith(matched_name + "/")) else rel
            prim_paths = tuple(
                f"{env_root_template.format(env_id=e).rstrip('/')}/{matched_name}/{sub_rel}"
                if sub_rel else f"{env_root_template.format(env_id=e).rstrip('/')}/{matched_name}"
                for e in range(self._num_envs)
            )
            if prim_paths in seen_prim_sets:
                continue
            if not all(stage.GetPrimAtPath(p).IsValid() for p in prim_paths):
                continue
            seen_prim_sets.add(prim_paths)
            for p in prim_paths:
                sim_utils.standardize_xform_ops(stage.GetPrimAtPath(p))
            pattern = (
                f"/World/envs/env_.*/{re.escape(matched_name)}/{re.escape(sub_rel)}"
                if (self._num_envs > 1 and sub_rel)
                else (f"/World/envs/env_.*/{re.escape(matched_name)}" if self._num_envs > 1 else prim_paths[0])
            )
            view = FrameView(pattern, device=self._device, stage=stage)
            _ = view.get_world_poses()
            idx_t = torch.arange(self._num_envs, dtype=torch.int32, device=self._device)
            self._entries.append((str(alias_bpath), view, idx_t))

    def update(self) -> None:
        if not self._entries:
            return
        import warp as wp

        for alias_bpath, view, idx_t in self._entries:
            poses = self._physics.get_body_poses(alias_bpath, frame="world").to(
                device=self._device, dtype=torch.float32
            )
            pos_wp = wp.from_torch(poses[:, :3].contiguous(), dtype=wp.vec3f)
            ori_wp = wp.from_torch(poses[:, 3:7].contiguous(), dtype=wp.vec4f)
            idx_wp = wp.from_torch(idx_t, dtype=wp.int32)
            with view.xform_world_space_writer() as writer:
                writer.set_poses(pos_wp, ori_wp, idx_wp)

    def close(self) -> None:
        self._entries.clear()
