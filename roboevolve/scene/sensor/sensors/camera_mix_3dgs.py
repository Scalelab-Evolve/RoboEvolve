"""A virtual RGB-D sensor wrapping a Scene-owned Isaac Lab Camera.

Camera -> foreground mask -> batched 3DGS background -> observation.
Native rendering/Fabric access and batch updates remain owned by Isaac Lab.
"""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
import math
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from roboevolve.scene.sensor.sensors.utils.composite import camera_rays, compose, foreground_mask, optical_rotation, rotation_xyzw, tensor
from roboevolve.scene.sensor.sensors.utils.renderer import Renderer, RendererCfg, create_renderer
from roboevolve.scene.sensor.sensors.utils.pipeline import render_options
from roboevolve.scene.sensor.sensors.utils.sampling import resolve_color, resolve_nearest, resolve_mean, antialias_rgb


@dataclass(frozen=True)
class CameraMix3DGSCfg:
    """Serializable wrapper configuration; attach through ``SensorCfg.wrapper``.

    Scene placement is relative to each env origin, with xyzw quaternion and
    uniform metric scale. ``foreground_ids=None`` uses valid depth; use IDs,
    workspace bounds or floor_height to remove native background geometry.
    """

    ply_path: str | None = None
    renderer: RendererCfg = field(default_factory=RendererCfg)
    max_points: int = 300_000  # -1 keeps the full PLY; deterministic sampling otherwise.
    scene_position: tuple[float, float, float] = (0., 0., 0.)
    scene_quaternion: tuple[float, float, float, float] = (0., 0., 0., 1.)
    scene_scale: float = 1.
    depth_field: str = "distance_to_image_plane"
    mask_field: str = "semantic_segmentation"
    foreground_ids: tuple[int, ...] | None = None
    isolate_envs: bool = True
    workspace_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    floor_height: float | None = None
    floor_tolerance: float = .02
    near: float = .01
    far: float = 100.
    depth_occlusion: bool = True
    depth_tolerance: float = .02
    min_background_alpha: float = .9
    background_name: str | None = None
    render_options: dict | None = None

    transparent_foreground: bool = False

    def uses_rtx_matte(self, world):
        return self.transparent_foreground and getattr(world, "renderer_backend_id", None) == "isaac_rtx"

    def __post_init__(self):
        if self.ply_path is not None:
            object.__setattr__(self, "ply_path", str(Path(self.ply_path).expanduser().absolute()))
            if self.background_name is not None:
                raise ValueError("Specify either ply_path or background_name, not both")
        if self.render_options is not None:
            object.__setattr__(self, "render_options", render_options(self.render_options))
        if type(self.max_points) is not int or self.max_points == 0 or self.max_points < -1:
            raise ValueError("max_points must be -1 or a positive integer")
        if self.depth_field not in {"depth", "distance_to_image_plane", "distance_to_camera"}:
            raise ValueError("depth_field must specify image-plane or ray-distance depth")
        for name, length in (("scene_position", 3), ("scene_quaternion", 4)):
            values = tuple(getattr(self, name))
            if len(values) != length or not all(math.isfinite(v) for v in values):
                raise ValueError(f"{name} must contain {length} finite values")
            object.__setattr__(self, name, values)
        if sum(v*v for v in self.scene_quaternion) < 1e-12:
            raise ValueError("scene_quaternion cannot be zero")
        for name in ("scene_scale", "near", "far", "depth_tolerance", "floor_tolerance", "min_background_alpha"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.scene_scale <= 0 or not 0 < self.near < self.far:
            raise ValueError("Require positive scene_scale and 0 < near < far")
        if min(self.depth_tolerance, self.floor_tolerance) < 0 or not 0 <= self.min_background_alpha <= 1:
            raise ValueError("Invalid depth tolerance or background alpha threshold")
        if self.floor_height is not None and not math.isfinite(self.floor_height):
            raise ValueError("floor_height must be finite")
        if self.workspace_bounds is not None:
            bounds = tuple(tuple(v) for v in self.workspace_bounds)
            if (len(bounds) != 2 or any(len(v) != 3 for v in bounds)
                    or any(not math.isfinite(v) for row in bounds for v in row)
                    or any(a >= b for a, b in zip(*bounds))):
                raise ValueError("workspace_bounds must contain lower < upper XYZ bounds")
            object.__setattr__(self, "workspace_bounds", bounds)
        if self.foreground_ids is not None:
            ids = tuple(self.foreground_ids)
            if not ids or any(type(v) is not int or v < 0 for v in ids):
                raise ValueError("foreground_ids must contain non-negative integer IDs")
            object.__setattr__(self, "foreground_ids", ids)

    def bind(self, native, *, world=None):
        return CameraMix3DGS(native, self, world=world)

    def initial_options(self, world=None):
        if self.ply_path is None and world is not None:
            source = world.cfg.background
            if source is not None:
                from roboevolve.scene.background.background_manager import read_background_config, _config_entries
                for entry in _config_entries(read_background_config(source)):
                    if entry.kind == "3dgs" and self.background_name in (None,entry.name):
                        options = deepcopy(entry.options)
                        # Collector-owned cameras may disable depth occlusion
                        # (the overview/third-view camera does this because
                        # its native clear color must not mask the 3DGS).
                        if not self.depth_occlusion:
                            options["depth_composite"] = {
                                **options["depth_composite"], "enabled": False,
                            }
                        return options
        if self.render_options is not None:
            return self.render_options
        if self.ply_path is None:
            return render_options()
        # Compatibility for explicit-PLY users of the first implementation.
        return render_options({"max_points": self.max_points,"depth_mode":"mixed", "background_color":(0,0,0),
            "depth_composite":{"enabled":self.depth_occlusion,"depth_tolerance":self.depth_tolerance,
                               "min_background_alpha":self.min_background_alpha}})

    def prepare_native_cfg(self, native_cfg, *, world=None):
        """Configure high-resolution native capture BEFORE Scene construction."""
        options = self.initial_options(world)
        native = deepcopy(native_cfg)
        scale = options["composite_supersampling"]
        if scale != 1:
            native.width *= scale; native.height *= scale
        if (options["composite_shadows"]["enabled"] or self.uses_rtx_matte(world)) and "rgba" not in native.data_types:
            native.data_types = [*native.data_types,"rgba"]
        return native

    @property
    def output_fields(self):
        return ("rgb", "depth", "distance_to_image_plane", "raw_rgb", "raw_depth",
                "foreground_mask", "background_rgb", "background_depth", "background_alpha",
                "background_occlusion_mask", "background_shadow_opacity", "raw_intrinsic_matrices")


class CameraMix3DGS:
    """Composition rather than Camera subclassing preserves native batch capture.

    ``native`` exposes the original sensor/Fabric handle. ``data.output['rgb']``
    and depth fields expose composed tensors; ``raw_rgb``/``raw_depth`` borrow
    the original buffers. An injected renderer stays owned by its caller.
    """

    def __init__(self, native, cfg: CameraMix3DGSCfg, *, world=None,
                 env_origins: torch.Tensor | None = None, renderer: Renderer | None = None):
        self.native, self.mix_cfg, self.world = native, cfg, world
        self._env_origins = env_origins
        self._renderer, self._owns_renderer = renderer, renderer is None
        self._uses_rtx_matte = cfg.uses_rtx_matte(world)
        self._closed = False
        self._signature = None
        self._background = None
        self._data = None
        self._generation = None
        self._background_keys = None
        self._rays_cache = None
        self._initial_options = cfg.initial_options(world)
        self._capture_scale = self._initial_options["composite_supersampling"]
        declared = tuple(native.cfg.data_types)
        required = {"rgb", cfg.depth_field}
        if cfg.foreground_ids is not None:
            required.add(cfg.mask_field)
            if native.cfg.colorize_semantic_segmentation:
                raise ValueError("CameraMix3DGS requires uncolorized semantic segmentation IDs")
        if not required.issubset(declared):
            raise ValueError(f"Native Camera data_types must include {sorted(required)}")
        if not native.cfg.update_latest_camera_pose:
            raise ValueError("CameraMix3DGS requires CameraCfg.update_latest_camera_pose=True")
        self.cfg = copy(native.cfg)
        self.cfg.width //= self._capture_scale
        self.cfg.height //= self._capture_scale
        self.cfg.data_types = list(dict.fromkeys((*declared, *cfg.output_fields)))

    @property
    def num_instances(self):
        return self.native.num_instances

    @property
    def frame(self):
        return self.native.frame

    @property
    def renderer(self):
        if self._closed:
            raise RuntimeError("CameraMix3DGS is closed")
        if self._renderer is None:
            self._renderer = create_renderer(self.mix_cfg.renderer)
        return self._renderer

    def invalidate(self):
        """Forget processed frames after reset/resource changes; never reset native."""
        self._signature = None
        self._data = None
        self._background = None
        self._background_keys = None
        self._rays_cache = None

    def _origins(self, positions):
        origins = self._env_origins
        if origins is None and self.world is not None:
            origins = self.world.scene.env_origins
        if origins is None:
            if len(positions) != 1:
                raise ValueError("Batched CameraMix3DGS requires env_origins for scene alignment")
            return torch.zeros_like(positions)
        origins = tensor(origins)
        if origins.shape != positions.shape or origins.device != positions.device:
            raise ValueError("env_origins must match the camera position shape and device")
        return origins

    def _capture(self, data):
        cfg = self.mix_cfg
        info = data.info or {}
        rgb_capture = (info.get("rgb") or {}).get("capture")
        depth_capture = (info.get(cfg.depth_field) or {}).get("capture")
        if (rgb_capture is None) != (depth_capture is None):
            raise ValueError("RGB and depth must have matching capture metadata")
        if rgb_capture is not None:
            fields = ("frame", "pos_w", "quat_w_world", "intrinsic_matrices")
            # Delayed renderers must not combine old pixels with current Fabric poses.
            values = tuple(tensor(rgb_capture[k]) for k in fields)
            if any(not torch.equal(value, tensor(depth_capture[k])) for k, value in zip(fields, values)):
                raise ValueError("RGB and depth are from different captures")
            if cfg.foreground_ids is not None:
                mask_capture = (info.get(cfg.mask_field) or {}).get("capture")
                if mask_capture is None or any(
                    not torch.equal(value, tensor(mask_capture[k])) for k, value in zip(fields, values)
                ):
                    raise ValueError("Foreground segmentation and RGB are from different captures")
            return values
        return (tensor(self.native.frame), tensor(data.pos_w), tensor(data.quat_w_world),
                tensor(data.intrinsic_matrices))

    def _resolve_backgrounds(self):
        """Read env-aligned descriptors; no Stage/Fabric Gaussian discovery."""
        cfg = self.mix_cfg
        if cfg.ply_path is not None:
            return [(cfg, self._initial_options, 0)] * self.num_instances, None
        if self.world is None:
            raise ValueError("Background-linked CameraMix3DGS requires an owning World")
        ids = tuple(range(self.num_instances))
        records = self.world.background_manager.get_env_info(ids)
        if tuple(record.env_id for record in records) != ids:
            raise ValueError("Background descriptors must align with native camera env order")
        states = []
        for record in records:
            candidates = [entry for entry in record.backgrounds
                          if entry.loaded and entry.kind == "3dgs"
                          and cfg.background_name in (None, entry.name)]
            if len(candidates) > 1:
                raise ValueError(f"Select exactly one Gaussian background for env {record.env_id}")
            if not candidates:
                states.append((None, self._initial_options, None))
                continue
            entry = candidates[0]
            if entry.coordinate_frame != "env" or entry.asset_path is None:
                raise ValueError("Gaussian descriptors require an env-local PLY asset")
            if len(entry.scale) != 3 or len(set(entry.scale)) != 1:
                raise ValueError("Gaussian descriptors require uniform scale")
            options = entry.options
            if not cfg.depth_occlusion:
                options = {**options, "depth_composite": {**options["depth_composite"], "enabled": False}}
            if options["composite_supersampling"] != self._capture_scale:
                raise ValueError("Changing composite_supersampling requires rebuilding native cameras")
            effective = replace(cfg, ply_path=entry.asset_path, background_name=None,
                                scene_position=entry.pose[:3], scene_quaternion=entry.pose[3:],
                                scene_scale=entry.scale[0])
            states.append((effective, options, (entry.name, entry.revision)))
        return states, tuple(record.env_origin for record in records)

    @staticmethod
    def _group_key(cfg, options):
        # Placement varies per row; asset/render/composite quality defines a batch.
        return (cfg.ply_path, cfg.scene_scale, json.dumps(options, sort_keys=True))

    @property
    def data(self):
        return self.capture_batch((self,))[0]

    @staticmethod
    @torch.inference_mode()
    def capture_batch(sensors):
        """Prepare all requested views, batch Gaussian work, then compose.

        Native cameras have already been captured together by SensorManager.
        Standalone data access retains the same lazy single-camera contract.
        Generators retain capture-specific poses until matching results arrive.
        """
        generators = [sensor._capture_steps() for sensor in sensors]
        pending, results = {}, [None] * len(generators)
        def advance(index, value=None, first=False):
            try:
                pending[index] = next(generators[index]) if first else generators[index].send(value)
            except StopIteration as done:
                results[index] = done.value
                pending.pop(index, None)
        try:
            for index in range(len(generators)):
                advance(index, first=True)
            while pending:
                groups = {}
                for index, (renderer, request) in pending.items():
                    key = renderer.batch_key
                    groups.setdefault(key, []).append((index, renderer, request))
                for group in groups.values():
                    renderer = group[0][1]
                    requests = [item[2] for item in group]
                    output = renderer.render_many(requests)
                    for (index, _, _), value in zip(group, output, strict=True):
                        advance(index, value)
            return results
        finally:
            for generator in generators:
                generator.close()

    def _capture_steps(self):
        if self._closed:
            raise RuntimeError("CameraMix3DGS is closed")
        states, background_origins = self._resolve_backgrounds()
        data = self.native.data  # Sole native data access; no sim.step/render here.
        frame, positions, quats, intrinsics = self._capture(data)
        rgb = tensor(data.output["rgb"])
        raw_depth = tensor(data.output[self.mix_cfg.depth_field])
        n = self.num_instances
        if rgb.ndim != 4 or rgb.shape[0] != n or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
            raise ValueError("Native rgb must be uint8 [env, height, width, 3]")
        if raw_depth.shape != (*rgb.shape[:-1], 1) or not raw_depth.is_floating_point():
            raise ValueError("Native depth must be floating [env, height, width, 1]")
        if (frame.shape != (n,) or positions.shape != (n, 3) or quats.shape != (n, 4)
                or intrinsics.shape != (n, 3, 3)):
            raise ValueError("Camera capture metadata has invalid environment dimensions")
        if any(v.device != rgb.device for v in (raw_depth, frame, positions, quats, intrinsics)):
            raise ValueError("Camera buffers and metadata must be on the same device")
        origins = (self._origins(positions) if background_origins is None
                   else positions.new_tensor(background_origins))
        signature = (frame, positions, quats, intrinsics, origins)
        generation = ((0, 0) if self.world is None
                      else (self.world.resource_generation, self.world.topology_generation))
        background_keys = tuple(None if cfg is None else
            (self._group_key(cfg, options), cfg.scene_position, cfg.scene_quaternion, revision)
            for cfg, options, revision in states)
        # Foreground topology changes require fresh composition, not a new
        # Gaussian background when camera/background keys are unchanged.
        force_composite = generation != self._generation
        background_changed = torch.ones(n, dtype=torch.bool, device=rgb.device)
        if self._signature is not None:
            # A new RTX frame needs fresh foreground composition, but a static
            # Gaussian scene only changes with its camera, placement or options.
            background_changed = torch.zeros_like(background_changed)
            for current, previous in zip(signature[1:], self._signature[1:]):
                background_changed |= (current != previous).reshape(n, -1).any(-1)
            background_changed |= torch.tensor(
                [a != b for a, b in zip(background_keys, self._background_keys)], device=rgb.device)
            changed = background_changed | (frame != self._signature[0]) | force_composite
            if not changed.any():
                return self._data
            uncached = torch.tensor([not options["cache_background"] for _, options, _ in states], device=rgb.device)
            background_changed |= changed & uncached
        height, width = rgb.shape[1:3]
        rotations = optical_rotation(quats)
        cached = self._rays_cache
        if (cached is None or cached[0] != (height, width)
                or not torch.equal(cached[1], intrinsics)):
            self._rays_cache = ((height, width), intrinsics.clone(), camera_rays(intrinsics, height, width))
        rays = self._rays_cache[2]
        depth = raw_depth / rays.norm(dim=-1, keepdim=True) if self.mix_cfg.depth_field == "distance_to_camera" else raw_depth
        if self._background is None:
            self._background = {"rgb": torch.zeros_like(rgb), "depth": torch.zeros_like(depth),
                                "alpha": torch.zeros_like(depth)}
        # Inactive rows pass through their native measurements.
        mixed = {"rgb": rgb, "depth": depth, "foreground_mask": torch.isfinite(depth) & (depth > 0),
                 "background_occlusion_mask": torch.zeros_like(depth, dtype=torch.bool),
                 "background_shadow_opacity": torch.zeros_like(depth)}
        groups = {}
        inactive = []
        for env_id, (cfg, options, _) in enumerate(states):
            if cfg is None:
                inactive.append(env_id)
            else:
                groups.setdefault(self._group_key(cfg, options), []).append(env_id)
        if inactive:
            inactive_ids = torch.tensor(inactive, device=rgb.device)
            for value in self._background.values():
                value[inactive_ids] = 0
        if groups:
            # Allocate composed output only when a background is actually active.
            mixed["rgb"], mixed["depth"] = rgb.clone(), depth.clone()
            # Compute isolation against ALL env origins, even across asset groups.
            masks = {}
            for env_ids in groups.values():
                cfg, options, _ = states[env_ids[0]]
                ids = torch.tensor(env_ids, device=rgb.device)
                shadow_enabled = options["composite_shadows"]["enabled"]
                if shadow_enabled not in masks:
                    mask_cfg = replace(self.mix_cfg, floor_height=None) if shadow_enabled else self.mix_cfg
                    masks[shadow_enabled] = foreground_mask(depth, rays, positions, rotations, origins,
                                                            mask_cfg, data.output)
                rgba = self._capture_rgba(data) if shadow_enabled or self._uses_rtx_matte else None
                render_ids = ids[background_changed[ids]]
                if len(render_ids):
                    # Build placements for the group once; changed rows alone reach gsplat.
                    placements = [states[i][0] for i in env_ids]
                    scene_rotations = rotation_xyzw(positions.new_tensor([p.scene_quaternion for p in placements]))
                    scene_positions = positions.new_tensor([p.scene_position for p in placements])
                    select = background_changed[ids]
                    scene_rotations, scene_positions = scene_rotations[select], scene_positions[select]
                    gs_rotations = scene_rotations.transpose(-1, -2) @ rotations[render_ids]
                    relative = positions[render_ids] - origins[render_ids] - scene_positions
                    gs_positions = torch.einsum("nji,nj->ni", scene_rotations, relative) / cfg.scene_scale
                    viewmats = torch.eye(4, device=rgb.device).repeat(len(render_ids), 1, 1)
                    viewmats[:, :3, :3] = gs_rotations.transpose(-1, -2)
                    viewmats[:, :3, 3] = -torch.einsum("nij,nj->ni", viewmats[:, :3, :3], gs_positions)
                    background = yield self.renderer, dict(
                        ply_path=cfg.ply_path, max_points=options["max_points"], viewmats=viewmats,
                        intrinsics=intrinsics[render_ids], width=width, height=height,
                        near=cfg.near / cfg.scene_scale, far=cfg.far / cfg.scene_scale,
                        **{key: options[key] for key in ("seed", "gaussian_scale", "opacity", "exclusion_boxes",
                                                       "background_color", "render_supersampling", "packed", "render_batch_size")},
                        resolution_scale=self._capture_scale)
                    for key, channels, dtype in (("rgb", 3, torch.uint8), ("depth", 1, torch.float32), ("alpha", 1, torch.float32)):
                        value = background[key]
                        if (not isinstance(value, torch.Tensor) or value.shape != (len(render_ids), height, width, channels)
                                or value.dtype != dtype or value.device != rgb.device):
                            raise ValueError(f"Renderer {key} does not match the camera batch contract")
                        self._background[key][render_ids] = value * cfg.scene_scale if key == "depth" else value
                result = compose(rgb[ids], depth[ids], masks[shadow_enabled][ids],
                                 {key: value[ids] for key, value in self._background.items()}, cfg,
                                 options=options, use_matte=self._uses_rtx_matte, rays=rays[ids], positions=positions[ids],
                                 rotations=rotations[ids], origins=origins[ids], rgba=rgba[ids] if rgba is not None else None)
                for key, value in result.items():
                    mixed[key][ids] = value
        result = self._publish(data, mixed, rgb, raw_depth, intrinsics, positions, quats, rays,
                               signature, generation, states, groups)
        self._background_keys = background_keys
        return result

    def _capture_rgba(self, data):
        if "rgba" not in data.output:
            raise ValueError("Composition requires rgba in the native Camera config")
        rgb_capture = ((data.info or {}).get("rgb") or {}).get("capture")
        rgba_capture = ((data.info or {}).get("rgba") or {}).get("capture")
        if rgb_capture is not None and (rgba_capture is None or any(
            not torch.equal(tensor(rgb_capture[key]), tensor(rgba_capture[key]))
            for key in ("frame", "pos_w", "quat_w_world", "intrinsic_matrices")
        )):
            raise ValueError("RGBA matte and RGB must come from the same capture")
        return tensor(data.output["rgba"])

    def _publish(self, data, mixed, rgb, raw_depth, intrinsics, positions, quats, rays, signature, generation, states, groups):
        output = {k: tensor(v) for k, v in data.output.items()}
        output.update(mixed, raw_rgb=rgb, raw_depth=raw_depth,
                      background_rgb=self._background["rgb"], background_depth=self._background["depth"],
                      background_alpha=self._background["alpha"])
        output["distance_to_image_plane"] = mixed["depth"]
        if "distance_to_camera" in output:
            output["distance_to_camera"] = mixed["depth"] * rays.norm(dim=-1, keepdim=True)
        if "rgba" in output:
            output["rgba"] = torch.cat((mixed["rgb"], torch.full_like(mixed["rgb"][..., :1], 255)), -1)
        scale = self._capture_scale
        if scale > 1:
            for key,value in tuple(output.items()):
                if key in {"raw_rgb","raw_depth"}:
                    continue
                if key in {"rgb","rgba","background_rgb"}:
                    output[key] = resolve_color(value,scale)
                elif key in {"background_alpha","background_shadow_opacity"}:
                    output[key] = resolve_mean(value,scale)
                elif value.ndim == 4:
                    output[key] = resolve_nearest(value,scale)
            calibration = intrinsics.clone(); calibration[:, :2] /= scale
        else:
            calibration = intrinsics
        output["raw_intrinsic_matrices"] = intrinsics
        for env_ids in groups.values():
            options = states[env_ids[0]][1]
            if options["anti_aliasing"]["method"] != "none" and options["anti_aliasing"]["enabled"]:
                ids = torch.tensor(env_ids, device=rgb.device)
                output["rgb"][ids] = antialias_rgb(output["rgb"][ids], options["anti_aliasing"])
        if "rgba" in output:
            output["rgba"] = torch.cat((output["rgb"],output["rgba"][...,3:]),-1)
        height,width = output["rgb"].shape[1:3]
        self._data = SimpleNamespace(output=output, pos_w=positions, quat_w_world=quats,
                                     intrinsic_matrices=calibration, image_shape=(height, width), info=data.info)
        # Only tiny identity metadata is copied, to detect in-place native updates.
        self._signature = tuple(v.clone() for v in signature)
        self._generation = generation
        return self._data

    def close(self):
        if self._closed:
            return
        if self._owns_renderer and self._renderer is not None:
            self._renderer.close()
        self.invalidate()
        self._renderer = None
        self._closed = True  # Native Camera remains Scene-owned.


__all__ = ["CameraMix3DGS", "CameraMix3DGSCfg", "RendererCfg"]
