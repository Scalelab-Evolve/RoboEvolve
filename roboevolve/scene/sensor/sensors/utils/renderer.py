"""Batched gsplat RGB + expected-depth renderer, without Isaac/Kit imports."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import fcntl
import importlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Hashable, Protocol

import torch


@dataclass(frozen=True)
class RendererCfg:
    mode: str = "process"
    device: str = "cuda:0"
    python_executable: str | None = None
    timeout: float = 180.0
    max_cached_scenes: int = 2
    transport: str = "cuda_ipc"
    max_cached_batches: int = 4
    env: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if self.transport not in {"cuda_ipc", "cpu"}:
            raise ValueError("Renderer transport must be cuda_ipc or cpu")
        if self.max_cached_batches < 1:
            raise ValueError("Renderer batch cache capacity must be positive")
        if self.mode not in {"process", "inprocess"}:
            raise ValueError("Renderer mode must be process or inprocess")
        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError("gsplat requires a CUDA device")
        object.__setattr__(self, "device", str(torch.device("cuda", 0 if device.index is None else device.index)))
        if not 0 < self.timeout < float("inf") or self.max_cached_scenes < 1:
            raise ValueError("Renderer timeout and cache capacity must be positive")
        pairs = tuple(sorted(dict(self.env).items()))
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in pairs):
            raise TypeError("Renderer env must contain string key/value pairs")
        object.__setattr__(self, "env", pairs)
        if self.mode == "inprocess" and pairs:
            raise ValueError("Renderer env overrides require process mode")

    @property
    def python(self):
        local = Path(__file__).parent / ".venv/bin/python"
        return str(Path(self.python_executable or os.environ.get("CAMERA_MIX_3DGS_PYTHON")
                        or (local if local.exists() else sys.executable)).expanduser().absolute())


class Renderer(Protocol):
    """Batch renderer shared by in-process renderers and process leases."""

    @property
    def batch_key(self) -> Hashable: ...

    def render_many(self, requests: list[dict[str, Any]]) -> list[dict[str, torch.Tensor]]: ...

    def close(self) -> None: ...


class GaussianRenderer:
    """Cache decoded scenes on GPU; one rasterization call for a camera batch.

    Inputs use OpenCV/ROS optical axes (+Z forward, +X right, +Y down).
    Returned RGB is uint8 NHWC, depth is optical Z, alpha is float NHW1.
    """

    def __init__(self, cfg: RendererCfg):
        self.cfg = cfg
        self._scenes = OrderedDict()
        self._rasterization = None
        self.stats = {"scene_uploads": 0, "rasterizations": 0, "rendered_views": 0}

    @property
    def batch_key(self):
        return id(self)

    def prepare(self):
        if self._rasterization is not None:
            return
        # JIT builds from separate World processes must not delete each other's
        # gsplat build directories. No monkey-patching of torch is needed.
        root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions"))
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".evolve_gsplat.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            backend = importlib.import_module("gsplat.cuda._backend")
            if backend._C is None:
                raise RuntimeError("gsplat CUDA extension is unavailable in the renderer environment")
            self._rasterization = importlib.import_module("gsplat.rendering").rasterization

    def _scene(self, path, max_points, seed=0, gaussian_scale=1., opacity=1., exclusion_boxes=()):
        if __package__:
            from roboevolve.scene.sensor.sensors.utils.gaussian_ply import _load_gaussian_ply
        else:  # Standalone server in an isolated rendering environment.
            from gaussian_ply import _load_gaussian_ply
        path = Path(path).expanduser().resolve(strict=True)
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size, max_points, seed, gaussian_scale, opacity,
               json.dumps(exclusion_boxes, sort_keys=True))
        if key not in self._scenes:
            # Evict before upload, avoiding a temporary third scene on the GPU.
            while len(self._scenes) >= self.cfg.max_cached_scenes:
                self._scenes.popitem(last=False)
            self.stats["scene_uploads"] += 1
            splats = _load_gaussian_ply(path, max_points=max_points, seed=seed, include_sh=True)
            arrays = dict(means=splats.means, quats=splats.quats, scales=splats.scales,
                          opacities=splats.opacities,
                          colors=splats.sh_coefficients if splats.sh_coefficients is not None else splats.colors)
            tensors = {k: torch.as_tensor(v, device=self.cfg.device, dtype=torch.float32)
                       for k, v in arrays.items()}
            if any(not torch.isfinite(v).all() for v in tensors.values()):
                raise ValueError("Gaussian scene contains non-finite parameters")
            keep = torch.ones(len(tensors["means"]), dtype=torch.bool, device=self.cfg.device)
            for box in exclusion_boxes:
                angle = math.radians(box.get("yaw_degrees", 0.))
                c, s = math.cos(angle), math.sin(angle)
                rotation = tensors["means"].new_tensor(((c,-s,0),(s,c,0),(0,0,1)))
                local = (tensors["means"]-tensors["means"].new_tensor(box["center"])) @ rotation
                keep &= ~(local.abs() <= local.new_tensor(box["size"])*.5).all(-1)
            if exclusion_boxes:
                tensors = {k: v[keep] for k,v in tensors.items()}
            tensors["scales"] = (tensors["scales"]*gaussian_scale).clamp(min=1e-8)
            tensors["opacities"] = (tensors["opacities"]*opacity).clamp(0,1)
            self._scenes[key] = (tensors, splats.sh_degree)
        self._scenes.move_to_end(key)
        return self._scenes[key]

    @torch.inference_mode()
    def render(self, *, ply_path, max_points, viewmats, intrinsics, width, height, near, far,
               seed=0, gaussian_scale=1., opacity=1., exclusion_boxes=(), background_color=(0,0,0),
               render_supersampling=1, resolution_scale=1, packed=False, render_batch_size=0):
        if type(render_batch_size) is not int or render_batch_size < 0:
            raise ValueError("render_batch_size must be a nonnegative integer")
        if render_batch_size and len(viewmats) > render_batch_size:
            # Bound projection/intersection intermediates independently of world
            # size. Each view keeps every Gaussian and the full requested resolution.
            chunks = [self.render(ply_path=ply_path, max_points=max_points,
                viewmats=viewmats[i:i+render_batch_size], intrinsics=intrinsics[i:i+render_batch_size],
                width=width, height=height, near=near, far=far, seed=seed,
                gaussian_scale=gaussian_scale, opacity=opacity, exclusion_boxes=exclusion_boxes,
                background_color=background_color, render_supersampling=render_supersampling,
                resolution_scale=resolution_scale, packed=packed)
                for i in range(0, len(viewmats), render_batch_size)]
            return {key: torch.cat([chunk[key] for chunk in chunks]) for key in ("rgb", "depth", "alpha")}
        self.prepare()
        tensors, degree = self._scene(ply_path, max_points, seed, gaussian_scale, opacity, exclusion_boxes)
        viewmats = viewmats.to(device=self.cfg.device, dtype=torch.float32)
        intrinsics = intrinsics.to(device=self.cfg.device, dtype=torch.float32)
        sampling = (render_supersampling + resolution_scale-1)//resolution_scale
        if sampling > 1:
            intrinsics = intrinsics.clone()
            intrinsics[:, :2] *= sampling
        color = torch.tensor(background_color, device=self.cfg.device, dtype=torch.float32)/255.
        if len(tensors["means"]) == 0:
            return {"rgb": (color*255).to(torch.uint8).expand(len(viewmats),height,width,3),
                    "depth": torch.zeros((len(viewmats),height,width,1),device=self.cfg.device),
                    "alpha": torch.zeros((len(viewmats),height,width,1),device=self.cfg.device)}
        self.stats["rasterizations"] += 1
        self.stats["rendered_views"] += len(viewmats)
        rendered, alpha, _ = self._rasterization(
            **tensors, viewmats=viewmats, Ks=intrinsics, width=width*sampling, height=height*sampling,
            near_plane=near, far_plane=far, sh_degree=degree, packed=packed,
            render_mode="RGB+ED",
            backgrounds=None if packed else color.expand(len(viewmats),3),
        )
        depth = rendered[..., 3:4]
        depth = torch.where((alpha > 1e-6) & torch.isfinite(depth) & (depth > 0), depth, 0.)
        # Some gsplat versions validate packed backgrounds against the sparse
        # point shape rather than the image batch. Equivalent alpha composition
        # here avoids that backend assertion without modifying the dependency.
        colors = rendered[..., :3]
        if packed:
            colors = colors + (1-alpha)*color
        rgb = (colors.clamp(0, 1)*255).to(torch.uint8)
        if sampling > 1:
            if __package__:
                from roboevolve.scene.sensor.sensors.utils.sampling import resolve_mean, downsample_lanczos
            else:
                from sampling import resolve_mean, downsample_lanczos
            rgb = downsample_lanczos(rgb, sampling)
            weighted = resolve_mean(depth*alpha, sampling)
            alpha = resolve_mean(alpha, sampling)
            depth = torch.where(alpha > 1e-6, weighted/alpha.clamp(min=1e-6),0.)
        return {"rgb": rgb, "depth": depth, "alpha": alpha}

    def render_many(self, requests):
        jobs, indices = group_requests(requests)
        return split_results([self.render(**job) for job in jobs], indices)

    def close(self):
        self._scenes.clear()


def create_renderer(cfg: RendererCfg) -> Renderer:
    if cfg.mode == "inprocess":
        return GaussianRenderer(cfg)
    from roboevolve.scene.sensor.sensors.utils.render_process import RendererProcess
    return RendererProcess.acquire(cfg)


def group_requests(requests):
    """Batch compatible camera requests; keep input order and environment rows."""
    groups, indices = OrderedDict(), []
    for request in requests:
        options = {k: v for k, v in request.items() if k not in ('viewmats', 'intrinsics')}
        key = (json.dumps(options, sort_keys=True), str(request['viewmats'].device))
        if key not in groups:
            groups[key] = (len(groups), options, [], [], 0)
        number, options, views, intrinsics, offset = groups[key]
        count = len(request['viewmats'])
        views.append(request['viewmats'])
        intrinsics.append(request['intrinsics'])
        indices.append((number, offset, offset + count))
        groups[key] = (number, options, views, intrinsics, offset + count)
    jobs = [{**options, 'viewmats': torch.cat(views), 'intrinsics': torch.cat(intrinsics)}
            for _, options, views, intrinsics, _ in groups.values()]
    return jobs, indices


def split_results(results, indices):
    return [{key: value[start:end] for key, value in results[number].items()}
            for number, start, end in indices]
