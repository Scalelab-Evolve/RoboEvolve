"""Isaac Lab owns camera buffers. A child process owns the resident USD and RTX."""

import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import warp as wp
from isaaclab.renderers.base_renderer import BaseRenderer
from isaaclab.renderers.output_contract import (
    RenderBufferKind as Kind,
)
from isaaclab.renderers.output_contract import (
    RenderBufferSpec as Spec,
)
from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.utils import configclass

from .batch import groups, shared_images
from .geometry import GeometryInput


def _camera_sort_key(path):
    # Camera name first. Use the full prim path to disambiguate mounts and
    # compare numeric environment IDs in their natural order (env_2 < env_10).
    parts = re.split(r"(\d+)", path)
    parts[1::2] = map(int, parts[1::2])
    return path.rsplit("/", 1)[-1], parts, path


class Engine:
    """One resident OVRTX process with its own camera buffers and USD layer."""

    def __init__(self, scene, layout, cameras, batches, cfg, geometry):
        self.proc = self.conn = None
        try:
            self._launch(scene, layout, cameras, batches, cfg, geometry)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        self.images = None

    def _launch(self, scene, layout, cameras, batches, cfg, geometry):
        self.conn, child = multiprocessing.Pipe()
        root = Path(__file__).resolve().parents[4]
        env = dict(
            os.environ,
            OVRTX_PXR_SCHEMA_AUTO_REGISTER="0",
            PYTHONPATH=str(root / ".cache/ovdeps"),
        )
        fd = os.memfd_create("ovrtx-camera-batch")
        try:
            self.images = shared_images(fd, cameras, create=True)
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("worker.py")),
                    str(child.fileno()),
                    str(fd),
                ],
                env=env,
                pass_fds=(child.fileno(), fd),
            )
        finally:
            os.close(fd)
            child.close()
        self.conn.send(
            (
                scene,
                layout,
                cameras,
                batches,
                cfg.quality,
                getattr(cfg, "extra_transmission_bounces", 0),
                str(root / ".cache/ovrtx"),
                tuple(geometry.fixed),
                tuple(geometry.surfaces),
            )
        )
        self.key = (layout, cameras)
        self.product_count = len(batches)
        self.completed = 0


class Bridge(BaseRenderer):
    def __init__(self, cfg):
        self.cfg = cfg
        if type(cfg.engines) is not int or cfg.engines < 1:
            raise ValueError("OVRTX engines must be a positive integer")
        self.engines = []
        self.tmp = self.key = None
        self.camera_index = {}
        self.source = None
        self.object_paths = {}
        self.geometry = None
        self.calibration_dirty = False

    def supported_output_types(self):
        return {
            Kind.RGB: Spec(3, wp.uint8),
            Kind.RGBA: Spec(4, wp.uint8),
            Kind.DEPTH: Spec(1, wp.float32),
            Kind.DISTANCE_TO_IMAGE_PLANE: Spec(1, wp.float32),
            Kind.DISTANCE_TO_CAMERA: Spec(1, wp.float32),
        }

    def prepare_stage(self, stage, num_envs):
        if self.engines and self.stage is not stage:
            self.close()
        self.stage = stage

    def create_render_data(self, spec):
        return SimpleNamespace(spec=spec)

    def set_outputs(self, data, outputs):
        data.outputs = outputs

    def update_camera(self, data, pos, quat, intrinsics):
        data.pose = (pos, quat, intrinsics)

    def update_camera_intrinsics(self, data, intrinsics, parameters):
        self.calibration_dirty = True  # Commit pending SDK changes on the next synchronous capture.

    def update_transforms(self):
        pass  # Read a single coherent frame in render_batch.

    def update_geometries(self):
        pass  # Snapshot geometry with transforms in render_batch.

    def read_output(self, data, camera_data):
        pass  # render_batch fills the camera-owned tensors directly.

    def cleanup(self, data):
        self.close()

    def render(self, data):
        self.render_batch([data])

    def close(self):
        for engine in self.engines:
            pending = getattr(engine, "pending", None)
            if pending is not None:
                pending.exception()
            engine.close()
        self.engines.clear()
        if self.tmp is not None:
            self.tmp.cleanup()
            self.tmp = None
        self.key = None
        self.geometry = None
        self.camera_index.clear()

    def start(self, layout, cameras, batches, geometries=()):
        self.close()
        self.tmp = tempfile.TemporaryDirectory()
        try:
            self.geometry = GeometryInput(self.stage, geometries, self.object_paths)
            # Each child authors its own products. Export the immutable layout once.
            stage = self.stage.Flatten()
            for index in range(self.cfg.engines):
                scene = str(Path(self.tmp.name) / f"scene-{index}.usdc")
                if not stage.Export(scene):
                    raise RuntimeError("Failed to export OVRTX scene")
                self.engines.append(
                    Engine(scene, layout, cameras, batches, self.cfg, self.geometry)
                )
        except BaseException:
            self.close()
            raise
        self.key = (layout, cameras)
        self.camera_index = {camera[0]: i for i, camera in enumerate(cameras)}
        self.product_count = len(batches)
        self.next_engine = 0

    def _acquire(self):
        engine = self.engines[self.next_engine]
        pending = getattr(engine, "pending", None)
        if pending is not None:
            pending.result()
            engine.pending = None
        self.next_engine = (self.next_engine + 1) % len(self.engines)
        return engine

    def _send(self, engine, frame, poses):
        message = (frame.transforms.cpu().numpy(), poses)
        if self.geometry.layout or self.geometry.local:
            message += (self.geometry.snapshot(frame),)
        # Serialize here, before another physics step can mutate any borrowed array.
        engine.conn.send(message)

    @staticmethod
    def _receive(engine, *, recorded=False):
        if not engine.conn.poll(600):
            raise TimeoutError("OVRTX frame timed out")
        ordinal = engine.conn.recv()
        previous = getattr(engine, "last_ordinal", None)
        if recorded and previous is not None and ordinal != previous + 1:
            raise RuntimeError(f"Unexpected OVRTX frame ordinal {ordinal}")
        engine.last_ordinal = ordinal
        engine.completed += 1

    def submit_rgb(self, frame, cameras, executor, consume, *, all_channels=False):
        """Record camera-major RGB tiles without publishing delayed policy observations.

        The caller primes the cameras synchronously. The consumer owns the shared
        image slots only until it returns. An ordered executor preserves video order.
        """
        if not self.engines or tuple(frame.layout.geometries) != self.geometry.layout:
            raise RuntimeError("Prime OVRTX before recording a new scene layout")
        layout = tuple(self.object_paths.get(k, k) for k in frame.layout.transform_ids)
        paths = [p for camera in cameras for p in camera.camera_paths]
        if (layout != self.key[0] or set(paths) != self.camera_index.keys()
                or len(paths) != len(self.camera_index)):
            raise ValueError("OVRTX recording requires one fixed camera set and scene layout")
        indices = [self.camera_index[p] for p in paths]
        poses = [None] * len(paths)
        frame.ready.wait()
        for camera in cameras:
            matrices = camera.cfg.mount.world_transforms(frame).cpu().numpy()
            for path, pose in zip(camera.camera_paths, matrices, strict=True):
                poses[self.camera_index[path]] = pose
        engine = self._acquire()
        self._send(engine, frame, poses)

        def finish():
            self._receive(engine, recorded=True)
            if all_channels:
                return consume([engine.images[i] for i in indices])
            return consume([engine.images[i]["rgb"] for i in indices])

        engine.pending = executor.submit(finish)
        return engine.pending

    def render_batch(self, render_data):
        if not render_data or self.source is None:
            return
        from isaaclab.utils.math import convert_camera_frame_orientation_convention

        from roboevolve.engine._isaaclab.arrays import tensor_data
        from roboevolve.utils.pose import Pose

        frame = self.source.read()
        frame.ready.wait()
        views = {}
        for data in render_data:
            spec = data.spec
            pos, quat, K = map(tensor_data, data.pose)
            q = convert_camera_frame_orientation_convention(
                quat, origin="world", target="opengl"
            )
            poses = (
                Pose(torch.cat((pos, q), dim=-1))
                .to_transformation_matrix()
                .cpu()
                .numpy()
            )
            if len(spec.camera_prim_paths) != len(pos):
                raise ValueError(
                    "OVRTX requires authored camera paths for every environment"
                )
            for row, path in enumerate(spec.camera_prim_paths):
                if path in views:
                    raise ValueError(f"Duplicate OVRTX camera prim path: {path}")
                intr = tuple(round(float(v), 4) for v in K[row].flatten().tolist())
                camera = (
                    path,
                    (spec.cfg.width, spec.cfg.height, intr),
                    tuple(spec.cfg.data_types),
                )
                views[path] = (camera, poses[row], data, row)

        # Reuse the resident tile order independently of the caller's order.
        # Compare the full descriptors so calibration and output changes still rebuild.
        paths = self.camera_index.keys()
        if paths != views.keys():
            paths = sorted(views, key=_camera_sort_key)
        cameras = [views[path][0] for path in paths]
        layout = tuple(self.object_paths.get(key, key) for key in frame.layout.transform_ids)
        geometries = tuple(frame.layout.geometries)
        if self.key != (layout, cameras) or self.geometry.layout != geometries:
            self.start(layout, cameras, groups([c[1] for c in cameras], self.cfg.batch), geometries)
        self.calibration_dirty = False
        engine = self._acquire()
        ordered_poses = [views[path][1] for path in self.camera_index]
        try:
            self._send(engine, frame, ordered_poses)
            self._receive(engine)
        except (OSError, EOFError):
            self.close()
            raise
        for path, (_, _, data, row) in views.items():
            images = engine.images[self.camera_index[path]]
            for key, buf in images.items():
                dst = tensor_data(data.outputs[key])[row]
                dst.copy_(torch.from_numpy(buf).reshape(dst.shape))


@configclass
class Config(RendererCfg):
    renderer_type: str = "ovrtx"
    class_type: type = Bridge
    batch: str = "auto"
    quality: bool = True
    extra_transmission_bounces: int = 0
    engines: int = 2
