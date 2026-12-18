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


def _camera_sort_key(path):
    # Camera name first. Use the full prim path to disambiguate mounts and
    # compare numeric environment IDs in their natural order (env_2 < env_10).
    parts = re.split(r"(\d+)", path)
    parts[1::2] = map(int, parts[1::2])
    return path.rsplit("/", 1)[-1], parts, path


class Engine:
    """One resident OVRTX process with its own camera buffers and USD layer."""

    def __init__(self, scene, layout, cameras, batches, quality):
        self.proc = self.conn = None
        try:
            self._launch(scene, layout, cameras, batches, quality)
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

    def _launch(self, scene, layout, cameras, batches, quality):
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
                quality,
                str(root / ".cache/ovrtx"),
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

    def supported_output_types(self):
        return {
            Kind.RGB: Spec(3, wp.uint8),
            Kind.RGBA: Spec(4, wp.uint8),
            Kind.DEPTH: Spec(1, wp.float32),
            Kind.DISTANCE_TO_IMAGE_PLANE: Spec(1, wp.float32),
            Kind.DISTANCE_TO_CAMERA: Spec(1, wp.float32),
        }

    def prepare_stage(self, stage, num_envs):
        self.stage = stage

    def create_render_data(self, spec):
        return SimpleNamespace(spec=spec)

    def set_outputs(self, data, outputs):
        data.outputs = outputs

    def update_camera(self, data, pos, quat, intrinsics):
        data.pose = (pos, quat, intrinsics)

    def update_camera_intrinsics(self, data, intrinsics, parameters):
        pass  # Calibration is read at capture after the SDK commits pending changes.

    def update_transforms(self):
        pass  # Read a single coherent frame in render_batch.

    def update_geometries(self):
        pass

    def read_output(self, data, camera_data):
        pass  # render_batch fills the camera-owned tensors directly.

    def cleanup(self, data):
        self.close()

    def render(self, data):
        self.render_batch([data])

    def close(self):
        for engine in self.engines:
            engine.close()
        self.engines.clear()
        if self.tmp is not None:
            self.tmp.cleanup()
            self.tmp = None
        self.key = None
        self.camera_index.clear()

    def start(self, layout, cameras, batches):
        self.close()
        self.tmp = tempfile.TemporaryDirectory()
        try:
            # Each child authors its own products. Export the immutable layout once.
            stage = self.stage.Flatten()
            for index in range(self.cfg.engines):
                scene = str(Path(self.tmp.name) / f"scene-{index}.usdc")
                if not stage.Export(scene):
                    raise RuntimeError("Failed to export OVRTX scene")
                self.engines.append(
                    Engine(scene, layout, cameras, batches, self.cfg.quality)
                )
        except BaseException:
            self.close()
            raise
        self.key = (layout, cameras)
        self.camera_index = {camera[0]: i for i, camera in enumerate(cameras)}
        self.product_count = len(batches)
        self.next_engine = 0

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
        layout = tuple(frame.layout.transform_ids)
        if self.key != (layout, cameras):
            self.start(layout, cameras, groups([c[1] for c in cameras], self.cfg.batch))
        engine = self.engines[self.next_engine]
        ordered_poses = [views[path][1] for path in self.camera_index]
        try:
            engine.conn.send((frame.transforms.cpu().numpy(), ordered_poses))
            if not engine.conn.poll(600):
                raise TimeoutError("OVRTX frame timed out")
            engine.conn.recv()
        except (OSError, EOFError):
            self.close()
            raise
        engine.completed += 1
        self.next_engine = (self.next_engine + 1) % len(self.engines)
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
    engines: int = 2
