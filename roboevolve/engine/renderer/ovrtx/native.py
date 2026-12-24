"""Isaac Lab owns camera buffers. A child process owns the resident USD and RTX."""

import re
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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

from .batch import TransformRows, groups
from .geometry import GeometryInput
from .pool import CameraSlots, worker_devices, worker_nodes
from .process import Engine
from .resident import ResidentCameras, partition, selected_rows, worker_inputs
from .transfer import ResidentTransfers


def _release_tiles(engines):
    # A completed Python Future alone does not fence asynchronous CUDA reads.
    # Wait on the consuming streams before a child can overwrite its IPC slot.
    devices = {engine.ipc_device for engine in engines if getattr(engine, "ipc_device", None) is not None}
    for device in devices:
        torch.cuda.current_stream(device).synchronize()


def _camera_sort_key(path):
    # Camera name first. Use the full prim path to disambiguate mounts and
    # compare numeric environment IDs in their natural order (env_2 < env_10).
    parts = re.split(r"(\d+)", path)
    parts[1::2] = map(int, parts[1::2])
    return path.rsplit("/", 1)[-1], parts, path


def export_layer(stage, *, remote):
    """Keep local asset references intact when a worker can reopen the same stage."""
    if not remote and hasattr(stage, "GetLayerStack"):
        from pxr import UsdUtils

        stack = set(stage.GetLayerStack())
        if (stage.GetPopulationMask().IncludesSubtree("/") and not stage.GetMutedLayers()
                and not stage.GetLoadRules().GetRules()
                and all(layer in stack or (not layer.dirty and layer.realPath and Path(layer.realPath).is_file())
                        for layer in stage.GetUsedLayers())):
            return UsdUtils.FlattenLayerStack(stage)
    # Remote workers cannot resolve host-local generated USDs. Anonymous and
    # modified reference layers also only exist in this process.
    return stage.Flatten()


class Bridge(BaseRenderer):
    def __init__(self, cfg):
        self.cfg = cfg
        if type(cfg.engines) is not int or cfg.engines < 1:
            raise ValueError("OVRTX engines must be a positive integer")
        self.resident_envs_per_worker = getattr(cfg, "resident_envs_per_worker", 0)
        if type(self.resident_envs_per_worker) is not int or self.resident_envs_per_worker < 0:
            raise ValueError("resident_envs_per_worker must be a nonnegative integer")
        self.shards = ()
        self.devices = worker_devices(cfg)
        self.nodes = worker_nodes(cfg)
        self.env_batch_size = getattr(cfg, "env_batch_size", 0)
        if type(self.env_batch_size) is not int or self.env_batch_size < 0:
            raise ValueError("env_batch_size must be a nonnegative integer")
        self.engines = []
        self.tmp = self.key = None
        self.camera_index = {}
        self.resident_cameras = ResidentCameras()
        self.transfers = None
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
        if self.transfers is not None:
            self.transfers.close()
            self.transfers = None
        self.resident_cameras = ResidentCameras()
        self.engines.clear()
        self.shards = ()
        if self.tmp is not None:
            self.tmp.cleanup()
            self.tmp = None
        self.key = None
        if self.geometry is not None:
            self.geometry.close()
        self.geometry = None
        self.camera_index.clear()

    def start(self, layout, cameras, batches, geometries=(), *, affine_transforms, count=None):
        self.close()
        self.tmp = tempfile.TemporaryDirectory()
        try:
            self.geometry = GeometryInput(self.stage, geometries, self.object_paths)
            # Each child authors its own products. Export the immutable layout once.
            self.geometry.bind_transforms(layout, affine_transforms=affine_transforms)
            stage = export_layer(self.stage, remote=bool(self.nodes))
            self.transform_rows = TransformRows(layout)
            if self.resident_envs_per_worker:
                self.shards = partition(count, self.resident_envs_per_worker, self.env_batch_size,
                                        cameras, self.cfg.batch, self.transform_rows)
                inputs = worker_inputs(stage, self.tmp.name, layout, cameras, self.geometry, self.shards)
                if self.nodes:
                    from .ray_engine import launch_engines

                    if len(self.nodes) != len(self.shards):
                        raise ValueError("Expected one Ray node address per resident worker")
                    self.engines = launch_engines(self.nodes, None, layout, cameras, None, self.cfg,
                                                  self.geometry, shards=inputs)
                else:
                    for i, (scene, objects, lenses, products, streams) in enumerate(inputs):
                        gpu = self.devices[i % len(self.devices)]
                        self.engines.append(Engine(scene, objects, lenses, products, self.cfg, streams, gpu=gpu))
                for engine, shard in zip(self.engines, self.shards, strict=True):
                    engine.rows = shard.rows
            else:
                scenes = [str(Path(self.tmp.name) / f"scene-{i}.usdc") for i in range(len(self.devices))]
                if not stage.Export(scenes[0]):
                    raise RuntimeError("Failed to export OVRTX scene")
                if self.nodes:
                    from .ray_engine import launch_engines

                    self.engines = launch_engines(self.nodes, scenes[0], layout, cameras, batches, self.cfg, self.geometry)
                else:
                    # Workers author different private layers. Finish copying before any
                    # child can edit the first one. Flatten/export only once per layout.
                    for scene in scenes[1:]:
                        shutil.copyfile(scenes[0], scene)
                    for scene, gpu in zip(scenes, self.devices, strict=True):
                        self.engines.append(
                            Engine(scene, layout, cameras, batches, self.cfg, self.geometry, gpu=gpu)
                        )
        except BaseException:
            self.close()
            raise
        self.key = (layout, cameras, affine_transforms)
        self.camera_index = {camera[0]: i for i, camera in enumerate(cameras)}
        self.product_count = sum(len(s.products) for s in self.shards) if self.shards else len(batches)
        self.next_engine = 0

    def _acquire(self, rows=None):
        if rows is not None:
            # Prefer the same tile history, then an idle worker. All workers
            # already own this scene. Never move a stage to balance a frame.
            order = [(self.next_engine + i) % len(self.engines) for i in range(len(self.engines))]
            free = [i for i in order if (f := getattr(self.engines[i], "pending", None)) is None or f.done()]
            if free:
                self.next_engine = next((i for i in free if getattr(self.engines[i], "rows", None) == rows),
                                        free[0])
        engine = self.engines[self.next_engine]
        engine.rows = rows
        pending = getattr(engine, "pending", None)
        if pending is not None:
            pending.result()
            engine.pending = None
        self.next_engine = (self.next_engine + 1) % len(self.engines)
        return engine

    def _send(self, engine, frame, poses, *, rgb_only=False):
        message = (frame.transforms.cpu().numpy(), poses)
        if self.geometry.dynamic:
            message += (self.geometry.snapshot(frame),)
        # Serialize here, before another physics step can mutate any borrowed array.
        engine.send_frame(message, rgb_only=rgb_only)

    @staticmethod
    def _receive(engine, *, recorded=False):
        ordinal = engine.receive()
        previous = getattr(engine, "last_ordinal", None)
        if recorded and previous is not None and ordinal != previous + 1:
            raise RuntimeError(f"Unexpected OVRTX frame ordinal {ordinal}")
        engine.last_ordinal = ordinal
        engine.completed += 1

    def _resident_capture(self, frame, cameras, count, poses, requested, consume, executor=None, *, all_channels=False, delivery=None):
        """Send each lens to its permanent worker. No stealing even with outstanding requests."""
        layout = self.resident_cameras.bind(frame, self.object_paths)
        geometries = tuple(frame.layout.geometries)
        if self.key != (layout, cameras, frame.layout.affine_transforms) or self.geometry.layout != geometries:
            self.start(layout, cameras, None, geometries, affine_transforms=frame.layout.affine_transforms, count=count)
        self.calibration_dirty = False
        if delivery is not None:
            cuda = delivery.device.type == "cuda" and all(
                getattr(e, "ipc_device", None) is not None for e in self.engines
            )
            if delivery.sharded and not cuda:
                raise ValueError("Sharded observations require local CUDA IPC on every resident worker")
            # Direct writes to destination slices require contiguous positions per worker.
            if not cuda or (not delivery.sharded and delivery.rows != tuple(sorted(delivery.rows))):
                delivery = None
            elif self.transfers is None:
                self.transfers = ResidentTransfers(len(self.engines))
        received = []
        for shard, engine in zip(self.shards, self.engines, strict=True):
            if shard.rows[0] not in poses:
                continue
            if getattr(engine, "pending", None) is not None:
                engine.pending.result()
                engine.pending = None
            indices = getattr(engine, "transform_indices", None)
            if indices is None or indices.device != frame.transforms.device:
                indices = torch.as_tensor(shard.transforms, device=frame.transforms.device, dtype=torch.long)
                engine.transform_indices = indices
            transforms = frame.transforms.index_select(0, indices).cpu().numpy()
            matrices = np.stack([poses[i] for i in shard.lenses])
            packet = (transforms, matrices)
            if self.geometry.dynamic:
                packet += (self.geometry.snapshot(frame, env_ids=shard.rows),)
            engine.send_frame(packet, rgb_only=not all_channels)
            received.append((shard, engine))

        def finish():
            if delivery is not None:
                return self.transfers.collect(received, requested, delivery, all_channels, self._receive)
            images = {}
            for shard, engine in received:
                self._receive(engine, recorded=True)
                images.update(zip(shard.lenses, engine.images, strict=True))
            try:
                return consume([images[i] if all_channels else images[i]["rgb"] for i in requested])
            finally:
                _release_tiles(engine for _, engine in received)

        if executor is None:
            return finish()
        future = executor.submit(finish)
        # The caller may borrow tiles until consume returns. Keep every contributing
        # worker busy through the final copy, including across partial requests.
        for _, engine in received:
            engine.pending = future
        return future

    def _resident_rows(self, frame, cameras, rows, executor, consume, all_channels, available, delivery):
        ordered = sorted(available or cameras, key=lambda c: _camera_sort_key(c.camera_paths[0]))
        count = len(ordered[0].camera_paths)
        active = selected_rows(rows, count, self.resident_envs_per_worker)
        cache = self.resident_cameras
        cache.bind(frame, self.object_paths)
        descriptors, matrices, indices = [], [], {}
        for camera in ordered:
            if len(camera.camera_paths) != count:
                raise ValueError("Mismatched resident OVRTX camera rows")
            indices.update((path, len(descriptors) + i) for i, path in enumerate(camera.camera_paths))
            descriptors.extend(cache.descriptors(camera))
            matrices.append(cache.poses(camera, frame, active))
        values = torch.stack(matrices).cpu().numpy()
        poses = {view * count + row: matrix for view, group in enumerate(values)
                 for row, matrix in zip(active, group, strict=True)}
        requested = [indices[c.camera_paths[row]] for c in cameras for row in rows]
        return self._resident_capture(frame, tuple(descriptors), count, poses, requested,
                                      consume, executor, all_channels=all_channels, delivery=delivery)

    def submit_rows(self, frame, cameras, rows, executor, consume, *, all_channels=False, available=None, delivery=None):
        """Submit selected environment rows without priming full-world camera products."""
        if not rows:
            raise ValueError("OVRTX requires at least one environment")
        frame.ready.wait()
        if self.resident_envs_per_worker:
            return self._resident_rows(frame, cameras, rows, executor, consume, all_channels, available, delivery)
        # Fixed camera order makes affinity independent of request order.
        ordered = sorted(cameras, key=lambda c: _camera_sort_key(c.camera_paths[0]))
        slots = CameraSlots.create(ordered, self.env_batch_size or len(rows))
        layout = tuple(self.object_paths.get(k, k) for k in frame.layout.transform_ids)
        geometries = tuple(frame.layout.geometries)
        if self.key != (layout, slots.cameras, frame.layout.affine_transforms) or self.geometry.layout != geometries:
            batches = groups([c[1] for c in slots.cameras], self.cfg.batch)
            self.start(layout, slots.cameras, batches, geometries, affine_transforms=frame.layout.affine_transforms)
        self.calibration_dirty = False
        matrices = [c.cfg.mount.world_transforms(frame, env_ids=rows).cpu().numpy() for c in ordered]
        offsets = [ordered.index(c) * slots.width for c in cameras]
        tiles = [None] * (len(rows) * len(cameras))
        pending = []

        def receive(engine, positions):
            self._receive(engine, recorded=True)
            try:
                return collect(engine, positions)
            finally:
                _release_tiles((engine,))

        def collect(engine, positions):
            for view, offset in enumerate(offsets):
                for i, position in enumerate(positions):
                    image = engine.images[offset + i]
                    if len(rows) > slots.width:
                        # The next sub-batch may reuse this shared slot.
                        image = {k: (v.clone() if isinstance(v, torch.Tensor) else v.copy())
                                 for k, v in image.items() if all_channels or k == "rgb"}
                    tiles[view * len(rows) + position] = image if all_channels else image["rgb"]
            if len(rows) <= slots.width:
                return consume(tiles)

        for ids, positions, poses in slots.batches(matrices, rows):
            engine = self._acquire(ids)
            selected = self.transform_rows.select(ids)
            indices = torch.as_tensor(selected, device=frame.transforms.device, dtype=torch.long)
            transforms = frame.transforms.index_select(0, indices).cpu().numpy()
            updates = self.geometry.snapshot(frame, env_ids=ids) if self.geometry.dynamic else None
            engine.send_frame((transforms, poses, updates, selected), rgb_only=not all_channels)
            engine.pending = executor.submit(receive, engine, positions)
            pending.append(engine.pending)
        if len(pending) == 1:
            return pending[0]

        def finish():
            for future in pending:
                future.result()
            return consume(tiles)

        return executor.submit(finish)

    def submit_rgb(self, frame, cameras, executor, consume, *, all_channels=False):
        """Record camera-major RGB tiles without publishing delayed policy observations.

        The caller primes the cameras synchronously. The consumer owns the shared
        image slots only until it returns. An ordered executor preserves video order.
        """
        if self.resident_envs_per_worker:
            rows = tuple(range(len(cameras[0].camera_paths)))
            return self.submit_rows(frame, cameras, rows, executor, consume, all_channels=all_channels)
        if not self.engines or tuple(frame.layout.geometries) != self.geometry.layout:
            raise RuntimeError("Prime OVRTX before recording a new scene layout")
        layout = tuple(self.object_paths.get(k, k) for k in frame.layout.transform_ids)
        paths = [p for camera in cameras for p in camera.camera_paths]
        if (layout != self.key[0] or frame.layout.affine_transforms != self.key[2]
                or set(paths) != self.camera_index.keys()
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
        self._send(engine, frame, poses, rgb_only=not all_channels)

        def finish():
            self._receive(engine, recorded=True)
            try:
                if all_channels:
                    return consume([engine.images[i] for i in indices])
                return consume([engine.images[i]["rgb"] for i in indices])
            finally:
                _release_tiles((engine,))

        engine.pending = executor.submit(finish)
        return engine.pending

    def replay_rgb(self, frames, cameras, executor, consume, *, deadline_ms=250.0, all_channels=False,
                   read_ahead=False):
        """Render a lazy sequence of saved SceneFrames in order with bounded read-ahead.

        As for submit_rgb, prime the camera set first. The consumer must copy
        borrowed tiles and return its result, leaving publication to the caller.
        Each yielded pair contains elapsed milliseconds and the result, or
        None for an expired frame.
        """
        from .replay import ReplayWindow

        if not self.engines:
            raise RuntimeError("Prime OVRTX before replay")
        cameras = tuple(cameras)

        def submit(frame):
            return self.submit_rgb(frame, cameras, executor, consume, all_channels=all_channels)

        return ReplayWindow(len(self.engines), deadline_ms).run(frames, submit, read_ahead=read_ahead)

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

        if self.resident_envs_per_worker:
            ordered = sorted(render_data, key=lambda d: _camera_sort_key(d.spec.camera_prim_paths[0]))
            count = len(ordered[0].spec.camera_prim_paths)
            paths = tuple(p for d in ordered for p in d.spec.camera_prim_paths)
            descriptors = tuple(views[p][0] for p in paths)
            poses = {i: views[p][1] for i, p in enumerate(paths)}

            def copy(tiles):
                for path, images in zip(paths, tiles, strict=True):
                    _, _, data, row = views[path]
                    for key, buf in images.items():
                        dst = tensor_data(data.outputs[key])[row]
                        dst.copy_(torch.as_tensor(buf).reshape(dst.shape))

            return self._resident_capture(frame, descriptors, count, poses, range(len(paths)), copy,
                                          all_channels=True)

        # Reuse the resident tile order independently of the caller's order.
        # Compare the full descriptors so calibration and output changes still rebuild.
        paths = self.camera_index.keys()
        if paths != views.keys():
            paths = sorted(views, key=_camera_sort_key)
        cameras = [views[path][0] for path in paths]
        layout = tuple(self.object_paths.get(key, key) for key in frame.layout.transform_ids)
        geometries = tuple(frame.layout.geometries)
        if self.key != (layout, cameras, frame.layout.affine_transforms) or self.geometry.layout != geometries:
            self.start(layout, cameras, groups([c[1] for c in cameras], self.cfg.batch), geometries,
                       affine_transforms=frame.layout.affine_transforms)
        self.calibration_dirty = False
        engine = self._acquire()
        ordered_poses = [views[path][1] for path in self.camera_index]
        try:
            self._send(engine, frame, ordered_poses)
            self._receive(engine)
        except (OSError, EOFError):
            self.close()
            raise
        try:
            for path, (_, _, data, row) in views.items():
                images = engine.images[self.camera_index[path]]
                for key, buf in images.items():
                    dst = tensor_data(data.outputs[key])[row]
                    dst.copy_(torch.as_tensor(buf).reshape(dst.shape))
        finally:
            _release_tiles((engine,))


@configclass
class Config(RendererCfg):
    renderer_type: str = "ovrtx"
    class_type: type = Bridge
    batch: str = "auto"
    quality: bool = True
    path_splitting: bool = True
    extra_transmission_bounces: int = 0
    engines: int = 2
    cuda_ipc: bool = True
    worker_gpus: tuple = ()
    worker_nodes: tuple = ()
    env_batch_size: int = 0
    resident_envs_per_worker: int = 0
