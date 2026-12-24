"""One isolated OVRTX subprocess. Also usable by a Ray actor without Kit."""

import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

from .batch import shared_images
from .cuda_images import allocate, visible_ordinal


class Engine:
    """One resident OVRTX process with its own camera buffers and USD layer."""

    def __init__(self, scene, layout, cameras, batches, cfg, geometry, *, gpu=None):
        self.gpu = gpu
        self.ipc_device = self._slots = None
        self.proc = self.conn = None
        try:
            self._launch(scene, layout, cameras, batches, cfg, geometry)
        except BaseException:
            self.close()
            raise

    def send_frame(self, packet, *, rgb_only):
        # Local consumers borrow mapped arrays directly, without transmitting channels.
        self.conn.send(packet)

    def receive(self):
        if not self.conn.poll(600):
            raise TimeoutError("OVRTX frame timed out")
        return self.conn.recv()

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
        self.images = self._slots = None

    def _launch(self, scene, layout, cameras, batches, cfg, geometry):
        self.conn, child = multiprocessing.Pipe()
        root = Path(__file__).resolve().parents[4]
        env = dict(
            os.environ,
            OVRTX_PXR_SCHEMA_AUTO_REGISTER="0",
            PYTHONPATH=str(root / ".cache/ovdeps"),
        )
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.gpu
        handles = None
        fd = None
        ordinal = visible_ordinal(self.gpu, os.environ.get("CUDA_VISIBLE_DEVICES"))
        try:
            if getattr(cfg, "cuda_ipc", True) and ordinal is not None:
                self._slots, handles, self.images = allocate(cameras, batches, ordinal)
                self.ipc_device = ordinal
            else:
                fd = os.memfd_create("ovrtx-camera-batch")
                self.images = shared_images(fd, cameras, create=True)
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("worker.py")),
                    str(child.fileno()),
                    str(fd),
                ],
                env=env,
                pass_fds=(child.fileno(),) if fd is None else (child.fileno(), fd),
            )
        finally:
            if fd is not None:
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
                tuple(geometry.local),
                geometry.bindings,
                handles,
                getattr(cfg, "path_splitting", True),
            )
        )
        self.key = (layout, cameras)
        self.product_count = len(batches)
        self.completed = 0
