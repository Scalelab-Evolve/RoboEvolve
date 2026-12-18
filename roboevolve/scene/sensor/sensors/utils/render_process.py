"""Reference-counted singleton renderer processes, one per host process/config."""
from __future__ import annotations

import atexit
from dataclasses import replace
import os
from pathlib import Path
import threading

import torch

from roboevolve.runtime.service.service_manager import ServiceCfg, ServiceManager
from roboevolve.scene.sensor.sensors.utils.transport import RenderClient, CudaRenderClient
from roboevolve.scene.sensor.sensors.utils.renderer import group_requests, split_results

_lock = threading.RLock()
_shared = {}


class RendererProcess:
    """A camera's lease; releasing it never stops another camera's renderer."""

    @classmethod
    def acquire(cls, cfg):
        cfg = replace(cfg, python_executable=cfg.python)
        key = (os.getpid(), cfg)
        with _lock:
            if key not in _shared:
                manager = ServiceManager()
                path = manager.directory / "renderer.sock"
                log = manager.directory / "renderer.log"
                try:
                    manager.register(ServiceCfg(
                        name="camera_mix_3dgs", startup_timeout=cfg.timeout,
                        command=(cfg.python, "-u", str(Path(__file__).with_name("render_server.py")),
                                 "--socket", str(path), "--device", cfg.device,
                                 "--cache-size", str(cfg.max_cached_scenes), "--timeout", str(cfg.timeout)),
                        env={"PYTHONUTF8": "1", "PYTHONPATH": "", "PYTHONNOUSERSITE": "1", **dict(cfg.env)},
                        log_path=log,
                    ), (CudaRenderClient(path, cfg.timeout, cfg.max_cached_batches)
                        if cfg.transport == "cuda_ipc" else RenderClient(path, cfg.timeout)))
                except BaseException:
                    manager.close()
                    raise
                _shared[key] = [manager, 0]
            entry = _shared[key]
            entry[1] += 1
            result = cls()
            result._key, result._manager, result._closed = key, entry[0], False
            result.cfg = cfg
            return result

    def start(self):
        """Optional eager startup; ordinary capture starts the process lazily."""
        if self._closed:
            raise RuntimeError("Renderer lease is closed")
        return self._manager.ensure_running("camera_mix_3dgs")

    @property
    def status(self):
        return self._manager.status("camera_mix_3dgs")

    @property
    def batch_key(self):
        return self._key

    @property
    def stats(self):
        return self._manager.request("camera_mix_3dgs", "stats")

    @torch.inference_mode()
    def render(self, **payload):
        return self.render_many([payload])[0]

    @torch.inference_mode()
    def render_many(self, requests):
        if self._closed:
            raise RuntimeError("Renderer lease is closed")
        jobs, indices = group_requests(requests)
        if not jobs:
            return []
        if self.cfg.transport == 'cpu':
            wire = [{k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                     for k, v in job.items()} for job in jobs]
        else:
            wire = jobs
        result = self._manager.request("camera_mix_3dgs", "render_batch", jobs=wire)
        results = [{k: v.to(device=job['viewmats'].device) for k, v in row.items()}
                   for job, row in zip(jobs, result['results'], strict=True)]
        return split_results(results, indices)

    def close(self):
        with _lock:
            if self._closed:
                return
            entry = _shared[self._key]
            entry[1] -= 1
            self._closed = True
            if entry[1] == 0:
                del _shared[self._key]
                try:
                    if entry[0].status("camera_mix_3dgs")["running"]:
                        entry[0].request("camera_mix_3dgs", "release")
                finally:
                    entry[0].close()


@atexit.register
def _close_processes():
    with _lock:
        for (pid, _), (manager, _) in tuple(_shared.items()):
            if pid == os.getpid():
                manager.close()
        _shared.clear()
