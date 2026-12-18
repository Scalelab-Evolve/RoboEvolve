"""Explicit driver boundary for a borrowed LambdaRenderer.

The delivered LambdaSim repository contains call sites, not path-tracer's SDK.
Buffer update, output normalization and temporal reset therefore remain explicit
callbacks supplied by the SDK integration, never inferred from NumPy shapes.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..backend import RendererBackend, RenderResult


@dataclass(frozen=True)
class LambdaCamera:
    index: int
    light_indices: tuple[int, ...] = ()
    config: object = None


class LambdaSimRenderer(RendererBackend):
    backend_id = "lambdasim"

    def __init__(self, *, native, scene, update_buffers, decode_output, reset_native):
        self.native = native
        self.scene = scene
        self.update_buffers = update_buffers
        self.decode_output = decode_output
        self.reset_native = reset_native
        self._phase = "created"
        self._source = None

    def bind_scene_data(self, source) -> None:
        self._require_ready()
        self._source = source

    def initialize(self):
        if self._phase == "closed":
            raise RuntimeError("Renderer is closed")
        for callback in (self.update_buffers, self.decode_output, self.reset_native):
            if not callable(callback):
                raise TypeError("LambdaSim buffer, output and reset bridges must be explicit callables")
        self._phase = "ready"
        return self

    def _require_ready(self):
        if self._phase != "ready":
            raise RuntimeError("Renderer is not initialized or is closed")

    def prepare_stage(self, stage, num_envs: int) -> None:
        self._require_ready()
        if stage is not self.scene:
            raise ValueError("Pass the compiled RenderScene used to construct LambdaRenderer")
        if len(stage.rigid_geoms) not in (0, num_envs) or len(stage.soft_geoms) not in (0, num_envs):
            raise ValueError("RenderScene geometry does not match the requested env count")

    def capture(self, requests, *, physics_step_count: int = 0) -> tuple[RenderResult, ...]:
        self._require_ready()
        requests = tuple(requests)
        if not requests:
            return ()
        if len({id(r.render_data) for r in requests}) != len(requests):
            raise ValueError("Duplicate Lambda camera request")
        if self._source is None:
            raise RuntimeError("Bind common scene data before LambdaSim capture")
        frame = self._source.read()
        frame.ready.wait()
        self.update_buffers(self.scene, frame)
        results = []
        for request in requests:
            camera = request.render_data
            if camera.config is not None:
                self.native.set_render_config(camera.config)
            self.native.update_scene(self.scene, camera.index, list(camera.light_indices))
            result = self.decode_output(self.native.render(), request)
            # Decoder must preserve this result before the next native render reuses buffers.
            results.append(result)
        return tuple(results)

    def reset(self, requests, env_ids=None) -> None:
        self._require_ready()
        self.reset_native(self.native, tuple(requests), env_ids)

    def close(self) -> None:
        # Borrowed SDK resources: their creator retains native teardown ownership.
        self.native = self.scene = None
        self._source = None
        self.update_buffers = self.decode_output = self.reset_native = None
        self._phase = "closed"
