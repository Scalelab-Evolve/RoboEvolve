"""Delegate captures to Isaac Lab BaseRenderer/RenderContext.

Camera sensors retain scheduling and pose updates. SimulationContext.render is
a different operation; it must not be called once per camera by this adapter.
"""
from __future__ import annotations

from ..._isaaclab.arrays import tensor_data
from ..backend import RendererBackend, RenderResult


class IsaacLabRenderer(RendererBackend):
    backend_id = "isaaclab"

    def __init__(self, *, native, context=None, owns_native: bool = False, object_paths=None, device=None):
        self.native = native
        self.context = context
        self.owns_native = owns_native
        self._phase = "created"
        self._owned_data = {}
        self._object_paths = object_paths
        self._device = device
        self._scene_input = None

    @classmethod
    def from_simulation(cls, sim, cfg, *, object_paths=None, **renderer_options):
        return cls(native=sim.get_or_create_backend(cfg), context=sim.render_context,
                   object_paths=object_paths, device=sim.device, **renderer_options)

    def bind_scene_data(self, source) -> None:
        self._require_ready()
        from .scene_data import IsaacLabSceneDataInput

        scene_input = IsaacLabSceneDataInput(source, object_paths=self._object_paths, device=self._device)
        self._bind_scene_input(scene_input)
        self._scene_input = scene_input

    def _bind_scene_input(self, scene_input) -> None:
        raise NotImplementedError("Select a concrete renderer to bind common scene data")

    def _capture_bound_scene(self, requests) -> None:
        raise NotImplementedError

    def _close_scene_input(self) -> None:
        self._scene_input = None

    def initialize(self):
        if self._phase == "ready":
            return self
        if self._phase != "created":
            raise RuntimeError("Renderer is closed")
        if self.context is not None:
            self.context.ensure_initialize()
        elif self.owns_native:
            self.native.initialize()
        # A borrowed standalone renderer must already have been initialized by its owner.
        self._phase = "ready"
        return self

    def _require_ready(self):
        if self._phase != "ready":
            raise RuntimeError("Renderer is not initialized or is closed")

    @property
    def supported_output_types(self):
        self._require_ready()
        return self.native.supported_output_types

    def prepare_stage(self, stage, num_envs: int) -> None:
        self._require_ready()
        if self.context is not None:
            self.context.ensure_prepare_stage(stage, num_envs)
        else:
            self.native.prepare_stage(stage, num_envs)

    def prepare_cameras(self, stage, spec) -> None:
        self._require_ready()
        self.native.prepare_cameras(stage, spec)

    def create_render_data(self, spec):
        self._require_ready()
        data = self.native.create_render_data(spec)
        self._owned_data[id(data)] = data
        self.register_camera(data)
        return data

    def register_camera(self, render_data) -> None:
        """Configure capture scheduling for owned or Scene-borrowed resources.

        Registration does not transfer ownership. Non-RTX backends already
        render only the resources passed to capture.
        """
        self._require_ready()

    def set_outputs(self, render_data, outputs) -> None:
        self._require_ready()
        self.native.set_outputs(render_data, outputs)

    def update_camera(self, *args, **kwargs) -> None:
        self._require_ready()
        self.native.update_camera(*args, **kwargs)

    def update_camera_intrinsics(self, *args, **kwargs) -> None:
        self._require_ready()
        self.native.update_camera_intrinsics(*args, **kwargs)

    def capture(self, requests, *, physics_step_count: int = 0) -> tuple[RenderResult, ...]:
        self._require_ready()
        requests = tuple(requests)
        if not requests:
            return ()
        if self._scene_input is None:
            raise RuntimeError("Bind common scene data before capture")
        if len({id(request.render_data) for request in requests}) != len(requests):
            raise ValueError("A camera render_data may appear only once per capture batch")
        for request in requests:
            self.native.prepare_capture(request.render_data, request.camera_data, request.frame)
        self._capture_bound_scene(requests)
        for request in requests:
            self.native.read_output(request.render_data, request.camera_data)
        return tuple(RenderResult(tensor_data(request.camera_data.output), tensor_data(request.camera_data.info))
                     for request in requests)

    def reset(self, requests, env_ids=None) -> None:
        self._require_ready()
        for request in requests:
            self.native.reset(request.render_data, env_ids)

    def cleanup(self, render_data) -> None:
        self._require_ready()
        if id(render_data) not in self._owned_data:
            raise ValueError("This adapter does not own the supplied camera resources")
        self.native.cleanup(render_data)
        del self._owned_data[id(render_data)]

    def close(self) -> None:
        if self._phase == "closed":
            return
        errors = []
        try:
            self._close_scene_input()
        except Exception as exc:
            errors.append(exc)
        for data in tuple(self._owned_data.values()):
            try:
                self.native.cleanup(data)
            except Exception as exc:
                errors.append(exc)
        if self.owns_native:
            try:
                self.native.close()
            except Exception as exc:
                errors.append(exc)
        self._owned_data.clear()
        self.native = self.context = None
        self._phase = "closed"
        if errors:
            raise ExceptionGroup("Renderer cleanup failed", errors)
