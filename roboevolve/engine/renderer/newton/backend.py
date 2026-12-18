"""Newton Warp camera renderer; physics and rendering are separate selections."""
from .._isaaclab import IsaacLabRenderer


class NewtonRenderer(IsaacLabRenderer):
    backend_id = "newton"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._render_backend = self._render_sensor = self._mapping = None
        self._graphs = {}

    def _bind_scene_input(self, scene_input) -> None:
        import newton
        from isaaclab_newton.physics.newton_manager import NewtonBackend

        # A renderer must never assign body_q into the physics-owned State.
        # Finalize a separate render model/state from the already compiled scene.
        frame = scene_input.source.read()
        if frame.layout.transform_ids and frame.layout.affine_transforms:
            raise ValueError("Newton camera body poses require rigid matrices; publish affine surfaces as world points")
        backend = NewtonBackend(self.native.newton_cfg)
        try:
            mapping = scene_input.provider.create_mapping(list(backend.model.body_label))
            backend.geometry_offsets = {key: start for key, (start, _, _) in backend.deformable_ranges.items()}
            sensor = newton.sensors.SensorTiledCamera(
                backend.model, default_render_config=self.native.newton_sensor.default_render_config,
            )
            if self.native.cfg.create_default_light:
                sensor.utils.create_default_light(enable_shadows=self.native.cfg.enable_shadows)
        except BaseException:
            backend.close()
            raise
        self._close_scene_input()
        self._render_backend, self._render_sensor, self._mapping = backend, sensor, mapping
        self._graphs = {}

    def _capture_bound_scene(self, requests) -> None:
        native = self.native
        previous = (native.backend, native.newton_sensor, native._scene_data_provider, native._transform_mapping)
        graphs = [(request.render_data, request.render_data.graph) for request in requests]
        try:
            native.backend, native.newton_sensor = self._render_backend, self._render_sensor
            native._scene_data_provider, native._transform_mapping = self._scene_input.provider, self._mapping
            for data, _ in graphs:
                data.graph = self._graphs.get(id(data))
            native.render_batch([request.render_data for request in requests])
            for data, _ in graphs:
                self._graphs[id(data)] = data.graph
        finally:
            native.backend, native.newton_sensor, native._scene_data_provider, native._transform_mapping = previous
            for data, graph in graphs:
                data.graph = graph

    def _close_scene_input(self) -> None:
        self._graphs = {}
        backend = self._render_backend
        if backend is not None:
            backend.close()
        self._render_backend = self._render_sensor = self._mapping = None
        super()._close_scene_input()

    @staticmethod
    def make_isaaclab_config(**options):
        from isaaclab_newton.renderers import NewtonWarpRendererCfg
        return NewtonWarpRendererCfg(**options)
