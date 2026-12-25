"""Isaac Sim RTX renderer selection; independent of the physics module."""
from .._isaaclab import IsaacLabRenderer


class IsaacRTXRenderer(IsaacLabRenderer):
    backend_id = "isaac_rtx"

    def __init__(self, *, keep_render_products_enabled: bool = True, **kwargs):
        super().__init__(**kwargs)
        if type(keep_render_products_enabled) is not bool:
            raise ValueError("keep_render_products_enabled must be a boolean")
        self._keep_render_products_enabled = keep_render_products_enabled
        self._sink = None
        self._capture_generation = 0
        self._warmed_products: set[int] = set()

    @staticmethod
    def _set_updates_enabled(render_data, enabled: bool) -> None:
        product = render_data.render_product
        texture = getattr(product, "hydra_texture", product)
        texture.set_updates_enabled(enabled)

    def register_camera(self, render_data) -> None:
        super().register_camera(render_data)
        if not self._keep_render_products_enabled:
            # Keep cameras idle during Kit updates outside an explicit capture.
            self._set_updates_enabled(render_data, False)

    def capture(self, requests, *, physics_step_count: int = 0):
        if self._keep_render_products_enabled:
            return super().capture(requests, physics_step_count=physics_step_count)

        self._require_ready()
        requests = tuple(requests)
        enabled = []
        try:
            for request in requests:
                enabled.append(request.render_data)
                self._set_updates_enabled(request.render_data, True)
            # One Kit update for the entire batch, including RGB/depth outputs.
            return super().capture(requests, physics_step_count=physics_step_count)
        finally:
            for data in enabled:
                self._set_updates_enabled(data, False)

    def _bind_scene_input(self, scene_input) -> None:
        from isaaclab.sim import SimulationContext
        from isaaclab_physx.renderers.fabric import FabricBackend, FabricBackendCfg

        # Own the destination binding: the simulation's cached FabricBackend is
        # already bound to another source and cannot be rebound safely.
        sim = SimulationContext.instance()
        sink = FabricBackend(FabricBackendCfg(stage=sim.stage, device=sim.device))
        try:
            sink.bind_transforms(scene_input.provider)
            # Binding seeds destinations from authored USD. Publish current state
            # before another frontend can observe those temporary initial poses.
            sink.update_transforms(scene_input.provider)
            sink.update_geometries(scene_input.provider, 0)
        except BaseException:
            sink.close()
            raise
        self._close_scene_input()
        self._sink, self._capture_generation = sink, 1

    def _capture_bound_scene(self, requests) -> None:
        import omni.kit.app
        from isaaclab.sim import SimulationContext
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import wait_for_stage_load

        provider = self._scene_input.provider
        self._sink.update_transforms(provider)
        self._sink.update_geometries(provider, self._capture_generation)
        self._capture_generation += 1
        # The upstream pump reads SimulationContext's physics provider again.
        # This endpoint instead pumps Kit directly after applying its own input.
        # No physics step or global provider replacement is involved.
        sim = SimulationContext.instance()
        setting = "/app/player/playSimulations"
        previous = sim.get_setting(setting)
        sim.set_setting(setting, False)
        products = {id(request.render_data) for request in requests}
        try:
            if products - self._warmed_products:
                # Newly enabled products need render-only frames even after USD assets load.
                wait_for_stage_load(10.0, settle_frames=4)
            omni.kit.app.get_app().update()
        finally:
            sim.set_setting(setting, previous)
        for request in requests:
            # Version-pinned SDK output conversion remains inside this renderer.
            self.native._read_annotator_output(request.render_data)
        self._warmed_products.update(products)

    def _close_scene_input(self) -> None:
        sink = self._sink
        if sink is not None:
            sink.close()
        self._sink = None
        self._warmed_products.clear()
        super()._close_scene_input()

    @staticmethod
    def make_isaaclab_config(**options):
        from isaaclab_physx.renderers import IsaacRtxRendererCfg
        return IsaacRtxRendererCfg(**options)
