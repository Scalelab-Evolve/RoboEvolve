"""Lazy Isaac Lab bridge. Only the child imports NVIDIA OVRTX."""

from .._isaaclab import IsaacLabRenderer


class OVRTXRenderer(IsaacLabRenderer):
    backend_id = "ovrtx"

    @staticmethod
    def make_isaaclab_config(**options):
        from .native import Config

        return Config(**options)

    def _bind_scene_input(self, scene_input):
        if self.native.object_paths != scene_input.object_paths:
            self.native.close()
        self.native.source = scene_input.source
        self.native.object_paths = scene_input.object_paths

    def _capture_bound_scene(self, requests):
        self.native.render_batch([r.render_data for r in requests])

    def _close_scene_input(self):
        self.native.close()
        super()._close_scene_input()
