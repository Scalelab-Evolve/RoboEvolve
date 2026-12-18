"""MuJoCo OpenGL cameras consuming the world's published scene state."""
from .._isaaclab.backend import IsaacLabRenderer


def configure_offscreen():
    """Select the Linux offscreen platform before MuJoCo initializes its GL bindings."""
    import os
    import sys
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")


class MuJoCoRenderer(IsaacLabRenderer):
    backend_id = "mujoco"

    @staticmethod
    def make_isaaclab_config(**options):
        configure_offscreen()
        from .config import MuJoCoRendererCfg
        return MuJoCoRendererCfg(**options)

    def bind_scene_data(self, source):
        self._require_ready()
        self.native.bind_scene_data(source)
        self._scene_input = source

    def _close_scene_input(self):
        if self._scene_input is not None and self.native.source is self._scene_input:
            self.native.bind_scene_data(None)
        super()._close_scene_input()

    def _capture_bound_scene(self, requests):
        self.native.render_batch([request.render_data for request in requests])
