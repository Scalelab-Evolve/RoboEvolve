from isaaclab.renderers.renderer_cfg import RendererCfg
from isaaclab.utils import configclass


@configclass
class MuJoCoRendererCfg(RendererCfg):
    class_type: str = "roboevolve.engine.renderer.mujoco.native:MuJoCoCameraRenderer"
    renderer_type: str = "mujoco"
    workers: int = 4
    usd_textures: bool = False
    cloning_contexts: tuple[type | str, ...] = ("isaaclab.cloner.usd:UsdReplicateContext",)
