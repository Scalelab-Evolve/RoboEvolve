"""Renderer packages, independently selected from physics."""
from ..registry import BackendRegistry
from .backend import CameraCapture, RenderResult, RendererBackend
from .camera import CameraData, CameraDeclaration, CameraMount, CameraSensor

renderer_backends = BackendRegistry("roboevolve.engine.renderer", {
    "ovrtx": "roboevolve.engine.renderer.ovrtx:OVRTXRenderer",
    "isaac_rtx": "roboevolve.engine.renderer.isaac_rtx:IsaacRTXRenderer",
    "mujoco": "roboevolve.engine.renderer.mujoco:MuJoCoRenderer",
    "newton": "roboevolve.engine.renderer.newton:NewtonRenderer",
    "lambdasim": "roboevolve.engine.renderer.lambdasim:LambdaSimRenderer",
})

__all__ = ["CameraData", "CameraDeclaration", "CameraMount", "CameraSensor", "CameraCapture", "RenderResult", "RendererBackend", "renderer_backends"]
