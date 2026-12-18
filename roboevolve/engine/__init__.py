"""Physics, renderer and scene-data adapters. Importing this package loads no SDK."""
from .context import EngineContext
from .contracts import SceneDataSource, SceneDataConsumer, SceneFrame, SceneLayout
from .physics import PhysicsBackend, StepResult, UnsupportedCapabilityError, physics_backends
from .renderer import CameraCapture, RenderResult, RendererBackend, renderer_backends

__all__ = [
    "EngineContext", "PhysicsBackend", "StepResult", "UnsupportedCapabilityError", "physics_backends",
    "CameraCapture", "RenderResult", "RendererBackend", "renderer_backends",
    "SceneDataSource", "SceneDataConsumer", "SceneFrame", "SceneLayout",
]
