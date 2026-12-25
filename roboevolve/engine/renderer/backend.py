"""Camera capture protocol, separate from simulation/visualizer pumping."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping

from ..contracts import SceneDataSource


@dataclass(frozen=True)
class CameraCapture:
    render_data: Any
    camera_data: Any
    frame: Any
    invalid_env_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class RenderResult:
    """Borrowed native outputs and their actual capture metadata (possibly delayed)."""
    outputs: Mapping[str, Any]
    info: Any


class RendererBackend(ABC):
    backend_id = "abstract"

    @abstractmethod
    def initialize(self): ...

    @abstractmethod
    def bind_scene_data(self, source: SceneDataSource) -> None:
        """Bind the common SceneDataSource; all native conversion is internal."""

    @abstractmethod
    def prepare_stage(self, stage, num_envs: int) -> None: ...

    @abstractmethod
    def capture(self, requests, *, physics_step_count: int = 0) -> tuple[RenderResult, ...]: ...

    @abstractmethod
    def reset(self, requests, env_ids=None) -> None: ...

    @abstractmethod
    def close(self) -> None: ...
