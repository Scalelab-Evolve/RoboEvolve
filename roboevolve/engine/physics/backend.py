"""Instance-scoped physics lifecycle, independent of SDK imports and launchers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from copy import deepcopy
from math import isfinite
from typing import Any

from ..contracts import SceneDataSource


@dataclass(frozen=True)
class StepResult:
    physics_steps: int
    simulated_dt: float
    reports: tuple[Any, ...] = ()


class UnsupportedCapabilityError(RuntimeError):
    """An adapter cannot provide the requested simulation capability."""


class PhysicsBackend(ABC):
    """One control frame per step; adapters own the complete decimation loop.

    Constructors store bindings only. initialize() acquires resources or attaches
    to an already initialized SDK context. reset() is the explicit recovery
    boundary after a failed step; no adapter promises rollback of native writes.
    """

    backend_id = "abstract"
    capabilities: frozenset[str] = frozenset()

    def __init__(self, *, physics_dt: float, decimation: int = 1):
        if isinstance(physics_dt, bool) or not isfinite(physics_dt) or physics_dt <= 0:
            raise ValueError("physics_dt must be finite and positive")
        if type(decimation) is not int or decimation < 1:
            raise ValueError("decimation must be a positive integer")
        self.physics_dt = float(physics_dt)
        self.decimation = decimation
        self.phase = "created"
        self.revision = 0

    @classmethod
    def launch_config(cls, base_cfg):
        """Preserve the caller's tree while the SDK resolves its backend selection."""
        if base_cfg is not None:
            return deepcopy(base_cfg)
        from isaaclab.physics import PhysxAutoCfg
        return PhysxAutoCfg()

    def require(self, *capabilities: str) -> None:
        missing = set(capabilities).difference(self.capabilities)
        if missing:
            raise UnsupportedCapabilityError(f"{self.backend_id} does not provide {sorted(missing)}")

    def initialize(self) -> PhysicsBackend:
        if self.phase == "ready":
            return self
        if self.phase != "created":
            raise RuntimeError(f"Cannot initialize {self.backend_id} in phase {self.phase}")
        try:
            self._initialize()
        except BaseException:
            self.phase = "recovery_required"
            raise
        self.phase = "ready"
        return self

    def _require_ready(self) -> None:
        if self.phase != "ready":
            raise RuntimeError(f"{self.backend_id} is not ready (phase={self.phase})")

    def step(self, *, single: bool = False) -> StepResult:
        self._require_ready()
        try:
            result = self._step_single() if single and self.decimation != 1 else self._step()
        except BaseException:
            self.phase = "recovery_required"
            raise
        self.revision += 1
        return result

    def _step_single(self) -> StepResult:
        raise UnsupportedCapabilityError(f"{self.backend_id} cannot step with a different decimation")

    def forward(self) -> None:
        self._require_ready()
        try:
            self._forward()
        except BaseException:
            self.phase = "recovery_required"
            raise
        self.revision += 1

    def reset(self, env_ids=None, *, state=None):
        if self.phase not in ("ready", "recovery_required"):
            raise RuntimeError(f"Cannot reset {self.backend_id} in phase {self.phase}")
        try:
            result = self._reset(env_ids, state=state)
        except BaseException:
            self.phase = "recovery_required"
            raise
        self.phase = "ready"
        self.revision += 1
        return result

    @abstractmethod
    def get_state(self):
        """Return native state; its ownership follows the native SDK contract."""

    @abstractmethod
    def get_scene_data_source(self) -> SceneDataSource:
        """Return the common SceneDataSource; native formats remain internal."""

    def close(self) -> None:
        if self.phase == "closed":
            return
        try:
            self._close()
        finally:
            self.phase = "closed"

    @abstractmethod
    def _initialize(self) -> None: ...

    @abstractmethod
    def _step(self) -> StepResult: ...

    @abstractmethod
    def _forward(self) -> None: ...

    @abstractmethod
    def _reset(self, env_ids, *, state): ...

    @abstractmethod
    def _close(self) -> None: ...
