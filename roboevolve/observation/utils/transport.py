"""Observation request/response contracts and transport adapters.

The observation manager owns routing and aggregation.  Endpoints only move a
batch of explicit ``(world, key, env)`` requests to the process that owns the
native world.  Keeping this boundary small lets local worlds avoid Ray while
remote worlds use the same request contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

import torch
from roboevolve.observation.utils.compression import CompressedTensor


@dataclass(frozen=True)
class ObservationRequest:
    """One lazy field request for one world and an aligned env selection."""

    world_id: str
    key: str
    env_ids: tuple[int, ...]
    revision: int | None = None
    transfer: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ObservationResponse:
    """One owner response returned to the aggregating ObservationManager."""

    world_id: str
    key: str
    env_ids: tuple[int, ...]
    value: torch.Tensor | CompressedTensor
    estimated: bool = False
    provenance: Mapping[str, Any] = field(default_factory=dict)
    revision: int | None = None


class ObservationEndpoint(Protocol):
    """Transport endpoint capable of serving a batch of observation requests."""

    is_local: bool

    def available_keys(self, world_id: str) -> tuple[str, ...]: ...
    def read_observations(self, requests: Sequence[ObservationRequest]) -> Sequence[ObservationResponse]: ...


class RuntimeObservationEndpoint:
    """Direct endpoint for a Runtime in the same Python process."""

    is_local = True

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime

    def read_observations(self, requests: Sequence[ObservationRequest]) -> Sequence[ObservationResponse]:
        return self.runtime.read_observations(tuple(requests))

    def available_keys(self, world_id: str) -> tuple[str, ...]:
        return tuple(self.runtime.available_observation_keys(world_id))


class RayObservationEndpoint:
    """Ray adapter for a Runtime actor handle.

    Ray is deliberately isolated here.  The manager never imports Ray and can
    therefore keep the local fast path free of object-store calls.
    """

    is_local = False

    def __init__(self, actor: Any, *, ray_module: Any | None = None) -> None:
        self.actor = actor
        if ray_module is None:
            try:
                import ray
            except ImportError as exc:  # pragma: no cover - exercised by Ray environments
                raise RuntimeError("RayObservationEndpoint requires ray.") from exc
            ray_module = ray
        self.ray = ray_module

    def read_observations(self, requests: Sequence[ObservationRequest]) -> Sequence[ObservationResponse]:
        return tuple(self.ray.get(self.actor.read_observations.remote(tuple(requests))))

    def available_keys(self, world_id: str) -> tuple[str, ...]:
        return tuple(self.ray.get(self.actor.available_observation_keys.remote(world_id)))


__all__ = [
    "ObservationEndpoint",
    "ObservationRequest",
    "ObservationResponse",
    "RayObservationEndpoint",
    "RuntimeObservationEndpoint",
]
