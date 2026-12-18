"""Backend-neutral scene publication contracts; no simulator or renderer imports.

Arrays are borrowed float32 Torch tensors. Transforms are column-vector world
matrices (translation in [:3, 3]); points are world-space metres. Stable IDs are
opaque to fabric: only a renderer knows how they map to its scene objects.
Static mesh topology/materials/cameras are prepared separately by the scene
importer. A frame publishes dynamic values, never solver-native handles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


class Completion(Protocol):
    def wait(self) -> None:
        """Make producer writes available to the consumer; repeated waits are safe."""


@dataclass(frozen=True)
class Ready:
    """Publication whose producer has already completed its writes."""

    def wait(self) -> None:
        pass


@dataclass(frozen=True)
class SceneLayout:
    transform_ids: tuple[str, ...] = ()
    geometries: tuple[tuple[str, int], ...] = ()
    # False promises orthonormal rigid matrices; True permits scale and shear.
    affine_transforms: bool = True

    def __post_init__(self):
        object.__setattr__(self, "transform_ids", tuple(self.transform_ids))
        object.__setattr__(self, "geometries", tuple(tuple(item) for item in self.geometries))


@dataclass(frozen=True)
class SceneFrame:
    layout: SceneLayout
    transforms: Tensor
    geometry: Mapping[str, Tensor]
    transform_revision: int
    geometry_revision: int
    owner: Any = field(repr=False, compare=False)
    ready: Completion = field(default_factory=Ready, repr=False, compare=False)

    def __post_init__(self):
        geometry = dict(self.geometry)
        object.__setattr__(self, "geometry", MappingProxyType(geometry))


class SceneDataSource(Protocol):
    def read(self) -> SceneFrame:
        """Publish borrowed arrays; valid until the producer's next mutation.

        Writes and buffer swaps advance the corresponding revision. Consumers
        must wait on frame.ready; snapshot consumers acquire their own copies.
        """


class SceneDataConsumer(Protocol):
    def bind_scene_data(self, source: SceneDataSource) -> None:
        """Consume the common contract, without inspecting producer identity."""
