"""Publication of canonical scene arrays, independent of all native SDKs."""
from __future__ import annotations

from ..contracts import Ready, SceneFrame, SceneLayout

_UNSET = object()


class PublishedSceneData:
    def __init__(self, *, layout: SceneLayout, transforms, geometry=None, owner, ready=None):
        self._frame = SceneFrame(layout, transforms, geometry or {}, 0, 0, owner, ready or Ready())

    def read(self) -> SceneFrame:
        return self._frame

    def publish(self, *, transforms=_UNSET, geometry=_UNSET, owner=_UNSET, ready=None) -> None:
        """Publish completed writes, including in-place writes to the same arrays.

        Topology changes need a new source and an explicit fabric/renderer rebind.
        Validation completes before replacing the current frame.
        """
        old = self._frame
        self._frame = SceneFrame(
            old.layout,
            old.transforms if transforms is _UNSET else transforms,
            old.geometry if geometry is _UNSET else geometry,
            old.transform_revision + (transforms is not _UNSET),
            old.geometry_revision + (geometry is not _UNSET),
            old.owner if owner is _UNSET else owner,
            ready or Ready(),
        )
