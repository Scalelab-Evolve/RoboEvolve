"""Connect common publication interfaces; no backend selection or format conversion."""
from __future__ import annotations

from dataclasses import replace

from ..contracts import SceneDataConsumer, SceneDataSource, SceneFrame


class SceneDataBridge:
    def __init__(self, source: SceneDataSource | None = None, *, source_factory=None):
        if (source is None) == (source_factory is None):
            raise ValueError("Provide exactly one source or source_factory")
        self._source, self._source_factory = source, source_factory
        self._layout = None
        self._revisions = (-1, -1)
        self._published_revisions = (-1, -1)
        self._offsets = None
        self.generation = 0
        self._closed = False

    @property
    def source(self) -> SceneDataSource:
        if self._closed:
            raise RuntimeError("Scene data bridge is closed")
        if self._source is None:
            self._source = self._source_factory()
        return self._source

    def read(self) -> SceneFrame:
        frame = self.source.read()
        if self._layout is not None and self._layout != frame.layout:
            raise RuntimeError("Scene layout changed; rebind fabric and renderer resources")
        revisions = (frame.transform_revision, frame.geometry_revision)
        if any(now < previous for now, previous in zip(revisions, self._revisions)):
            raise RuntimeError("Publication revision moved backwards; rebind the replacement source")
        frame.ready.wait()
        if self._offsets is None:
            # A replacement source may restart its local counters. Keep the
            # bridge's publication monotonic so all consumers invalidate caches.
            self._offsets = tuple(max(previous + 1 - current, 0)
                                  for previous, current in zip(self._published_revisions, revisions))
        published = tuple(current + offset for current, offset in zip(revisions, self._offsets))
        self._layout, self._revisions = frame.layout, revisions
        self._published_revisions = published
        if published != revisions:
            frame = replace(frame, transform_revision=published[0], geometry_revision=published[1])
        return frame

    def connect(self, renderer: SceneDataConsumer) -> None:
        """Every renderer receives the same interface, regardless of physics type."""
        if self._closed:
            raise RuntimeError("Scene data bridge is closed")
        renderer.bind_scene_data(self)

    def rebind(self, source: SceneDataSource) -> None:
        """Replace a producer; changed layouts also require renderer resource rebinding."""
        if self._closed:
            raise RuntimeError("Scene data bridge is closed")
        if source is None:
            raise ValueError("A replacement source is required")
        self._source, self._source_factory = source, None
        self._layout, self._revisions = None, (-1, -1)
        self._offsets = None
        self.generation += 1

    def close(self) -> None:
        # Source arrays and renderer resources keep their original owners.
        self._source = self._source_factory = self._layout = None
        self.generation += 1
        self._closed = True
