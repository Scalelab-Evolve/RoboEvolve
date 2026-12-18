"""IPC accepted state -> common scene arrays. All solver details stay in physics."""
from __future__ import annotations

from ...contracts import SceneFrame, SceneLayout
from .arrays import ektro_to_torch


class AlphacoreSceneData:
    """Publish full ABD matrices and world-space visual points.

    transform_ids follows aggregate ABD body order. deformable_ranges maps
    geometry IDs to (offset, count) in aggregate accepted x. affine_surfaces maps
    geometry IDs to AffineBodySet handles, each with its complete surface.
    An importer establishes these IDs; no renderer or USD API is used here.
    """

    def __init__(self, physics, *, transform_ids=(), deformable_ranges=None, affine_surfaces=None):
        import ektro as ek
        import torch
        self.physics = physics
        self._ids = tuple(transform_ids)
        self._ranges = dict(deformable_ranges or {})
        self._surfaces = dict(affine_surfaces or {})
        if set(self._ranges).intersection(self._surfaces):
            raise ValueError("A geometry ID cannot be published by two geometry domains")
        state = physics.state
        bodies = 0 if state.affine_q is None else state.affine_q.shape[0]
        if len(self._ids) != bodies:
            raise ValueError("transform_ids must match the aggregate ABD body count")
        vertices = 0 if state.deformable_positions is None else state.deformable_positions.shape[0]
        for path, (start, count) in self._ranges.items():
            if not path or type(start) is not int or type(count) is not int or min(start, count) < 0 or start + count > vertices:
                raise ValueError(f"Invalid IPC visual range for {path!r}")
        device = str(state.device)
        if device.split(":")[0] not in ("cpu", "cuda"):
            raise ValueError("This Ektro wheel exports Torch arrays on CPU/CUDA only")
        self._matrices = torch.eye(4, dtype=torch.float32, device=device).repeat(bodies, 1, 1)
        self._surface_points = {}
        for path, handle in self._surfaces.items():
            view = state.affine(handle)
            self._surface_points[path] = ek.zeros(view.surface_point_count, dtype=ek.vec3, device=device)
        counts = [(key, count) for key, (_, count) in self._ranges.items()]
        counts.extend((key, points.shape[0]) for key, points in self._surface_points.items())
        self._layout = SceneLayout(self._ids, tuple(counts), affine_transforms=True)
        self._key = None
        self._revision = 0
        self._frame = None

    def read(self) -> SceneFrame:
        import torch

        self.physics._require_ready()
        state = self.physics.state
        key = (state.revision, self.physics.revision)
        if self._key == key:
            return self._frame
        if state.affine_q is not None:
            q = ektro_to_torch(state.affine_q)
            self._matrices[:, :3, 3] = q[:, 0]
            self._matrices[:, :3, :3] = q[:, 1:]
            if self._matrices.device.type == "cuda":
                torch.cuda.synchronize(self._matrices.device)
        geometry = {}
        if self._ranges:
            points = ektro_to_torch(state.deformable_positions)
            geometry.update((name, points[start:start + count]) for name, (start, count) in self._ranges.items())
        for path, handle in self._surfaces.items():
            points = self._surface_points[path]
            state.affine(handle).write_surface_world_positions(points)
            geometry[path] = ektro_to_torch(points)
        self._key = key
        self._revision += 1
        self._frame = SceneFrame(self._layout, self._matrices, geometry,
                                 self._revision, self._revision, owner=self)
        return self._frame
