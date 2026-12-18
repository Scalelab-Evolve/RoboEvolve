"""Export Isaac Lab's native publication into the common physics output contract."""
from __future__ import annotations

from ...contracts import SceneFrame, SceneLayout


class IsaacLabSceneData:
    def __init__(self, provider_factory, *, require_ready=lambda: None):
        self._factory = provider_factory
        self._require_ready = require_ready
        self._provider = self._matrices = None

    def read(self) -> SceneFrame:
        import torch
        import warp as wp
        from isaaclab.scene_data import SceneDataFormat

        self._require_ready()
        if self._provider is None:
            self._provider = self._factory()
            self._matrices = SceneDataFormat.Matrix44()
        provider = self._provider
        transform_paths = tuple(provider.backend.transform_paths)
        if transform_paths:
            provider.get_transforms(self._matrices)
            transforms = wp.to_torch(self._matrices.matrices)
        else:
            # Native SDP leaves its output buffer unallocated when there are no bodies.
            transforms = torch.empty((0, 4, 4), dtype=torch.float32)
        points = provider.get_geometry_points()
        geometry = {key: wp.to_torch(value) for key, value in points.items()}
        # The renderer receives ready arrays, independent of Warp's stream.
        devices = {tensor.device for tensor in (transforms, *geometry.values())}
        for device in devices:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        layout = SceneLayout(transform_paths,
                             tuple((key, value.shape[0]) for key, value in geometry.items()),
                             affine_transforms=False)
        return SceneFrame(layout, transforms, geometry, int(provider.backend.transforms_timestamp),
                          int(provider.backend.geometry_timestamp), owner=(self, self._matrices, points))
