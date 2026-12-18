"""Shared renderer-internal conversion of common frames to Isaac Lab SDP formats."""
from __future__ import annotations


class IsaacLabSceneDataInput:
    def __init__(self, source, *, object_paths=None, device=None):
        from isaaclab.scene_data import SceneDataFormat, SceneDataProvider

        self.source = source
        self.object_paths = dict(object_paths or {})
        self.device = device
        self._layout = self._key = self._frame = None
        self._transforms = SceneDataFormat.Matrix44()
        self._geometry = []
        self.transforms_timestamp = self.geometry_timestamp = 0
        self.provider = SceneDataProvider(self)

    def _refresh(self):
        import torch
        import warp as wp
        from isaaclab.scene_data import SceneDataFormat

        frame = self.source.read()
        frame.ready.wait()
        if self._layout is not None and self._layout != frame.layout:
            raise RuntimeError("Renderer layout changed; rebuild and bind its scene resources")
        key = (frame.transform_revision, frame.geometry_revision)
        if self._key == key:
            return
        wp.init()
        arrays = (frame.transforms, *frame.geometry.values())
        for tensor in arrays:
            if tensor.device.type not in ("cpu", "cuda"):
                raise ValueError("This renderer accepts CPU/CUDA arrays; device transfer must be explicit")
        # Upload/copy belongs to this consumer's configured device, not fabric.
        matrices = frame.transforms.to(self.device) if self.device is not None else frame.transforms
        geometry_arrays = {key: value.to(self.device) if self.device is not None else value
                           for key, value in frame.geometry.items()}
        for device in {tensor.device for tensor in (matrices, *geometry_arrays.values())}:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        transform_paths = tuple(self.object_paths.get(key, key) for key in frame.layout.transform_ids)
        geometry_paths = tuple(self.object_paths.get(key, key) for key, _ in frame.layout.geometries)
        if len(set(transform_paths)) != len(transform_paths) or len(set(geometry_paths)) != len(geometry_paths):
            raise ValueError("Scene IDs must map to distinct renderer destinations")
        if self._key is None or self._key[0] != key[0]:
            self._transforms.matrices = wp.from_torch(matrices.contiguous(), dtype=wp.mat44f)
            self.transforms_timestamp += 1
        if self._key is None or self._key[1] != key[1]:
            geometry = []
            for (name, count), path in zip(frame.layout.geometries, geometry_paths):
                data = SceneDataFormat.Points()
                data.points = wp.from_torch(geometry_arrays[name].contiguous(), dtype=wp.vec3f)
                geometry.append((data, {path: (0, count)}))
            self._geometry = geometry
            self.geometry_timestamp += 1
        self._layout, self._key, self._frame = frame.layout, key, frame
        self._paths = transform_paths

    @property
    def transform_paths(self):
        self._refresh()
        return list(self._paths)

    @property
    def transform_count(self):
        self._refresh()
        return len(self._paths)

    @property
    def native_transform_formats(self):
        from isaaclab.scene_data import SceneDataFormat
        return (SceneDataFormat.Matrix44,)

    @property
    def native_geometry_formats(self):
        from isaaclab.scene_data import SceneDataFormat
        return (SceneDataFormat.Points,)

    @property
    def transforms(self):
        self._refresh()
        return self._transforms

    def get_transforms(self, output_format):
        from isaaclab.scene_data import SceneDataFormat

        self._refresh()
        if self._paths and self._layout.affine_transforms and output_format not in (
            SceneDataFormat.Matrix44, SceneDataFormat.TransposedMatrix44d, SceneDataFormat.FabricMatrix44,
        ):
            raise ValueError("Renderer destination cannot represent full affine transforms without losing scale/shear")
        return self._transforms

    def get_geometry_batches(self, output_format=None):
        self._refresh()
        return list(self._geometry)
