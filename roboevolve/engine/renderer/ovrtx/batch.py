"""Group cameras and configure OVRTX products without modifying calibration."""

import math

VARS = {
    "rgb": "LdrColor",
    "rgba": "LdrColor",
    "depth": "DistanceToImagePlaneSD",
    "distance_to_image_plane": "DistanceToImagePlaneSD",
    "distance_to_camera": "DistanceToCameraSD",
}


def grid(count):
    cols = math.ceil(math.sqrt(count))
    return (count + cols - 1) // cols, cols


def groups(keys, mode):
    if mode not in ("auto", "all", "separate"):
        raise ValueError("batch must be auto, all or separate")
    batches = {}
    for index, key in enumerate(keys):
        batches.setdefault(index if mode == "separate" else key, []).append(index)
    if mode == "all" and len(batches) > 1:
        raise ValueError(
            "One OVRTX product requires matching resolution, projection and intrinsics"
        )
    return list(batches.values())


def configure_product(prim, quality, extra_transmission_bounces=0, *, path_splitting=True):
    """Apply the same real-time profile in Runtime and standalone benchmarks."""
    from pxr import Sdf

    if type(extra_transmission_bounces) is not int or extra_transmission_bounces < 0:
        raise ValueError("extra_transmission_bounces must be a nonnegative integer")
    for api in [
        "OmniRtxSettingsCommonAPI_1",
        "OmniRtxSettingsRtAPI_1",
        "OmniRtxSettingsRtAdvancedAPI_1",
        "OmniRtxDebugSettingsAPI_1",
        "OmniRtxPostDebugSettingsAPI_1",
    ]:
        prim.AddAppliedSchema(api)
    for attr, ty, v in [
        ("rendermode", "Token", "Real-Time Path-Tracing"),
        ("rtpt:usePathSplitting", "Bool", path_splitting),
        ("post:dlss:execMode", "Token", "quality" if quality else "performance"),
        ("post:aa:op", "Token", "dlss"),
        # -1 targets all valid camera tiles. A new request ID triggers the reset.
        ("viewTile:renderHistoryReset:tileIndices", "FloatArray", [-1.0]),
        ("viewTile:renderHistoryReset:requestId", "Int", 0),
        ("rt:directLighting:samples", "UInt", 2 if quality else 1),
        ("rt:reflections:enabled", "Bool", quality),
        ("rt:refractions:enabled", "Bool", quality),
        ("rtpt:extraSpecularAndTransmissiveBounces", "UInt", extra_transmission_bounces if quality else 0),
    ]:
        prim.CreateAttribute(
            "omni:rtx:" + attr, getattr(Sdf.ValueTypeNames, ty), custom=False
        ).Set(v)
    prim.CreateAttribute(
        "omni:rtx:rt:ecoMode:enabled", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(False)


def render_products(renderer, products, ordinal, *, texture_changed):
    """Converge new display pixels without advancing sensor time or delivering extra frames."""
    if texture_changed:
        for _ in range(3):
            renderer.step(products, 0.0, ordinal=ordinal)
    return renderer.step(products, 1 / 30, ordinal=ordinal)


def shared_images(fd, cameras, *, create=False):
    """Map one CPU slot for synchronous captures, with RGB aliasing RGBA."""
    import mmap
    import os
    import numpy as np

    layouts = []
    size = 0
    for _, (width, height, _), keys in cameras:
        layout = {}
        for key in keys:
            if key == "rgb" and "rgba" in keys:
                continue
            channels = {"rgb": 3, "rgba": 4}.get(key, 1)
            dtype = np.dtype("uint8" if channels > 1 else "float32")
            size = (size + 63) // 64 * 64
            layout[key] = ((height, width, channels), dtype, size)
            size += width * height * channels * dtype.itemsize
        layouts.append(layout)
    if create:
        os.ftruncate(fd, size)
    with_fd = mmap.mmap(fd, size)
    images = []
    for layout, (_, _, keys) in zip(layouts, cameras, strict=True):
        buffers = {
            key: np.ndarray(shape, dtype, buffer=with_fd, offset=offset)
            for key, (shape, dtype, offset) in layout.items()
        }
        if "rgb" in keys and "rgba" in keys:
            buffers["rgb"] = buffers["rgba"][:, :, :3]
        images.append(buffers)
    return images


class TransformRows:
    """Index authored clone roots once. Bodies outside clones are shared."""

    def __init__(self, layout):
        self.rows = {}
        self.shared = []
        for i, path in enumerate(layout):
            _, marker, suffix = path.partition("/envs/env_")
            row = suffix.partition("/")[0]
            if marker and row.isdecimal():
                self.rows.setdefault(int(row), []).append(i)
            else:
                self.shared.append(i)

    def select(self, env_ids):
        selected = self.shared.copy()
        for row in env_ids:
            selected.extend(self.rows.get(row, ()))
        return selected


def selected_bindings(ids, selected, body_count, camera_count):
    """Map resident mesh bindings to a packed [selected bodies, all lenses] packet."""
    import numpy as np

    indices = np.full(body_count + camera_count, -1, dtype=np.int64)
    indices[selected] = np.arange(len(selected))
    indices[body_count:] = len(selected) + np.arange(camera_count)
    mapped = indices[ids]
    keep = np.flatnonzero(mapped >= 0)
    return keep, mapped[keep]
