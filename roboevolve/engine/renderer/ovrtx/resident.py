"""Permanent environment ownership and fixed camera tiles for OVRTX."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .batch import groups


@dataclass(frozen=True)
class Shard:
    rows: tuple
    lenses: tuple
    products: tuple
    transforms: tuple


def partition(count, capacity, batch_size, cameras, mode, transform_rows):
    """Indices refer to the full camera-major and body arrays. Never pad with another row."""
    if count < 1 or capacity < 1 or not cameras or len(cameras) % count:
        raise ValueError("Resident rendering requires one camera path per environment per view")
    if len({c[0] for c in cameras}) != len(cameras):
        raise ValueError("Duplicate OVRTX camera prim path")
    width = batch_size or capacity
    result = []
    for start in range(0, count, capacity):
        end = min(count, start + capacity)
        rows = tuple(range(start, end))
        lenses, products = [], []
        for first in range(start, end, width):
            indices = [base + row for base in range(0, len(cameras), count)
                       for row in range(first, min(first + width, end))]
            for group in groups([cameras[i][1] for i in indices], mode):
                products.append([len(lenses) + i for i in group])
            lenses.extend(indices)
        result.append(Shard(rows, tuple(lenses), tuple(products), tuple(transform_rows.select(rows))))
    return tuple(result)


def export_shard(layer, rows, filename):
    """Deactivate unrelated clone roots only on a worker's private layer."""
    from pxr import Sdf

    if not isinstance(layer, Sdf.Layer):
        return layer.Export(filename)
    local = Sdf.Layer.CreateAnonymous()
    local.TransferContent(layer)
    parent = local.GetPrimAtPath("/World/envs")
    if parent:
        with Sdf.ChangeBlock():
            for name in parent.nameChildren.keys():
                row = name.removeprefix("env_")
                if name.startswith("env_") and row.isdecimal() and int(row) not in rows:
                    parent.nameChildren[name].active = False
    return local.Export(filename)


def worker_inputs(layer, directory, layout, cameras, geometry, shards):
    from .._isaaclab.geometry import includes_env

    for number, shard in enumerate(shards):
        scene = str(Path(directory) / f"resident-{number}.usdc")
        if not export_shard(layer, shard.rows, scene):
            raise RuntimeError(f"Failed to export OVRTX scene {scene}")
        rows = set(shard.rows)
        remap = {original: local for local, original in enumerate(shard.transforms)}
        streams = SimpleNamespace(
            fixed=tuple(p for p in geometry.fixed if includes_env(p, rows)),
            surfaces=tuple(p for p in geometry.surfaces if includes_env(p, rows)),
            local=tuple(p for p in geometry.local if includes_env(p, rows)),
            bindings=[(p, remap[i], affine) for p, i, affine in geometry.bindings if includes_env(p, rows)],
        )
        yield (scene, tuple(layout[i] for i in shard.transforms), tuple(cameras[i] for i in shard.lenses),
               shard.products, streams)


def selected_rows(rows, count, capacity):
    if not rows or len(set(rows)) != len(rows) or any(i < 0 or i >= count for i in rows):
        raise ValueError("Expected nonempty unique resident environment rows in range")
    return tuple(i for group in sorted({i // capacity for i in rows})
                 for i in range(group * capacity, min(count, (group + 1) * capacity)))


class ResidentCameras:
    """Cache structural information only. Camera mounts and body poses remain live."""

    def __init__(self):
        self.optics = {}
        self.mounts = {}
        self.transform_ids = None
        self.layout = None
        self.indices = {}

    def bind(self, frame, object_paths):
        ids = frame.layout.transform_ids
        if self.transform_ids != ids:
            self.transform_ids = tuple(ids)
            self.layout = tuple(object_paths.get(k, k) for k in ids)
            self.indices = {k: i for i, k in enumerate(ids)}
            self.mounts.clear()
        return self.layout

    def descriptors(self, camera):
        import torch

        cfg = camera.cfg
        paths = tuple(camera.camera_paths)
        optics = (paths, cfg.width, cfg.height, tuple(cfg.data_types))
        # SDK edits can bypass Tensor._version. Compare the actual calibration.
        intrinsics = cfg.intrinsic_matrices.detach().reshape(-1, 9).cpu()
        if len(intrinsics) != len(paths):
            raise ValueError("Mismatched resident OVRTX camera rows")
        old = self.optics.get(paths[0])
        if old is None or old[0] != optics or not torch.equal(old[1], intrinsics):
            descriptors = tuple((path, (cfg.width, cfg.height, tuple(round(v, 4) for v in matrix)),
                                 tuple(cfg.data_types))
                                for path, matrix in zip(paths, intrinsics.tolist(), strict=True))
            self.optics[paths[0]] = optics, intrinsics.clone(), descriptors
        return self.optics[paths[0]][2]

    def poses(self, camera, frame, active):
        import torch

        mount = camera.cfg.mount
        ids = mount.object_ids
        if len(active) != len(ids):
            return mount.world_transforms(frame, env_ids=active)
        if None in ids:
            return mount.world_transforms(frame)
        key = camera.camera_paths[0]
        cached = self.mounts.get(key)
        if cached is None or cached[0] != ids or cached[1].device != frame.transforms.device:
            rows = torch.tensor([self.indices[k] for k in ids], device=frame.transforms.device)
            self.mounts[key] = tuple(ids), rows
        return frame.transforms.index_select(0, self.mounts[key][1]) @ mount.local_transforms
