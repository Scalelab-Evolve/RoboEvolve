"""Fixed OVRTX camera slots on a resident, world-local stage."""

import re
from dataclasses import dataclass


def worker_devices(cfg):
    """Explicit device IDs are host CUDA ordinals or UUIDs, one per child."""
    devices = getattr(cfg, "worker_gpus", ())
    if isinstance(devices, (str, bytes)) or not isinstance(devices, (tuple, list)):
        raise ValueError("worker_gpus must be a list of GPU IDs")
    if devices and not getattr(cfg, "resident_envs_per_worker", 0) and len(devices) != cfg.engines:
        raise ValueError("worker_gpus needs one GPU ID per OVRTX engine")
    for gpu in devices:
        if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", str(gpu)):
            raise ValueError(f"Invalid OVRTX worker GPU {gpu!r}")
    return tuple(map(str, devices)) or (None,) * cfg.engines


def worker_nodes(cfg):
    """One Ray reservation per engine. Ray owns the node-local GPU ordinals."""
    nodes = getattr(cfg, "worker_nodes", ())
    if isinstance(nodes, (str, bytes)) or not isinstance(nodes, (tuple, list)):
        raise ValueError("worker_nodes must be a list of Ray node addresses")
    if nodes:
        if getattr(cfg, "worker_gpus", ()):
            raise ValueError("worker_nodes and worker_gpus are mutually exclusive")
        if (not getattr(cfg, "resident_envs_per_worker", 0) and len(nodes) != cfg.engines) or any(not isinstance(n, str) or not n.strip() for n in nodes):
            raise ValueError("worker_nodes needs one Ray node address per OVRTX engine")
    return tuple(nodes)


@dataclass(frozen=True)
class CameraSlots:
    """Use the first rows as movable lenses. Preserve the actual environment's USD assets."""

    width: int
    cameras: tuple

    @classmethod
    def create(cls, cameras, capacity):
        width = min(capacity, len(cameras[0].camera_paths))
        slots = []
        for camera in cameras:
            cfg = camera.cfg
            matrices = cfg.intrinsic_matrices.detach().cpu().reshape(-1, 9)
            if len(matrices) != len(camera.camera_paths) or not (matrices == matrices[:1]).all():
                raise ValueError("OVRTX env_batch_size requires identical intrinsics across a sensor's rows")
            optics = (cfg.width, cfg.height, tuple(round(v, 4) for v in matrices[0].tolist()))
            for path in camera.camera_paths[:width]:
                slots.append((path, optics, tuple(cfg.data_types)))
        return cls(width, tuple(slots))

    def batches(self, matrices, rows):
        """Keep environments in stable slots even if the caller reorders rows."""
        positions = {row: i for i, row in enumerate(rows)}
        ordered = sorted(rows)
        for start in range(0, len(rows), self.width):
            ids = tuple(ordered[start:start + self.width])
            # RenderProducts have fixed shapes. A short final tile repeats the last
            # requested pose, never an unrequested environment.
            padded = ids + (ids[-1],) * (self.width - len(ids))
            poses = [matrix[positions[row]] for matrix in matrices for row in padded]
            yield ids, tuple(positions[row] for row in ids), poses
