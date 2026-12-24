"""Collect owned camera batches from resident CUDA atlases before releasing their slots."""
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class CameraDelivery:
    names: tuple
    rows: tuple
    device: torch.device
    sharded: bool
    consume: Callable | None


def _groups(shard, images, requested, delivery, all_channels):
    """Map global lens ids to local tensors in the caller's camera and row order."""
    local = dict(zip(shard.lenses, images, strict=True))
    n = len(delivery.rows)
    positions = [j for j, lens in enumerate(requested[:n]) if lens in local]
    groups, aliases = {}, set()
    for i, name in enumerate(delivery.names):
        tiles = [local[requested[i * n + j]] for j in positions]
        keys = tiles[0] if all_channels else ("rgb",)
        for key in keys:
            if all_channels and key == "rgb" and "rgba" in tiles[0]:
                aliases.add(name)
                continue
            groups[name, key] = [tile[key] for tile in tiles]
    return positions, groups, aliases


def _outputs(tensors, all_channels, rgb_aliases):
    if not all_channels:
        return {name: value for (name, _), value in tensors.items()}
    result = {}
    for (name, channel), value in tensors.items():
        result.setdefault(name, {})[channel] = value
        if channel == "rgba" and name in rgb_aliases:
            result[name]["rgb"] = value[..., :3]
    return result


class ResidentTransfers:
    """One receiver per engine. Calls for a shared engine are serialized by Bridge."""

    def __init__(self, count):
        self.pool = ThreadPoolExecutor(max_workers=count, thread_name_prefix="ovrtx-copy")
        self.streams = {}
        self.staging = {}

    def close(self):
        self.pool.shutdown(wait=True)
        self.staging.clear()
        self.streams.clear()

    def _copy(self, receive, engine, positions, groups, output, device, allocated):
        receive(engine, recorded=True)
        src, dst = self.streams[engine]
        local = {}
        start = positions[0]
        source = engine.ipc_device
        peer = (output is not None and source != device.index
                and torch.cuda.can_device_access_peer(source, device.index))
        try:
            with torch.cuda.stream(dst), torch.cuda.stream(src):
                if allocated is not None:
                    dst.wait_stream(allocated)
                for key, tiles in groups.items():
                    if output is None:
                        local[key] = torch.stack(tiles)
                        continue
                    target = output[key].narrow(0, start, len(positions))
                    if source == device.index:
                        torch.stack(tiles, out=target)
                    elif peer:
                        target.copy_(torch.stack(tiles), non_blocking=True)
                    else:
                        # Reuse pinned staging on PCIe systems without peer access.
                        slot = (engine, key)
                        host = self.staging.get(slot)
                        if host is None or len(host) < len(tiles):
                            host = torch.empty_like(target, device="cpu", pin_memory=True)
                            self.staging[slot] = host
                        host = host[:len(tiles)]
                        host.copy_(torch.stack(tiles), non_blocking=True)
                        dst.wait_stream(src)
                        with torch.cuda.stream(dst):
                            target.copy_(host, non_blocking=True)
            return local
        finally:
            # The slot and host buffers may be reused immediately after this Future.
            src.synchronize()
            if dst is not src:
                dst.synchronize()

    def collect(self, received, requested, delivery, all_channels, receive):
        device = delivery.device
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        jobs, aliases = {}, set()
        output = None if delivery.sharded else {}
        try:
            for shard, engine in received:
                positions, groups, shared = _groups(shard, engine.images, requested, delivery, all_channels)
                aliases.update(shared)
                rows = tuple(delivery.rows[i] for i in positions)
                if engine not in self.streams:
                    src = torch.cuda.Stream(device=engine.ipc_device)
                    dst = src if engine.ipc_device == device.index else torch.cuda.Stream(device=device)
                    self.streams[engine] = src, dst
                if output is not None and not output:
                    for key, values in groups.items():
                        sample = values[0]
                        output[key] = torch.empty((len(delivery.rows), *sample.shape),
                                                  dtype=sample.dtype, device=device)
                stream = torch.cuda.current_stream(device) if output is not None else None
                jobs[rows] = self.pool.submit(self._copy, receive, engine, positions, groups,
                                              output, device, stream)
        finally:
            # A failed worker must not free other workers' borrowed slots early.
            wait(jobs.values())
        parts = {rows: job.result() for rows, job in jobs.items()}
        if delivery.sharded:
            result = {rows: _outputs(part, all_channels, aliases) for rows, part in parts.items()}
        else:
            result = _outputs(output, all_channels, aliases)
        return result if delivery.consume is None else delivery.consume(result)
