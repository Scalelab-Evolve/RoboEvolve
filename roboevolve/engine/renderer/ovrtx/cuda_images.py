"""Local OVRTX CUDA IPC. The Runtime owns the slots until its child exits."""


def visible_ordinal(gpu, visible):
    """Map the worker's host ID to the ordinal visible inside the Runtime."""
    if gpu is None:
        return 0
    if visible is None:
        return int(gpu) if gpu.isdecimal() else None
    ids = [name.strip() for name in visible.split(",")]
    return ids.index(gpu) if gpu in ids else None


def allocate(cameras, batches, ordinal):
    """Allocate one CUDA atlas per render variable. Tiles borrow this storage."""
    import torch
    import warp as wp
    from .batch import VARS, grid

    device = f"cuda:{ordinal}"
    slots, handles = {}, {}
    images = [{} for _ in cameras]
    # CUDA IPC requires dedicated allocations, not slices of the Warp pool.
    with wp.ScopedDevice(device), wp.ScopedMempool(device, False):
        for i, indices in enumerate(batches):
            w, h, _ = cameras[indices[0]][1]
            rows, cols = grid(len(indices))
            shape = (rows * h, cols * w, 4)
            sources = {VARS[key] for k in indices for key in cameras[k][2]}
            for source in sorted(sources):
                key = (f"/Render/P{i}", source)
                slot = slots[key] = wp.empty(shape, dtype=wp.uint8, device=device)
                handle = slot.ipc_handle()
                if not any(handle):
                    raise RuntimeError("Could not export CUDA image slot")
                handles[key] = (handle, shape)
                atlas = wp.to_torch(slot)
                if source != "LdrColor":
                    atlas = atlas.view(torch.float32)
                for n, k in enumerate(indices):
                    y, x = divmod(n, cols)
                    tile = atlas[y * h : (y + 1) * h, x * w : (x + 1) * w]
                    for channel in cameras[k][2]:
                        if VARS[channel] == source:
                            images[k][channel] = tile[..., :3] if channel == "rgb" else tile
    return slots, handles, images


def open_slots(handles):
    import warp as wp

    with wp.ScopedDevice("cuda:0"):
        slots = {key: wp.from_ipc_handle(handle, wp.uint8, shape, device="cuda:0")
                 for key, (handle, shape) in handles.items()}
        if any(not slot.ptr for slot in slots.values()):
            raise RuntimeError("Could not import CUDA image slot")
        return slots


def publish(outputs, slots):
    """Copy mapped products on-device before releasing the OVRTX frame."""
    import ovrtx
    import warp as wp
    from contextlib import ExitStack

    with ExitStack() as maps:
        arrays = []
        try:
            for (name, source), slot in slots.items():
                var = outputs[name].frames[-1].render_vars[name + "/" + source]
                mapped = maps.enter_context(var.map(device=ovrtx.Device.CUDA))
                mapped.wait()
                src = wp.from_dlpack(mapped)
                arrays.append(src)
                if not src.is_contiguous or src.size * wp.types.type_size_in_bytes(src.dtype) != slot.size:
                    raise ValueError(f"Unexpected OVRTX {source} layout {src.shape}, {src.dtype}")
                # Depth can be exposed as either four bytes or a float per pixel.
                raw = wp.array(ptr=src.ptr, shape=slot.shape, dtype=wp.uint8, device=src.device)
                wp.copy(slot, raw)
                del src
        finally:
            # The pipe acknowledgement transfers ownership to a different process.
            wp.synchronize_stream(wp.get_stream("cuda:0"))
            arrays.clear()
