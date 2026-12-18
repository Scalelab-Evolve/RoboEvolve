"""Alphacore package's array export; never exposed through fabric's contract."""


def ektro_to_torch(array):
    """Borrow a contiguous Ektro CPU/CUDA array after producer synchronization."""
    import warp as wp

    if not array.is_contiguous:
        raise ValueError("Ektro/Torch state publication requires contiguous storage")
    # The delivered cp312 wheel crashes in make_dlpack_managed_tensor with the
    # configured Torch 2.11 runtime. Use the verified Warp pointer bridge instead.
    view = ektro_to_warp(array)
    tensor = wp.to_torch(view)
    tensor._roboevolve_native_owner = (array, view)
    return tensor


def torch_to_ektro(tensor, *, dtype=None):
    """Borrow storage without implicit dtype/layout/device migration."""
    import torch
    from ektro.ext.torch import from_torch

    if tensor.device.type == "cuda":
        torch.cuda.synchronize(tensor.device)
    elif tensor.device.type != "cpu":
        raise ValueError("This bridge has only been specified for CPU/CUDA tensors")
    return from_torch(tensor, dtype=dtype, copy=False)


def ektro_to_warp(array):
    """Borrow an Ektro array, retaining its owner through the Ektro Warp wrapper."""
    import ektro as ek
    import warp as wp
    from ektro.ext.warp import to_warp

    if str(array.device).split(":")[0] not in ("cpu", "cuda"):
        raise ValueError("NVIDIA Warp cannot borrow a MUSA device pointer")
    ek.synchronize(array.device)
    wp.init()
    return to_warp(array)
