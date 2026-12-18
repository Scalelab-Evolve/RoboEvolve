"""CUDA tensor descriptors for the private Gaussian service control socket.

Only descriptors cross the socket. The exporting process owns each allocation
until the importing worker has released it (or exited). PyTorch's CUDA IPC
rebuild routine handles allocator offsets and shared-allocation bookkeeping.
"""
import torch
from torch.multiprocessing.reductions import reduce_tensor, rebuild_cuda_tensor


def export_tensor(value):
    if not value.is_cuda or not value.is_contiguous() or value.requires_grad:
        raise ValueError('CUDA IPC buffers must be contiguous CUDA tensors without gradients')
    rebuild, args = reduce_tensor(value)
    if rebuild is not rebuild_cuda_tensor or len(args) != 15:
        raise RuntimeError('Unsupported PyTorch CUDA IPC descriptor ABI')
    return {'shape': tuple(args[1]), 'stride': tuple(args[2]), 'offset': args[3],
            'dtype': str(value.dtype).removeprefix('torch.'), 'storage': tuple(args[6:10]),
            'ipc': tuple(args[11:15])}


def import_tensor(desc, device):
    dtype = getattr(torch, desc['dtype'], None)
    if dtype not in (torch.uint8, torch.float32):
        raise ValueError('Unsupported Gaussian IPC dtype')
    storage_device, handle, size, offset = desc['storage']
    if storage_device != torch.device(device).index:
        raise ValueError('CUDA IPC requires matching visible device ordinals')
    return rebuild_cuda_tensor(torch.Tensor, desc['shape'], desc['stride'], desc['offset'],
                               torch.storage.TypedStorage, dtype, storage_device, handle, size, offset,
                               False, *desc['ipc'])


def device_identity(device):
    prop = torch.cuda.get_device_properties(device)
    return str(prop.uuid)
