"""Device selection, Torch/Ektro transfers and SE(3) math for LambdaSim."""
from __future__ import annotations

from typing import Any


# Importing roboevolve.utils loads Torch. Registry discovery must stay SDK-free.
def default_device() -> str:
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def normalize_device(device: Any | None) -> str:
    name = str(device or default_device())
    return f"{name}:0" if name in ("cuda", "vulkan", "musa") else name


def synchronize_device(device: Any) -> None:
    import torch
    dev = torch.device(torch_device(normalize_device(device)))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "musa":
        torch.musa.synchronize(dev)


def torch_device(device: str) -> str:
    """Torch uses the corresponding CUDA device on NVIDIA."""
    platform, _, ordinal = device.partition(":")
    if platform == "vulkan":
        return f"cuda:{ordinal or '0'}"
    return device


def supports_graph_capture(device: Any) -> bool:
    """Return whether the target Ektro device supports graph capture/replay."""
    canonical = normalize_device(device)
    if canonical.startswith("cpu"):
        return False
    import ektro as ek

    query = getattr(ek, "graph_capabilities", None)
    if query is not None:
        return bool(query(canonical).capture_replay)
    return not canonical.startswith("vulkan")


def solver_device(device: Any) -> str:
    """Use the matching Vulkan ordinal when Ektro has no CUDA runtime."""
    canonical = normalize_device(device)
    if not canonical.startswith("cuda:"):
        return canonical
    import ektro as ek

    devices = {str(d) for d in ek.get_devices()}
    vulkan = "vulkan:" + canonical.split(":", 1)[1]
    if canonical not in devices and vulkan in devices:
        return vulkan
    return canonical


def ektro_to_torch(array: Any, *, device=None):
    """Read a Vulkan snapshot through host storage, or borrow native shared storage."""
    import ektro as ek
    from ektro.ext.torch import to_torch

    if not array.is_contiguous:
        raise ValueError("Ektro -> Torch publication requires contiguous storage")
    ek.synchronize(array.device)
    if str(array.device).startswith("vulkan"):
        host = ek.clone(array, device="cpu")
        return to_torch(host).to(device or torch_device(str(array.device)))
    tensor = to_torch(array)
    tensor._roboevolve_native_owner = array
    return tensor


def write_back(array: Any, tensor: Any) -> None:
    """Commit edits to a staged array or finish writes to a native view."""
    if not str(array.device).startswith("vulkan"):
        synchronize_device(tensor.device)
        return
    import ektro as ek
    from ektro.ext.torch import from_torch

    host = from_torch(tensor.detach().contiguous().cpu(), dtype=array.dtype)
    ek.copy(array, host)
    ek.synchronize(array.device)


def torch_to_ektro(tensor: Any, *, dtype=None, device=None):
    """Transfer to Vulkan or borrow a contiguous tensor on its native device."""
    from ektro.ext.torch import from_torch

    tensor = tensor.contiguous()
    if str(device).startswith("vulkan"):
        import ektro as ek

        host = from_torch(tensor.detach().cpu(), dtype=dtype)
        return ek.clone(host, device=device)
    synchronize_device(tensor.device)
    return from_torch(tensor, dtype=dtype, copy=False)


def pose_xyzw_to_matrix(poses):
    """Convert [..., 7] poses (px, py, pz, qx, qy, qz, qw) to [..., 4, 4] column-vector matrices."""
    import torch

    if poses.shape[-1] != 7:
        raise ValueError(f"Expected poses with last dim 7, got {tuple(poses.shape)}")
    p = poses[..., :3]
    q = poses[..., 3:]
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
    q = q / norm
    qx, qy, qz, qw = q.unbind(dim=-1)

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    batch = poses.shape[:-1]
    mat = torch.zeros((*batch, 4, 4), dtype=poses.dtype, device=poses.device)
    mat[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    mat[..., 0, 1] = 2.0 * (xy - wz)
    mat[..., 0, 2] = 2.0 * (xz + wy)
    mat[..., 1, 0] = 2.0 * (xy + wz)
    mat[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    mat[..., 1, 2] = 2.0 * (yz - wx)
    mat[..., 2, 0] = 2.0 * (xz - wy)
    mat[..., 2, 1] = 2.0 * (yz + wx)
    mat[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    mat[..., :3, 3] = p
    mat[..., 3, 3] = 1.0
    return mat


def matrix_to_pose_xyzw(matrices):
    """Convert [..., 4, 4] rigid column-vector matrices to [..., 7] (px, py, pz, qx, qy, qz, qw)."""
    import torch

    if matrices.shape[-2:] != (4, 4):
        raise ValueError(f"Expected [..., 4, 4] matrices, got {tuple(matrices.shape)}")
    rot = matrices[..., :3, :3]
    pos = matrices[..., :3, 3]

    m00, m01, m02 = rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2]
    m10, m11, m12 = rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2]
    m20, m21, m22 = rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2]

    # Shepperd's method for numerically stable rotation matrix -> xyzw quaternion.
    trace = m00 + m11 + m22
    t0 = 1.0 + trace
    t1 = 1.0 + m00 - m11 - m22
    t2 = 1.0 - m00 + m11 - m22
    t3 = 1.0 - m00 - m11 + m22

    q0 = torch.stack((m21 - m12, m02 - m20, m10 - m01, t0), dim=-1)
    q1 = torch.stack((t1, m01 + m10, m02 + m20, m21 - m12), dim=-1)
    q2 = torch.stack((m01 + m10, t2, m12 + m21, m02 - m20), dim=-1)
    q3 = torch.stack((m02 + m20, m12 + m21, t3, m10 - m01), dim=-1)

    c0 = (trace > 0.0).unsqueeze(-1)
    c1 = ((m00 >= m11) & (m00 >= m22)).unsqueeze(-1)
    c2 = (m11 >= m22).unsqueeze(-1)
    q = torch.where(c0, q0, torch.where(c1, q1, torch.where(c2, q2, q3)))
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat((pos, q), dim=-1)
