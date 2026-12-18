from __future__ import annotations

from typing import Any, Literal

import torch
from isaaclab.utils import math as math_utils
from isaaclab.utils.warp.proxy_array import ProxyArray


def quaternion_slerp(start, end, fraction):
    """Shortest-arc xyzw interpolation with broadcast batch dimensions.

    Inputs are unit quaternion tensors ending in 4; fraction broadcasts with
    their leading dimensions and has a trailing singleton component dimension.
    """
    dot = (start*end).sum(-1, keepdim=True)
    end = torch.where(dot < 0., -end, end)
    angle = dot.abs().clamp(max=1.).acos()
    quat = (torch.sin((1-fraction)*angle)*start + torch.sin(fraction*angle)*end) / angle.sin().clamp_min(1e-8)
    quat = torch.where(angle < 1e-6, start, quat)
    return quat / quat.norm(dim=-1, keepdim=True)


class Pose:
    """Batched poses (..., 7) in [x, y, z, qx, qy, qz, qw] order.

    Single poses become (1, 7). Tensor/ProxyArray inputs retain device and
    floating dtype; device selects the device for other inputs. Positions use
    meters and XYZ extrinsic Euler angles use radians.
    """

    def __init__(self, value: ProxyArray | Any, device="cuda:0") -> None:
        if isinstance(value, ProxyArray):
            value = value.torch
        data = value if isinstance(value, torch.Tensor) else torch.as_tensor(value, device=device)
        if data.ndim == 0 or data.shape[-1] != 7:
            raise ValueError("Pose requires shape (..., 7).")
        if not data.is_floating_point():
            data = data.to(torch.get_default_dtype())
        if data.ndim == 1:
            data = data.unsqueeze(0)
        self._pose = torch.cat((data[..., :3], self._normalize(data[..., 3:])), dim=-1)

    @staticmethod
    def _normalize(q):
        norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
        if torch.any(~torch.isfinite(norm) | (norm <= 1e-8)):
            raise ValueError("Pose quaternion must be finite and nonzero.")
        return q / norm

    @classmethod
    def identity(cls, device="cuda:0") -> Pose:
        return cls([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], device=device)

    @classmethod
    def from_matrix(cls, value: Any) -> Pose:
        if isinstance(value, ProxyArray):
            value = value.torch
        value = torch.as_tensor(value)
        if value.ndim < 2 or value.shape[-2:] != (4, 4):
            raise ValueError("Transformation matrix requires shape (..., 4, 4).")
        if not value.is_floating_point():
            value = value.to(torch.get_default_dtype())
        q = math_utils.quat_from_matrix(value[..., :3, :3])
        return cls(torch.cat((value[..., :3, 3], q), dim=-1))

    @property
    def p(self):
        return self._pose[..., :3]

    @p.setter
    def p(self, value):
        p = self._vector(value, 3)
        self._pose = torch.cat((torch.broadcast_to(p, self.p.shape), self.q), dim=-1)

    @property
    def q(self):
        return self._pose[..., 3:]

    @q.setter
    def q(self, value):
        q = self._normalize(torch.broadcast_to(self._vector(value, 4), self.q.shape))
        self._pose = torch.cat((self.p, q), dim=-1)

    @property
    def R(self):
        """Rotation matrices shaped (..., 3, 3)."""
        return math_utils.matrix_from_quat(self.q)

    @property
    def euler(self):
        angles = math_utils.euler_xyz_from_quat(self.q.reshape(-1, 4))
        return torch.stack(angles, dim=-1).reshape(self.p.shape)

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=self._pose.dtype, device=self._pose.device)

    def _vector(self, value, size):
        value = self._tensor(value)
        if value.ndim == 0 or value.shape[-1] != size:
            raise ValueError(f"Expected shape (..., {size}).")
        return value

    @staticmethod
    def _mul(q1, q2):
        # Isaac Lab quat_mul requires equal shapes rather than broadcasting.
        return math_utils.quat_mul(*torch.broadcast_tensors(q1, q2))

    def _result(self, p, q, clone=True):
        shape = torch.broadcast_shapes(p.shape[:-1], q.shape[:-1])
        data = torch.cat((p.expand(*shape, 3), q.expand(*shape, 4)), dim=-1)
        result = type(self)(data)
        if clone:
            return result
        self._pose = result._pose
        return self

    def __eq__(self, other):
        if not isinstance(other, Pose):
            return NotImplemented
        if self._pose.shape != other._pose.shape:
            return False
        return torch.allclose(self._pose, self._tensor(other._pose))

    def __getitem__(self, key):
        """Index the pose tensor; use (..., component) to index components."""
        return self._pose[key]

    def __setitem__(self, key, value):
        data = self._pose.clone()
        data[key] = self._tensor(value)
        self._pose = type(self)(data)._pose

    def __str__(self):
        return f"Pose(p={self.p}, q={self.q})"

    def __add__(self, other):
        """Add positions and postmultiply orientations (not SE(3) composition)."""
        other = self._tensor(other._pose if isinstance(other, Pose) else other)
        if other.ndim == 0 or other.shape[-1] not in (3, 7):
            raise ValueError("Offset requires shape (..., 3) or (..., 7).")
        q = self.q if other.shape[-1] == 3 else self._mul(self.q, self._normalize(other[..., 3:]))
        return self._result(self.p + other[..., :3], q)

    def tolist(self):
        return self._pose.tolist()

    def to_transformation_matrix(self):
        mat = torch.zeros((*self._pose.shape[:-1], 4, 4), dtype=self._pose.dtype, device=self._pose.device)
        mat[..., :3, :3] = self.R
        mat[..., :3, 3] = self.p
        mat[..., 3, 3] = 1
        return mat

    def clone(self):
        return type(self)(self._pose.clone())

    def totensor(self, *, dtype=None, device=None):
        """Return an owned tensor view for backend and recording boundaries."""
        result = self._pose.clone()
        if dtype is not None or device is not None:
            result = result.to(dtype=dtype or result.dtype, device=device or result.device)
        return result

    @staticmethod
    def create_noise(vec=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0), rng=None, *,
                     batch_size=1, device="cuda:0", dtype=torch.float32):
        """Sample independent poses; rng is an optional torch.Generator.

        Each axis is a symmetric extent or a (low, high) interval.
        """
        def sample(bounds):
            if len(bounds) != 3:
                raise ValueError("Noise requires three axis bounds.")
            intervals = []
            for axis in bounds:
                axis = torch.as_tensor(axis, device=device, dtype=dtype)
                if axis.ndim == 0:
                    intervals.append(torch.stack((-axis.abs(), axis.abs())))
                elif axis.shape == (2,):
                    intervals.append(axis)
                else:
                    raise ValueError("Each axis must be an extent or (low, high).")
            low, high = torch.stack(intervals).unbind(-1)
            if torch.any(high < low):
                raise ValueError("Noise upper bounds must be >= lower bounds.")
            return low + torch.rand((batch_size, 3), device=device, dtype=dtype, generator=rng) * (high - low)

        p, angles = sample(vec), sample(euler)
        q = math_utils.quat_from_euler_xyz(*angles.unbind(-1))
        return Pose(torch.cat((p, q), dim=-1))

    def add_bias(self, vec, coord: Literal["world", "local"] | Pose = "local", clone=True):
        vec = self._vector(vec, 3)
        if isinstance(coord, Pose):
            vec = math_utils.quat_apply(self._tensor(coord.q), vec)
        elif coord == "local":
            vec = math_utils.quat_apply(self.q, vec)
        elif coord != "world":
            raise ValueError("coord must be world, local or Pose.")
        return self._result(self.p + vec, self.q, clone)

    def add_rotation(self, euler, coord: Literal["world", "local"] | Pose = "local", clone=True):
        """Premultiply orientation; world/Pose also rotate position about that origin.

        For compatibility, local leaves position fixed and also premultiplies.
        """
        angles = self._vector(euler, 3)
        rotation = math_utils.quat_from_euler_xyz(*angles.unbind(-1))
        if isinstance(coord, Pose):
            relative = self.rebase(to_coord=coord)
            result = relative.add_rotation(angles, coord="world").rebase(from_coord=coord)
            return self._result(result.p, result.q, clone)
        if coord not in ("local", "world"):
            raise ValueError("coord must be world, local or Pose.")
        p = math_utils.quat_apply(rotation, self.p) if coord == "world" else self.p
        return self._result(p, self._mul(rotation, self.q), clone)

    def add_offset(self, other: Pose, coord: Literal["world", "local"] = "local", clone=True):
        """Add translation in coord and premultiply orientation by other.q."""
        p, q = self._tensor(other.p), self._tensor(other.q)
        if coord == "local":
            p = math_utils.quat_apply(self.q, p)
        elif coord != "world":
            raise ValueError("coord must be world or local.")
        return self._result(self.p + p, self._mul(q, self.q), clone)

    def inv(self):
        p, q = math_utils.subtract_frame_transforms(self.p, self.q)
        return self._result(p, q)

    def rebase(self, to_coord: Literal["world"] | Pose = "world",
               from_coord: Literal["world"] | Pose = "world", clone=True):
        """Convert this pose from from_coord to to_coord, broadcasting batches."""
        p, q = self.p, self.q
        if isinstance(from_coord, Pose):
            frame_q, q = torch.broadcast_tensors(self._tensor(from_coord.q), q)
            p, q = math_utils.combine_frame_transforms(self._tensor(from_coord.p), frame_q, p, q)
        elif from_coord != "world":
            raise ValueError("from_coord must be world or Pose.")
        if isinstance(to_coord, Pose):
            frame_q, q = torch.broadcast_tensors(self._tensor(to_coord.q), q)
            p, q = math_utils.subtract_frame_transforms(self._tensor(to_coord.p), frame_q, p, q)
        elif to_coord != "world":
            raise ValueError("to_coord must be world or Pose.")
        return self._result(p, q, clone)
