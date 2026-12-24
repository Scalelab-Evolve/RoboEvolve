"""CameraSensor implementation for LambdaSim + Ektro."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ...contracts import SceneFrame
from ...physics.lambdasim.ektro_utils import matrix_to_pose_xyzw, normalize_device
from ..backend import CameraCapture, RenderResult
from ..camera import CameraData, CameraDeclaration, CameraMount, CameraSensor


def lookat_to_opengl_matrix(eyes, targets, up=(0.0, 0.0, 1.0)):
    """Build [N, 4, 4] OpenGL camera-to-world matrices (-Z forward, +Y up, +X right)."""
    import torch

    eyes_t = torch.as_tensor(eyes, dtype=torch.float32)
    targets_t = torch.as_tensor(targets, dtype=torch.float32, device=eyes_t.device)
    if eyes_t.ndim == 1:
        eyes_t = eyes_t.unsqueeze(0)
    if targets_t.ndim == 1:
        targets_t = targets_t.unsqueeze(0)
    n = eyes_t.shape[0]
    up_t = torch.as_tensor(up, dtype=torch.float32, device=eyes_t.device)
    if up_t.ndim == 1:
        up_t = up_t.unsqueeze(0).expand(n, 3)

    forward = targets_t - eyes_t
    forward = forward / torch.linalg.vector_norm(forward, dim=-1, keepdim=True).clamp_min(1e-8)
    right = torch.linalg.cross(forward, up_t, dim=-1)
    right_norm = torch.linalg.vector_norm(right, dim=-1, keepdim=True)
    # Degenerate case: viewing direction nearly parallel to up vector.
    fallback_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=eyes_t.device).expand(n, 3)
    right = torch.where(right_norm < 1e-6, torch.linalg.cross(forward, fallback_up, dim=-1), right)
    right = right / torch.linalg.vector_norm(right, dim=-1, keepdim=True).clamp_min(1e-8)
    true_up = torch.linalg.cross(right, forward, dim=-1)
    true_up = true_up / torch.linalg.vector_norm(true_up, dim=-1, keepdim=True).clamp_min(1e-8)

    mat = torch.eye(4, dtype=torch.float32, device=eyes_t.device).unsqueeze(0).repeat(n, 1, 1)
    mat[:, :3, 0] = right
    mat[:, :3, 1] = true_up
    mat[:, :3, 2] = -forward  # OpenGL camera looks down -Z
    mat[:, :3, 3] = eyes_t
    return mat


def opengl_matrix_to_world_quat_xyzw(matrices):
    """Convert OpenGL (-Z fwd, +Y up) camera matrices to world-convention (+X fwd, +Y left, +Z up) xyzw quats."""
    import torch

    rot_gl = matrices[..., :3, :3]
    rot_world = torch.stack((-rot_gl[..., :, 2], -rot_gl[..., :, 0], rot_gl[..., :, 1]), dim=-1)
    tmp = torch.eye(4, dtype=matrices.dtype, device=matrices.device).expand(*matrices.shape[:-2], 4, 4).clone()
    tmp[..., :3, :3] = rot_world
    return matrix_to_pose_xyzw(tmp)[..., 3:]


def pinhole_intrinsics(num_envs: int, width: int, height: int, *, vfov_deg: float = 60.0, device: Any = "cpu"):
    """Construct standard pinhole [num_envs, 3, 3] intrinsic matrices from vertical FOV."""
    import torch

    fy = float(height) / (2.0 * math.tan(math.radians(float(vfov_deg)) * 0.5))
    fx = fy
    cx = float(width) * 0.5
    cy = float(height) * 0.5
    k = torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=normalize_device(device),
    )
    return k.unsqueeze(0).repeat(num_envs, 1, 1)


def make_camera_declaration(
    num_envs: int,
    width: int,
    height: int,
    *,
    data_types: tuple[str, ...] = ("rgb", "distance_to_image_plane"),
    vfov_deg: float = 60.0,
    intrinsic_matrices: Any | None = None,
    eyes: Any | None = None,
    targets: Any | None = None,
    up: Any = (0.0, 0.0, 1.0),
    mount_object_ids: tuple[str | None, ...] | None = None,
    local_transforms: Any | None = None,
    clipping_range: tuple[float, float] = (0.05, 100.0),
    update_period: float = 0.0,
    device: Any = "cpu",
) -> CameraDeclaration:
    """Ergonomic builder for a backend-neutral CameraDeclaration."""
    import torch

    dev = normalize_device(device)
    if intrinsic_matrices is None:
        intr = pinhole_intrinsics(num_envs, width, height, vfov_deg=vfov_deg, device=dev)
    else:
        intr = torch.as_tensor(intrinsic_matrices, dtype=torch.float32, device=dev)
        if intr.ndim == 2:
            intr = intr.unsqueeze(0).repeat(num_envs, 1, 1)

    if mount_object_ids is None:
        obj_ids: tuple[str | None, ...] = (None,) * num_envs
    else:
        obj_ids = tuple(mount_object_ids)
        if len(obj_ids) != num_envs:
            raise ValueError(f"Expected {num_envs} mount_object_ids, got {len(obj_ids)}")

    if local_transforms is not None:
        local = torch.as_tensor(local_transforms, dtype=torch.float32, device=dev)
        if local.ndim == 2:
            local = local.unsqueeze(0).repeat(num_envs, 1, 1)
    elif eyes is not None and targets is not None:
        local = lookat_to_opengl_matrix(eyes, targets, up=up).to(device=dev)
        if local.shape[0] == 1 and num_envs > 1:
            local = local.repeat(num_envs, 1, 1)
    else:
        local = lookat_to_opengl_matrix([0.0, -2.0, 1.0], [0.0, 0.0, 0.5], up=up).to(device=dev).repeat(num_envs, 1, 1)

    return CameraDeclaration(
        width=int(width),
        height=int(height),
        data_types=list(data_types),
        intrinsic_matrices=intr.contiguous(),
        mount=CameraMount(obj_ids, local.contiguous()),
        clipping_range=(float(clipping_range[0]), float(clipping_range[1])),
        update_period=float(update_period),
    )


@dataclass
class LambdaCameraRenderData:
    """Per-camera mutable capture state owned by LambdaSimCameraSensor."""

    camera_id: int
    declaration: CameraDeclaration
    device: str
    outputs: dict[str, Any] = field(default_factory=dict)
    world_transforms: Any = None
    active_mask: Any = None


class LambdaSimCameraSensor(CameraSensor):
    """CameraSensor backed by LambdaSimRenderer and Ektro."""

    def __init__(self, cfg: CameraDeclaration, renderer, *, device: Any | None = None):
        import torch

        dev = normalize_device(device if device is not None else cfg.intrinsic_matrices.device)
        # Ensure declaration tensors live on the sensor/renderer device.
        cfg.intrinsic_matrices = cfg.intrinsic_matrices.to(device=dev, dtype=torch.float32)
        cfg.mount.local_transforms = cfg.mount.local_transforms.to(device=dev, dtype=torch.float32)
        super().__init__(cfg, renderer)

        self.device = dev
        self._frame = torch.zeros((self.num_instances,), dtype=torch.int64, device=dev)
        self._pos_w = torch.zeros((self.num_instances, 3), dtype=torch.float32, device=dev)
        self._quat_w_world = torch.zeros((self.num_instances, 4), dtype=torch.float32, device=dev)
        self._quat_w_world[:, 3] = 1.0

        outputs = self._allocate_outputs()
        cam_id = renderer.register_camera_slot()
        self._render_data = LambdaCameraRenderData(
            camera_id=cam_id,
            declaration=cfg,
            device=dev,
            outputs=outputs,
            world_transforms=cfg.mount.local_transforms.clone(),
            active_mask=torch.ones((self.num_instances,), dtype=torch.bool, device=dev),
        )
        self._data = CameraData(
            output=outputs,
            pos_w=self._pos_w,
            quat_w_world=self._quat_w_world,
            intrinsic_matrices=cfg.intrinsic_matrices,
            image_shape=(cfg.height, cfg.width),
            info={},
        )

    def _allocate_outputs(self) -> dict[str, Any]:
        import torch

        n, h, w = self.num_instances, self.cfg.height, self.cfg.width
        out: dict[str, Any] = {}
        for dtype_name in self.cfg.data_types:
            if dtype_name == "rgb":
                out["rgb"] = torch.zeros((n, h, w, 3), dtype=torch.uint8, device=self.device)
            elif dtype_name in ("distance_to_image_plane", "depth"):
                out[dtype_name] = torch.full((n, h, w, 1), float("inf"), dtype=torch.float32, device=self.device)
            elif dtype_name == "semantic_segmentation":
                out[dtype_name] = torch.zeros((n, h, w, 2), dtype=torch.int32, device=self.device)
            else:
                raise ValueError(f"Unsupported LambdaSim camera data_type: {dtype_name!r}")
        return out

    @property
    def data(self) -> CameraData:
        return self._data

    @property
    def frame(self):
        return self._frame

    def prepare_capture(self, mask, scene_frame: SceneFrame, *, isolate_invalid_poses=False) -> CameraCapture:
        import torch

        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).reshape(self.num_instances)
        world_mats = self.cfg.mount.world_transforms(scene_frame).to(device=self.device, dtype=torch.float32)
        pos_w = world_mats[:, :3, 3]
        quat_w = opengl_matrix_to_world_quat_xyzw(world_mats)
        invalid_ids = ()
        if isolate_invalid_poses:
            norms = torch.linalg.vector_norm(quat_w, dim=-1)
            valid = torch.isfinite(world_mats).all(dim=-1).all(dim=-1)
            valid &= torch.isfinite(norms) & (norms > 1e-8)
            bad = mask_t & ~valid
            if bad.any():
                invalid_ids = tuple(bad.nonzero().flatten().tolist())
                mask_t = mask_t & valid
        if mask_t.any():
            self._pos_w[mask_t] = pos_w[mask_t]
            prev = self._quat_w_world[mask_t]
            same_hemi = (quat_w[mask_t] * prev).sum(dim=-1, keepdim=True) >= 0
            self._quat_w_world[mask_t] = torch.where(same_hemi, quat_w[mask_t], -quat_w[mask_t])
            self._frame[mask_t] += 1

        self._render_data.world_transforms = world_mats
        self._render_data.active_mask = mask_t
        return CameraCapture(self._render_data, self._data, self._frame, invalid_ids)

    def finish_capture(self, result: RenderResult) -> None:
        self._data = CameraData(
            output=dict(result.outputs),
            pos_w=self._pos_w,
            quat_w_world=self._quat_w_world,
            intrinsic_matrices=self.cfg.intrinsic_matrices,
            image_shape=(self.cfg.height, self.cfg.width),
            info=result.info,
        )

    def set_world_poses_from_view(self, eyes, targets, *, env_ids=None, up=(0.0, 0.0, 1.0)) -> None:
        import torch

        mats = lookat_to_opengl_matrix(eyes, targets, up=up).to(device=self.device, dtype=torch.float32)
        if env_ids is None:
            if mats.shape[0] == 1 and self.num_instances > 1:
                mats = mats.repeat(self.num_instances, 1, 1)
            self.cfg.mount.local_transforms.copy_(mats)
        else:
            idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
            if mats.shape[0] == 1 and idx.numel() > 1:
                mats = mats.repeat(idx.numel(), 1, 1)
            self.cfg.mount.local_transforms[idx] = mats
        self.invalidate(env_ids)

    def set_intrinsic_matrices(self, matrices, *, env_ids=None) -> None:
        import torch

        intr = torch.as_tensor(matrices, dtype=torch.float32, device=self.device)
        if intr.ndim == 2:
            intr = intr.unsqueeze(0)
        if env_ids is None:
            if intr.shape[0] == 1 and self.num_instances > 1:
                intr = intr.repeat(self.num_instances, 1, 1)
            self.cfg.intrinsic_matrices.copy_(intr)
        else:
            idx = torch.as_tensor(env_ids, dtype=torch.long, device=self.device).reshape(-1)
            if intr.shape[0] == 1 and idx.numel() > 1:
                intr = intr.repeat(idx.numel(), 1, 1)
            self.cfg.intrinsic_matrices[idx] = intr
        self.invalidate(env_ids)
