"""Camera declarations and capture scheduling independent of a native SDK."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from ..contracts import SceneFrame


@dataclass
class CameraMount:
    """Rigid mount per env; None denotes a fixed world-space camera.

    Local matrices use column vectors and OpenGL camera axes (-Z forward, +Y
    up). Object IDs refer to SceneFrame.layout, including articulated links.
    """

    object_ids: tuple[str | None, ...]
    local_transforms: torch.Tensor

    def world_transforms(self, frame: SceneFrame, *, env_ids=None) -> torch.Tensor:
        import torch

        frame.ready.wait()
        names, local = self.object_ids, self.local_transforms
        if env_ids is not None:
            names = tuple(names[i] for i in env_ids)
            local = local[list(env_ids)]
        if all(name is None for name in names):
            return local.clone() if env_ids is None else local
        indices = {name: index for index, name in enumerate(frame.layout.transform_ids)}
        if None not in names:
            parents = frame.transforms[[indices[name] for name in names]]
        else:
            identity = torch.eye(4, dtype=local.dtype, device=local.device)
            parents = torch.stack([identity if name is None else frame.transforms[indices[name]] for name in names])
        return parents @ local


@dataclass
class CameraDeclaration:
    """Pinhole optics and channels; arrays have one leading row per env."""

    width: int
    height: int
    data_types: list[str]
    intrinsic_matrices: torch.Tensor
    mount: CameraMount
    clipping_range: tuple[float, float]
    update_period: float = 0.
    colorize_semantic_segmentation: bool = False
    update_latest_camera_pose: bool = True


@dataclass
class CameraData:
    output: dict[str, torch.Tensor]
    pos_w: torch.Tensor
    quat_w_world: torch.Tensor
    intrinsic_matrices: torch.Tensor
    image_shape: tuple[int, int]
    info: Any


class CameraSensor(ABC):
    """Renderer-owned capture resources exposed through borrowed Tensor data.

    SensorManager selects due cameras, submits one batch per renderer and
    commits timestamps only after capture succeeds. Reading data never pumps
    a frontend or advances physics.
    """

    def __init__(self, cfg: CameraDeclaration, renderer):
        import torch

        self.cfg = cfg
        self.renderer = renderer
        self.num_instances = len(cfg.mount.object_ids)
        self._captured_at = torch.full((self.num_instances,), -torch.inf,
                                      dtype=torch.float64, device=cfg.intrinsic_matrices.device)

    def due(self, simulation_time: float, *, force: bool = False) -> torch.Tensor:
        import torch

        if force:
            return torch.ones_like(self._captured_at, dtype=torch.bool)
        return simulation_time - self._captured_at >= self.cfg.update_period - 1e-6

    def mark_captured(self, simulation_time: float, mask: torch.Tensor) -> None:
        self._captured_at[mask] = simulation_time

    def invalidate(self, env_ids=None) -> None:
        import torch

        if env_ids is None:
            self._captured_at.fill_(-torch.inf)
        else:
            indices = torch.as_tensor(env_ids, device=self._captured_at.device, dtype=torch.long)
            self._captured_at.index_fill_(0, indices, -torch.inf)

    @property
    @abstractmethod
    def data(self) -> CameraData: ...

    @property
    @abstractmethod
    def frame(self) -> torch.Tensor: ...

    @abstractmethod
    def prepare_capture(self, mask: torch.Tensor, scene_frame: SceneFrame): ...

    @abstractmethod
    def finish_capture(self, result) -> None: ...

    @abstractmethod
    def set_world_poses_from_view(self, eyes, targets, *, env_ids) -> None: ...

    @abstractmethod
    def set_intrinsic_matrices(self, matrices, *, env_ids) -> None: ...
