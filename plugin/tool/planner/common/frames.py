"""TCP/EE conversion. tcp2ee is T_tcp_ee: T_ref_ee = T_ref_tcp @ tcp2ee."""
import torch
from roboevolve.utils.pose import Pose


def tcp2ee_matrix(arm, reference):
    if 'tcp2ee' not in arm:
        raise ValueError('Robot arm must explicitly configure tcp2ee (use identity for coincident frames)')
    matrix = torch.as_tensor(arm['tcp2ee'], device=reference.device, dtype=reference.dtype)
    identity = torch.eye(3, device=reference.device, dtype=reference.dtype)
    if (matrix.shape != (4, 4) or not torch.isfinite(matrix).all()
            or not torch.allclose(matrix[3], matrix.new_tensor([0, 0, 0, 1]), atol=1e-6, rtol=0)
            or not torch.allclose(matrix[:3, :3].T @ matrix[:3, :3], identity, atol=1e-5, rtol=0)
            # Avoid CUDA linalg's first-use lazy solver initialization.
            or not torch.allclose(torch.dot(matrix[:3, 0], torch.linalg.cross(matrix[:3, 1], matrix[:3, 2])),
                                  matrix.new_tensor(1.), atol=1e-5, rtol=0)):
        raise ValueError('tcp2ee must be a finite rigid homogeneous transform [4,4]')
    return matrix


def tcp_to_ee(pose, arm):
    value = pose if isinstance(pose, Pose) else Pose(pose)
    return Pose.from_matrix(value.to_transformation_matrix() @ tcp2ee_matrix(arm, value.p))


def ee_to_tcp(pose, arm):
    value = pose if isinstance(pose, Pose) else Pose(pose)
    ee_to_tcp_pose = Pose.from_matrix(tcp2ee_matrix(arm, value.p)).inv()
    return ee_to_tcp_pose.rebase(from_coord=value)
