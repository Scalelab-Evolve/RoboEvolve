"""Version-pinned Isaac Lab camera binding; SDK handles stay in this module."""
from __future__ import annotations

import logging

import torch

from ..._isaaclab.arrays import tensor_data
from ..backend import CameraCapture
from ..camera import CameraData, CameraDeclaration, CameraMount, CameraSensor


class IsaacCameraSensor(CameraSensor):
    def __init__(self, native, renderer, source, *, camera_paths):
        self.native = native
        self.source = source
        self.camera_paths = tuple(camera_paths)
        cfg = native.cfg
        super().__init__(CameraDeclaration(
            width=cfg.width, height=cfg.height, data_types=list(cfg.data_types),
            intrinsic_matrices=native._data.intrinsic_matrices.torch,
            mount=self._read_mount(), clipping_range=tuple(native._sensor_prims[0].GetClippingRangeAttr().Get()),
            update_period=cfg.update_period,
            colorize_semantic_segmentation=cfg.colorize_semantic_segmentation,
            update_latest_camera_pose=cfg.update_latest_camera_pose,
        ), renderer)
        self._data = self._read_data()
        renderer.register_camera(native._render_data)

    def _read_mount(self, *, authored=True):
        from roboevolve.utils.pose import Pose

        frame = self.source.read()
        frame.ready.wait()

        paths = self.camera_paths
        transforms = set(frame.layout.transform_ids)

        def nearest_parent(path):
            while '/' in path:
                path = path.rsplit('/', 1)[0]
                if path in transforms:
                    return path
            return None

        objects = tuple(nearest_parent(path) for path in paths)
        offsets = {}
        if authored and any(objects):
            # The native camera view and the physics frame can describe different
            # poses during initialization. Use the authored link-to-lens transform
            # for mounted cameras, including any intermediate mounting brackets.
            from pxr import UsdGeom
            import numpy as np

            stage = self.native._sensor_prims[0].GetPrim().GetStage()
            cache = UsdGeom.XformCache()
            for row, (path, parent) in enumerate(zip(paths, objects, strict=True)):
                if parent is None:
                    continue
                camera = stage.GetPrimAtPath(path)
                link = stage.GetPrimAtPath(parent)
                if not camera or not link:
                    continue  # Logical clone without a corresponding USD prim.
                local, reset = cache.ComputeRelativeTransform(camera, link)
                if not reset:
                    offsets[row] = np.asarray(local).T
            if len(offsets) == len(paths):
                return CameraMount(objects, frame.transforms.new_tensor(np.stack(list(offsets.values()))))

        # Fixed world views, explicit overrides and logical clones without a
        # stage prim still need the live camera pose.
        positions, rotations = self.native._view.get_world_poses()
        world = Pose(torch.cat((positions.torch, rotations.torch), dim=-1)).to_transformation_matrix()
        identity = torch.eye(4, device=world.device, dtype=world.dtype).expand(len(paths), 4, 4)
        mount = CameraMount(objects, identity)
        mount.local_transforms = torch.linalg.solve(mount.world_transforms(frame), world)
        for row, offset in offsets.items():
            mount.local_transforms[row] = world.new_tensor(offset)
        return mount

    def _read_data(self):
        data = self.native._data
        return CameraData(tensor_data(data.output), data.pos_w.torch, data.quat_w_world.torch,
                          data.intrinsic_matrices.torch, data.image_shape, tensor_data(data.info))

    @property
    def data(self):
        return self._data

    @property
    def frame(self):
        return self.native.frame.torch

    def prepare_capture(self, mask, scene_frame, *, isolate_invalid_poses=False):
        from isaaclab.utils.math import quat_from_matrix
        from roboevolve.utils.pose import Pose

        native = self.native
        transforms = self.cfg.mount.world_transforms(scene_frame)
        data = native._data
        invalid_ids = ()
        if isolate_invalid_poses:
            positions = transforms[:, :3, 3]
            rotations = quat_from_matrix(transforms[:, :3, :3])
            norms = torch.linalg.vector_norm(rotations, dim=-1)
            invalid = mask & (~torch.isfinite(norms) | (norms <= 1e-8) | ~positions.isfinite().all(dim=-1))
            if invalid.any():
                invalid_ids = tuple(invalid.nonzero().flatten().tolist())
                mask = mask & ~invalid
                if not mask.any():
                    return CameraCapture(native._render_data, data, native.frame, invalid_ids)
            rotations = (rotations / norms.unsqueeze(-1))[mask]
        else:
            pose = Pose.from_matrix(transforms)
            positions, rotations = pose.p, pose.q[mask]
        return self._publish_pose(mask, positions, rotations, invalid_ids)

    def _publish_pose(self, mask, positions, rotations, invalid_ids):
        from isaaclab.utils.math import convert_camera_frame_orientation_convention

        native = self.native
        data = native._data
        data.pos_w.torch[mask] = positions[mask]
        orientation = convert_camera_frame_orientation_convention(rotations, origin='opengl', target='world')
        previous = data.quat_w_world.torch[mask]
        # Matrix conversion may choose -q. Retain the existing hemisphere so
        # equivalent rotations do not introduce observation discontinuities.
        same_hemisphere = (orientation * previous).sum(-1, keepdim=True) >= 0
        data.quat_w_world.torch[mask] = torch.where(same_hemisphere, orientation, -orientation)
        self.frame[mask] += 1
        self.renderer.update_camera(native._render_data, data.pos_w, data.quat_w_world, data.intrinsic_matrices)
        return CameraCapture(native._render_data, data, native.frame, invalid_ids)

    def finish_capture(self, result):
        # Scene.update advances the SDK clock. Mark its borrowed buffers current
        # without invoking Camera.data and triggering a second native capture.
        self.native._mark_buffers_updated()
        data = self.native._data
        self._data = CameraData(dict(result.outputs), data.pos_w.torch, data.quat_w_world.torch,
                                data.intrinsic_matrices.torch, data.image_shape, result.info)

    def set_world_poses_from_view(self, eyes, targets, *, env_ids):
        self.native.set_world_poses_from_view(eyes, targets, env_ids=env_ids)
        # An explicit view change overrides the authored mount only for these rows.
        updated = self._read_mount(authored=False)
        rows = list(env_ids)
        self.cfg.mount.local_transforms[rows] = updated.local_transforms[rows]
        self.invalidate(env_ids)

    def set_intrinsic_matrices(self, matrices, *, env_ids):
        self.native.set_intrinsic_matrices(matrices, env_ids=env_ids)
        self.invalidate(env_ids)


_LOG = logging.getLogger(__name__)


def _project_camera_rotations(matrices):
    """Polar rotation of finite, positively oriented near-similarities (OpenGL)."""
    from isaaclab.utils.math import quat_from_matrix

    # Remove uniform scale first. Double precision keeps very small and very
    # large finite float32 matrices representable during the rare recovery path.
    m = matrices.double()
    scale = m.square().sum(dim=(-1, -2), keepdim=True).div(3).sqrt()
    m = m / scale
    eye = torch.eye(3, device=m.device, dtype=m.dtype)
    gram = m.mT @ m
    # This bound also keeps the singular values in the convergence region of
    # the Newton polar iteration. Reflections and near-singular axes are excluded.
    a, b, c = m.unbind(-2)
    valid = ((gram - eye).abs().amax(dim=(-2, -1)) <= 0.1) & ((a * torch.linalg.cross(b, c)).sum(-1) > 0)
    m = torch.where(valid[:, None, None], m, eye)
    for _ in range(4):
        m = 0.5 * m @ (3 * eye - m.mT @ m)
    q = _unit_quaternions(quat_from_matrix(m.to(matrices.dtype)))
    return q.masked_fill(~valid[:, None], float('nan'))


def _unit_quaternions(q):
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    valid = norm.isfinite() & (norm > 1e-8)
    return (q / norm).masked_fill(~valid, float('nan'))


class CalibratedCameraSensor(IsaacCameraSensor):
    """Calibrate mounted cameras against the initial physics frame."""

    def _read_mount(self, env_ids=None):
        from roboevolve.utils.pose import Pose

        frame = self.source.read()
        frame.ready.wait()

        paths = self.camera_paths
        objects = tuple(max((name for name in frame.layout.transform_ids
                             if path.startswith(name + '/')), key=len, default=None) for path in paths)
        positions, rotations = self.native._view.get_world_poses()
        pose = torch.cat((positions.torch, _unit_quaternions(rotations.torch)), dim=-1)
        # The prim also provides an independent calibration at startup when its
        # native pose buffer or the first Fabric parent transform is malformed.
        for env in (~pose.isfinite().all(-1)).nonzero().flatten().tolist():
            from pxr import UsdGeom
            prim = self.native._sensor_prims[env].GetPrim()
            matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
            transform = pose.new_tensor(list(map(tuple, matrix))).T
            q = _project_camera_rotations(transform[None, :3, :3])[0]
            pose[env] = torch.cat((transform[:3, 3], q))
        if not pose.isfinite().all():
            raise ValueError("Camera calibration requires a finite initial world pose.")
        world = Pose(pose).to_transformation_matrix()
        identity = torch.eye(4, device=world.device, dtype=world.dtype).expand(len(paths), 4, 4)
        mount = CameraMount(objects, identity)
        local, info = torch.linalg.solve_ex(mount.world_transforms(frame), world)
        for env in ((info != 0) | ~local.isfinite().all(dim=(-2, -1))).nonzero().flatten().tolist():
            from pxr import UsdGeom
            prim = self.native._sensor_prims[env].GetPrim()
            parent = prim.GetStage().GetPrimAtPath(objects[env])
            relative, _ = UsdGeom.XformCache().ComputeRelativeTransform(prim, parent)
            local[env] = world.new_tensor(list(map(tuple, relative))).T
        mount.local_transforms = local
        if not hasattr(self, '_calibrated_pose'):
            self._calibrated_pose = pose.clone()
            self._previous_pose = pose.clone()
            self._pose_source = torch.zeros(len(pose), dtype=torch.long, device=pose.device)
        else:
            rows = slice(None) if env_ids is None else env_ids
            self._calibrated_pose[rows] = pose[rows]
        return mount

    def invalidate(self, env_ids=None):
        super().invalidate(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self._previous_pose[rows] = self._calibrated_pose[rows]
        self._pose_source[rows] = 0

    def prepare_capture(self, mask, scene_frame, *, isolate_invalid_poses=False):
        # Calibrated cameras recover invalid components before publishing every due row.
        transforms = self.cfg.mount.world_transforms(scene_frame)
        positions, rotations = self._capture_pose(transforms, mask)
        return self._publish_pose(mask, positions, rotations, ())

    def _capture_pose(self, transforms, mask):
        from isaaclab.utils.math import quat_from_matrix

        matrices = transforms[:, :3, :3]
        position = transforms[:, :3, 3].clone()
        rotation = _unit_quaternions(quat_from_matrix(matrices))
        eye = torch.eye(3, device=matrices.device, dtype=matrices.dtype)
        orth_error = (matrices.mT @ matrices - eye).abs().amax(dim=(-2, -1))
        a, b, c = matrices.unbind(-2)
        handedness = (a * torch.linalg.cross(b, c)).sum(-1)
        rigid = (orth_error <= 2e-5) & (handedness > 0) & rotation.isfinite().all(-1)
        repair = mask & ~rigid
        bad_pos = mask & ~position.isfinite().all(-1)
        if not (repair | bad_pos | (mask & (self._pose_source != 0))).any():
            self._previous_pose[mask, :3] = position[mask]
            self._previous_pose[mask, 3:] = rotation[mask]
            return position, rotation[mask]

        source = torch.zeros_like(self._pose_source)
        if repair.any():
            rotation[repair] = _project_camera_rotations(matrices[repair])
            source[repair] = 1

        bad_rot = mask & ~rotation.isfinite().all(-1)
        missing = bad_pos | bad_rot
        if missing.any():
            # Read the same camera prim, in the same OpenGL convention as its
            # mount. Replace only the missing components, independently per env.
            native_pos, native_rot = self.native._view.get_world_poses()
            native_pos = native_pos.torch
            native_rot = _unit_quaternions(native_rot.torch)
            hold_pos = bad_pos & ~native_pos.isfinite().all(-1)
            hold_rot = bad_rot & ~native_rot.isfinite().all(-1)
            position[bad_pos] = native_pos[bad_pos]
            rotation[bad_rot] = native_rot[bad_rot]
            position[hold_pos] = self._previous_pose[hold_pos, :3]
            rotation[hold_rot] = self._previous_pose[hold_rot, 3:]
            source[missing] = 2
            source[hold_pos | hold_rot] = 3

        changed = mask & (source != self._pose_source)
        if changed.any():
            labels = ('mount', 'projected', 'native', 'last_valid_or_calibration')
            for env in changed.nonzero().flatten().tolist():
                _LOG.warning('Camera pose source=%s env=%d path=%s frame=%d transform=%s',
                             labels[source[env].item()], env, self.camera_paths[env],
                             self.frame[env].item() + 1, transforms[env].tolist())
        self._pose_source[mask] = source[mask]
        self._previous_pose[mask, :3] = position[mask]
        self._previous_pose[mask, 3:] = rotation[mask]
        return position, rotation[mask]

    def set_world_poses_from_view(self, eyes, targets, *, env_ids):
        self.native.set_world_poses_from_view(eyes, targets, env_ids=env_ids)
        self.cfg.mount = self._read_mount(env_ids)
        self.invalidate(env_ids)
