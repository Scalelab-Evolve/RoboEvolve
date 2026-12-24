"""Version-pinned Isaac Lab camera binding; SDK handles stay in this module."""
from __future__ import annotations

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

    def prepare_capture(self, mask, scene_frame):
        from isaaclab.utils.math import convert_camera_frame_orientation_convention
        from roboevolve.utils.pose import Pose

        native = self.native
        pose = Pose.from_matrix(self.cfg.mount.world_transforms(scene_frame))
        data = native._data
        data.pos_w.torch[mask] = pose.p[mask]
        orientation = convert_camera_frame_orientation_convention(pose.q[mask], origin='opengl', target='world')
        previous = data.quat_w_world.torch[mask]
        # Matrix conversion may choose -q. Retain the existing hemisphere so
        # equivalent rotations do not introduce observation discontinuities.
        same_hemisphere = (orientation * previous).sum(-1, keepdim=True) >= 0
        data.quat_w_world.torch[mask] = torch.where(same_hemisphere, orientation, -orientation)
        self.frame[mask] += 1
        self.renderer.update_camera(native._render_data, data.pos_w, data.quat_w_world, data.intrinsic_matrices)
        return CameraCapture(native._render_data, data, native.frame)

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
