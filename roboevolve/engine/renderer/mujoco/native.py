"""Isaac Lab camera resource for classic MuJoCo offscreen rendering."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass

import mujoco as mj
import numpy as np
import torch
import warp as wp
from isaaclab.renderers.base_renderer import BaseRenderer
from isaaclab.renderers.output_contract import RenderBufferKind as Kind, RenderBufferSpec
from pxr import UsdGeom
from scipy.spatial.transform import Rotation

from .scene import VisualScene


@dataclass
class CameraProduct:
    width: int
    height: int
    clipping: tuple
    outputs: dict | None = None
    positions: torch.Tensor | None = None
    orientations: torch.Tensor | None = None
    intrinsics: torch.Tensor | None = None
    frames: np.ndarray | None = None
    published_frames: np.ndarray | None = None


def _projection(renderer, matrix, near, far):
    fx, fy = matrix[0, 0], matrix[1, 1]
    cx, cy = matrix[:2, 2]
    for camera in renderer.scene.camera:
        camera.frustum_near = near
        camera.frustum_far = far
        camera.frustum_width = near * renderer.width / (2 * fx)
        camera.frustum_center = near * (renderer.width / 2 - cx) / fx
        camera.frustum_top = near * cy / fy
        camera.frustum_bottom = near * (cy - renderer.height) / fy


def _background_depth(near, far):
    # Classic Renderer converts reverse-Z zero (no surface) with float32 projection coefficients.
    n, f = np.float32(near), np.float32(far)
    c = np.float32(.5) * ((f + n) / (f - n)) - np.float32(.5)
    return (n * f / (f - n)) / c if c else np.inf


class MuJoCoCameraRenderer(BaseRenderer):
    def __init__(self, cfg):
        self.stage = self.source = self.plan = None
        self.worker_count = getattr(cfg, 'workers', 4)
        self.usd_textures = getattr(cfg, 'usd_textures', False)
        if type(self.worker_count) is not int or self.worker_count < 1:
            raise ValueError("MuJoCo renderer workers must be a positive integer")
        self.pools = []
        self.worker_scenes = []
        self.scenes = {}
        self.rows = []
        self.generation = None

    def supported_output_types(self):
        return {Kind.RGB: RenderBufferSpec(3, wp.uint8), Kind.RGBA: RenderBufferSpec(4, wp.uint8),
                Kind.DEPTH: RenderBufferSpec(1, wp.float32),
                Kind.DISTANCE_TO_IMAGE_PLANE: RenderBufferSpec(1, wp.float32)}

    def prepare_stage(self, stage, num_envs):
        from isaaclab.sim import SimulationContext
        from isaaclab.cloner.clone_plan import DEFAULT_ENV_TEMPLATE

        self._clear_scenes()
        self.stage = stage
        self.plan = SimulationContext.instance().get_clone_plan()
        template = self.plan.env_template if self.plan else DEFAULT_ENV_TEMPLATE
        self.roots = [template.format(i) for i in range(num_envs)]
        self.prototypes = self.plan.topology.world_prototype_layout if self.plan else range(num_envs)

    def create_render_data(self, spec):
        if not spec.camera_prim_paths:
            raise ValueError("MuJoCo cameras require a declared perspective camera")
        cameras = [UsdGeom.Camera(self.stage.GetPrimAtPath(p)) for p in spec.camera_prim_paths]
        for camera in cameras:
            prim = camera.GetPrim()
            model = prim.GetAttribute('omni:lensdistortion:model').Get()
            projection = prim.GetAttribute('cameraProjectionType').Get()
            if (camera.GetProjectionAttr().Get() != 'perspective' or projection not in (None, 'pinhole')
                    or model not in (None, '', 'opencvPinhole')):
                raise ValueError(f"MuJoCo requires a pinhole projection at {prim.GetPath()}")
            coefficients = ('k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'p1', 'p2', 's1', 's2', 's3', 's4')
            if model and any(prim.GetAttribute(f'omni:lensdistortion:{model}:{k}').Get() for k in coefficients):
                raise ValueError(f"MuJoCo does not support lens distortion at {prim.GetPath()}")
            near, far = camera.GetClippingRangeAttr().Get()
            if not (0 < near < far and np.isfinite(far)):
                raise ValueError(f"Invalid camera clipping range at {prim.GetPath()}: {(near, far)}")
        clipping = {str(cam.GetPath()): tuple(cam.GetClippingRangeAttr().Get()) for cam in cameras}
        # Resolve authored paths by logical environment, independently of USD traversal order.
        if len(clipping) == 1:
            clips = tuple(clipping.values()) * spec.num_instances
        else:
            by_env = {}
            by_prototype = {}
            for i, (root, prototype) in enumerate(zip(self.roots, self.prototypes, strict=True)):
                values = [value for path, value in clipping.items() if path.startswith(root + '/')]
                if len(values) > 1:
                    raise ValueError(f"Multiple cameras matched one sensor in {root}")
                if values:
                    by_env[i] = values[0]
                    by_prototype.setdefault(prototype, values[0])
            clips = tuple(by_env[i] if i in by_env else by_prototype[prototype]
                          for i, prototype in enumerate(self.prototypes))
        return CameraProduct(spec.cfg.width, spec.cfg.height, clips)

    def prepare_capture(self, product, camera_data, frame):
        product.frames = frame.torch.detach().cpu().numpy().copy()

    def reset(self, product, env_ids=None):
        if product is not None and product.published_frames is not None:
            if env_ids is None:
                product.published_frames = None
            elif isinstance(env_ids, slice):
                product.published_frames[env_ids] = -1
            else:
                if isinstance(env_ids, torch.Tensor):
                    env_ids = env_ids.cpu().numpy()
                product.published_frames[list(env_ids)] = -1

    def set_outputs(self, product, output_data):
        product.outputs = {name: value.torch for name, value in output_data.items()}

    def update_camera(self, product, positions, orientations, intrinsics):
        product.positions, product.orientations, product.intrinsics = positions.torch, orientations.torch, intrinsics.torch

    def update_camera_intrinsics(self, product, intrinsics, parameters):
        # Camera commits the validated calibration to its own buffer and passes it in update_camera.
        matrices = intrinsics.numpy()
        if not np.isfinite(matrices).all() or (matrices[:, (0, 1), (0, 1)] <= 0).any():
            raise ValueError("MuJoCo camera focal lengths must be finite and positive")
        if np.any(matrices[:, 0, 1] != 0) or np.any(matrices[:, 1, 0] != 0):
            raise ValueError("MuJoCo pinhole projection does not support skew")

    def bind_scene_data(self, source):
        self._clear_scenes()
        self.source = source

    def _build_rows(self, frame):
        if frame.layout.geometries:
            raise ValueError("MuJoCo cameras currently support rigid visuals only; the scene publishes deforming geometry")
        indices = {name: i for i, name in enumerate(frame.layout.transform_ids)}
        cache = UsdGeom.XformCache()
        representatives = {}
        for env, prototype in enumerate(self.prototypes):
            root = self.roots[env]
            representative = representatives.setdefault(prototype, root)
            if prototype not in self.scenes:
                self.scenes[prototype] = VisualScene(
                    self.stage, representative, self.roots, frame.layout, usd_textures=self.usd_textures)
            scene = self.scenes[prototype]
            body_ids, frame_ids = [], []
            anchor = None
            for i, name in enumerate(scene.links):
                if name == representative and name not in indices:
                    anchor = i
                    continue
                path = root + name[len(representative):] if name.startswith(representative + '/') else name
                body_ids.append(i)
                frame_ids.append(indices[path])
            origin = np.zeros(3)
            if anchor is not None:
                prim = self.stage.GetPrimAtPath(root)
                if prim:
                    origin = np.asarray(cache.GetLocalToWorldTransform(prim).ExtractTranslation())
                elif self.plan is not None and self.plan.positions is not None:
                    origin = self.plan.positions[env]
            self.rows.append((prototype, np.asarray(body_ids, dtype=int), np.asarray(frame_ids, dtype=int), anchor, origin))

        # GLFW requires main-thread context creation. EGL and OSMesa support a
        # persistent GL context per worker. Cameras share each worker's models.
        gl_module = getattr(getattr(mj, "GLContext", None), "__module__", "")
        count = min(self.worker_count, len(self.rows)) if gl_module in {"mujoco.egl", "mujoco.osmesa"} else 1
        for lane in range(count):
            models = {row[0]: self.scenes[row[0]] for row in self.rows[lane::count]}
            self.worker_scenes.append(models if lane == 0 else {
                key: scene.copy_for_worker() for key, scene in models.items()})
            if count > 1:
                self.pools.append(ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"mujoco-gl-{lane}"))

    def render_batch(self, products):
        if not products:
            return
        if self.source is None:
            raise RuntimeError("Bind the world's Fabric scene source before capturing a MuJoCo camera")
        generation = getattr(self.source, 'generation', 0)
        if self.generation != generation:
            self._clear_scenes()
            self.generation = generation
        frame = self.source.read()
        frame.ready.wait()
        if not self.rows:
            try:
                self._build_rows(frame)
            except BaseException:
                self._clear_scenes()
                raise
        matrices = frame.transforms.detach().cpu().numpy()
        rotations = matrices[:, :3, :3]
        if frame.layout.affine_transforms and (not np.allclose(
                rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1.e-5) or np.any(np.linalg.det(rotations) < 0)):
            raise ValueError("MuJoCo camera body updates require rigid transforms")
        quaternions = Rotation.from_matrix(rotations).as_quat(scalar_first=True) if len(rotations) else None
        for product in products:
            self._render_product(product, matrices, quaternions)

    def _render_product(self, product, matrices, quaternions):
        positions = product.positions.detach().cpu().numpy()
        orientations = Rotation.from_quat(product.orientations.detach().cpu().numpy())
        # OpenGL camera axes expressed in the framework's forward/left/up frame.
        gl_basis = Rotation.from_matrix([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])
        camera_quats = (orientations * gl_basis).as_quat(scalar_first=True)
        calibration = product.intrinsics.detach().cpu().numpy()
        shape = (len(self.rows), product.height, product.width)
        outputs = product.outputs
        color = np.empty((*shape, 3), dtype=np.uint8) if 'rgb' in outputs or 'rgba' in outputs else None
        depth_keys = outputs.keys() & {'depth', 'distance_to_image_plane'}
        depth = np.empty(shape, dtype=np.float32) if depth_keys else None
        due = (np.ones(len(self.rows), dtype=bool) if product.frames is None or product.published_frames is None
               else product.frames != product.published_frames)
        args = (product, due, matrices, quaternions, positions, camera_quats, calibration, color, depth)
        if self.pools:
            jobs = [pool.submit(self._render_rows, lane, *args) for lane, pool in enumerate(self.pools)]
            wait(jobs)
            for job in jobs:
                job.result()
        else:
            self._render_rows(0, *args)

        def publish(target, values):
            if due.all():
                target.copy_(torch.from_numpy(values))
            else:
                rows = torch.as_tensor(np.flatnonzero(due), device=target.device)
                target.index_copy_(0, rows, torch.from_numpy(values[due]).to(target.device))

        if color is not None:
            rgba = outputs.get('rgba')
            rgb = rgba[..., :3] if rgba is not None else outputs['rgb']
            publish(rgb, color)
            if rgba is not None:
                alpha = rgba[..., 3]
                if due.all():
                    alpha.fill_(255)
                else:
                    alpha.index_fill_(0, torch.as_tensor(np.flatnonzero(due), device=alpha.device), 255)
        for key in depth_keys:
            publish(outputs[key], depth[..., None])
        product.published_frames, product.frames = product.frames, None

    def _render_rows(self, lane, product, due, matrices, quaternions, positions, camera_quats,
                     calibration, color, depth):
        for i in range(lane, len(self.rows), max(1, len(self.pools))):
            if not due[i]:
                continue
            prototype, body_ids, frame_ids, anchor, origin = self.rows[i]
            scene = self.worker_scenes[lane][prototype]
            model, data = scene.model, scene.data
            if len(frame_ids):
                data.mocap_pos[body_ids] = matrices[frame_ids, :3, 3]
                data.mocap_quat[body_ids] = quaternions[frame_ids]
            if anchor is not None:
                data.mocap_pos[anchor] = origin
            model.cam_pos[0] = positions[i]
            model.cam_quat[0] = camera_quats[i]
            mj.mj_kinematics(model, data)
            mj.mj_camlight(model, data)
            renderer = scene.renderer(product.width, product.height)
            near, far = product.clipping[i]
            model.vis.map.znear = near / model.stat.extent
            model.vis.map.zfar = far / model.stat.extent
            renderer.update_scene(data, camera=0)
            _projection(renderer, calibration[i], near, far)
            if color is not None:
                renderer.disable_depth_rendering()
                renderer.render(out=color[i])
            if depth is not None:
                renderer.enable_depth_rendering()
                renderer.render(out=depth[i])
                background = _background_depth(model.vis.map.znear * model.stat.extent,
                                               model.vis.map.zfar * model.stat.extent)
                depth[i][depth[i] >= background] = np.inf

    def render(self, product):
        self.render_batch([product])

    def read_output(self, product, camera_data):
        pass  # render_batch writes the SDK-owned buffers synchronously.

    def update_transforms(self):
        pass  # render_batch reads one completed Fabric publication for all cameras.

    def update_geometries(self):
        pass  # Rigid visual topology is imported once per scene generation.

    def cleanup(self, product):
        if product is not None:
            product.outputs = product.positions = product.orientations = product.intrinsics = None

    def _clear_scenes(self):
        self.rows.clear()
        try:
            for pool, models in zip(self.pools, self.worker_scenes):
                for scene in models.values():
                    pool.submit(scene.close).result()
            if not self.pools:
                for scene in self.scenes.values():
                    scene.close()
        finally:
            for pool in self.pools:
                pool.shutdown()
            self.pools.clear()
            self.worker_scenes.clear()
            self.scenes.clear()

    def close(self):
        self._clear_scenes()
        self.stage = self.source = self.plan = None
