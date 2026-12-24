"""Bind existing task declarations at the InteractiveScene import boundary."""
import weakref

from roboevolve.engine.physics._isaaclab.sensor import IsaacSensor
from roboevolve.engine.renderer._isaaclab.camera import CalibratedCameraSensor, IsaacCameraSensor
from roboevolve.engine.physics.newton.compat import patch_articulation_view


def bind_camera_path_resolver(cfg, resources):
    """Keep the native camera cfg copyable without copying or owning a World."""
    manager_ref = weakref.ref(resources)

    def camera_paths(stage, expression):
        manager = manager_ref()
        if manager is None or manager.stage is not stage:
            raise RuntimeError("Camera instance paths require the owning World stage.")
        return manager.instance_paths(expression)

    cfg.camera_prim_path_resolver = camera_paths


def snapshot_camera_views(scene):
    """Retain configured views across native reset without triggering capture."""
    from isaaclab.sensors import Camera
    from roboevolve.utils.indexing import as_tensor

    views = {}
    for name, camera in scene.sensors.items():
        if isinstance(camera, Camera):
            positions, rotations = camera.get_world_poses(convention="opengl")
            views[name] = (positions.clone(), rotations.clone(),
                           as_tensor(camera._data.intrinsic_matrices).clone())
    return views


def restore_camera_views(scene, views):
    for name, (positions, rotations, intrinsics) in views.items():
        camera = scene.sensors[name]
        camera.set_intrinsic_matrices(intrinsics)
        camera.set_world_poses(positions, rotations, convention="opengl")


def bind_sensor(native, *, world, sim, renderers):
    from isaaclab.sensors import Camera, SensorBase
    from roboevolve.engine.renderer import renderer_backends

    if isinstance(native, Camera):
        cfg = native.cfg.renderer_cfg
        key = id(sim.get_or_create_backend(cfg))
        if key not in renderers:
            backend_id = {'newton_warp': 'newton'}.get(cfg.renderer_type, cfg.renderer_type)
            options = {}
            if backend_id == "isaac_rtx":
                options["keep_render_products_enabled"] = world.cfg.render.get("keep_render_products_enabled", True)
            renderer = renderer_backends.resolve(backend_id).from_simulation(sim, cfg, **options).initialize()
            world.engine.connect_renderer(renderer)
            renderers[key] = renderer
        # This is the first point after RuntimeManager has started Kit.  Do
        # not import Newton at module import time: its USD bindings must not be
        # loaded before Isaac Sim's native libraries are initialized.
        patch_articulation_view()
        from isaaclab_newton.sim.views.newton_site_frame_view import NewtonSiteFrameView

        view = native._view
        # Logical clone destinations can exist without per-env USD prims.
        paths = view._site_prim_paths if isinstance(view, NewtonSiteFrameView) else view.prim_paths
        if getattr(native.cfg, "camera_prim_path_resolver", None) is not None:
            authored = world.layout_manager.instance_paths(native.cfg.prim_path)
            if authored:
                if tuple(paths) != authored:
                    raise ValueError(f"Camera view row order disagrees with its resource paths: {native.cfg.prim_path}")
                paths = authored
        camera = CalibratedCameraSensor if world.cfg.sensor_manager.relax_camera_rotation else IsaacCameraSensor
        return camera(native, renderers[key], world.engine.fabric, camera_paths=paths)
    if isinstance(native, SensorBase):
        return IsaacSensor(native, resources=getattr(world, "layout_manager", None))
    # Already-neutral sensors registered by plugins do not need an SDK adapter.
    return native
