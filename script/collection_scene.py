"""Apply collector-owned camera/background configuration before scene creation."""
from copy import deepcopy
import math
from roboevolve.configs import CONFIG_ROOT, read_config
from roboevolve.scene.sensor.sensors.camera import aperture_from_fov


def configure_collection_scene(task, world_cfg, *, sensor_config=None, background_config=None):
    if background_config is not None:
        from roboevolve.scene.background import read_background_config
        world_cfg.background = read_background_config(background_config)
    camera_options = deepcopy((sensor_config or {}).get("camera") or {})
    unknown = set(camera_options) - {"width", "height", "vertical_fov", "mix_3dgs", "third_view"}
    if unknown:
        raise ValueError(f"Unknown sensor.camera options: {sorted(unknown)}")
    for name in ("width", "height"):
        value = camera_options.get(name)
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"sensor.camera.{name} must be a positive integer")
    defaults = read_config(CONFIG_ROOT / "world/sensor/camera.yml")
    camera_width = camera_options.get("width", defaults["width"])
    camera_height = camera_options.get("height", defaults["height"])
    third_view = camera_options.get("third_view") or {}
    if set(third_view) - {"enabled", "eye", "target", "vertical_fov"}:
        raise ValueError("Unknown sensor.camera.third_view options")
    if type(third_view.get("enabled", False)) is not bool:
        raise ValueError("sensor.camera.third_view.enabled must be boolean")
    eye, target = third_view.get("eye", (-1.25, .7, 1.7)), third_view.get("target", (0., -.4, .85))
    fov = third_view.get("vertical_fov", 40.)
    if (any(len(v) != 3 or not all(math.isfinite(x) for x in v) for v in (eye, target))
            or tuple(eye[:2]) == tuple(target[:2]) or not 1 < fov < 179):
        raise ValueError("third_view requires finite distinct eye/target XY and vertical_fov in (1,179)")
    if "vertical_fov" in camera_options:
        task.cfg.robot["camera_settings"] = {
            key: camera_options[key] for key in ("width", "height", "vertical_fov")
        }
    builder = task.env_builder
    architecture = task.declare_architecture

    def declare_scene():
        architecture()
        background = world_cfg.background or {}
        use_3dgs = bool((background.get('3dgs') or {}).get('enabled', False))
        if hasattr(builder, "configure_collection_cameras"):
            builder.configure_collection_cameras(
                task=task, camera_options=camera_options, third_view=third_view,
                eye=eye, target=target, fov=fov, use_3dgs=use_3dgs,
            )
            return
        from isaaclab.sensors import CameraCfg
        if (third_view.get("enabled", False) and getattr(task, "allow_third_view", True)
                and any(isinstance(s.native_cfg, CameraCfg) for s in builder.sensor_cfgs)):
            from isaaclab.sim import PinholeCameraCfg
            from roboevolve.scene.sensor import SensorCfg
            from roboevolve.scene.sensor.sensors.camera import look_at_offset
            width = camera_width or defaults["width"]
            height = camera_height or defaults["height"]
            camera = CameraCfg(prim_path="{ENV_REGEX_NS}/third_view_camera", width=width, height=height,
                update_period=0., update_latest_camera_pose=True, data_types=["rgb", "depth"],
                spawn=PinholeCameraCfg(focal_length=24., clipping_range=(.01, 30.),
                    horizontal_aperture=aperture_from_fov(fov)*width/height),
                offset=look_at_offset(eye, target))
            existing = next((s for s in builder.sensor_cfgs if s.name == "third_view_camera"), None)
            if existing is None:
                task.create_sensor(SensorCfg("third_view_camera", requires_render=True, native_cfg=camera))
            else:
                # An explicit task overview uses the same collector calibration.
                existing.native_cfg.offset = camera.offset
                existing.native_cfg.spawn = camera.spawn
                existing.native_cfg.width, existing.native_cfg.height = width, height
        for sensor in builder.sensor_cfgs:
            camera = sensor.native_cfg
            if not isinstance(camera, CameraCfg):
                continue
            width = camera_width or camera.width
            height = camera_height or camera.height
            if camera.spawn is not None:
                camera.spawn.horizontal_aperture *= (width / height) / (camera.width / camera.height)
            camera.width, camera.height = width, height
            if use_3dgs:
                from roboevolve.scene.sensor import CameraMix3DGSCfg, RendererCfg
                options = deepcopy(camera_options.get("mix_3dgs") or {})
                options.setdefault("depth_field", "depth" if "depth" in camera.data_types else "distance_to_image_plane")
                options["renderer"] = RendererCfg(**options.get("renderer", {}))
                if sensor.name == "third_view_camera":
                    # Keep reading the live per-env background descriptor.
                    options.update(depth_occlusion=False)
                builder.wrap_sensor(sensor.name, CameraMix3DGSCfg(**options))

    builder.set_architecture(declare_scene)
