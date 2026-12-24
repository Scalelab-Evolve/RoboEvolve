"""World-owned renderer selection and settings."""
from collections.abc import Sequence

from roboevolve.engine.renderer import renderer_backends


def _settings(options):
    from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg
    from roboevolve.configs import decode_isaaclab_cfg
    return decode_isaaclab_cfg(options, expected_type=IsaacRtxRendererGlobalSettingsCfg)


def _renderer_options(options, default):
    options = dict(options)
    backend = options.pop("backend", default)
    options.pop("keep_render_products_enabled", None)
    options.pop("pipeline", None)
    options.pop("on_demand", None)
    options.pop("camera_resolution", None)
    if backend != "ovrtx":
        options.pop("batch", None)
        options.pop("quality", None)
        options.pop("path_splitting", None)
        options.pop("engines", None)
        options.pop("cuda_ipc", None)
        options.pop("env_batch_size", None)
        options.pop("resident_envs_per_worker", None)
        options.pop("worker_gpus", None)
        options.pop("worker_nodes", None)
    else:
        for key in ("worker_gpus", "worker_nodes"):
            if key in options:
                if isinstance(options[key], (str, bytes)):
                    raise ValueError(f"{key} must be a sequence")
                options[key] = tuple(options[key])
    return backend, options


def apply_world_render(options):
    """Apply shared settings even when the World has no camera declarations."""
    if not options:
        return
    backend, options = _renderer_options(options, "isaac_rtx")
    if backend != "isaac_rtx":
        renderer_backends.resolve(backend)
    elif options:
        from isaaclab_physx.renderers.isaac_rtx_renderer_utils import apply_isaac_rtx_global_settings
        apply_isaac_rtx_global_settings(_settings(options))


def bind_world_render(native, options):
    if not options:
        return
    from isaaclab.sensors import CameraCfg
    if not isinstance(native, CameraCfg):
        return
    resolution = options.get("camera_resolution")
    if resolution is not None:
        if (not isinstance(resolution, Sequence) or len(resolution) != 2
                or any(type(n) is not int or n <= 0 for n in resolution)):
            raise ValueError("camera_resolution must be [height, width] in positive pixels")
        # Preserve the physical lens. Isaac Lab derives pixel intrinsics at creation.
        native.height, native.width = resolution
    backend, options = _renderer_options(options, None)
    if backend:
        factory = renderer_backends.resolve(backend).make_isaaclab_config
        if backend != "isaac_rtx":
            native.renderer_cfg = factory(**options)
            return
        if getattr(native.renderer_cfg, "renderer_type", None) != backend:
            native.renderer_cfg = factory()
    if options and native.renderer_cfg.renderer_type == 'isaac_rtx':
        native.renderer_cfg.global_settings = _settings(options)
