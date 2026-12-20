"""World-owned renderer selection and settings."""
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
    if backend != "ovrtx":
        options.pop("batch", None)
        options.pop("quality", None)
        options.pop("engines", None)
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
