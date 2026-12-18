"""Physics compatibility entry point for the shared config decoder."""
def with_isaaclab_physics_options(config, options):
    """Copy and decode overrides without mutating the launcher configuration."""
    from roboevolve.configs import decode_isaaclab_cfg

    return decode_isaaclab_cfg(options, template=config)
