"""Validate the supported native step sequence before allocating SDK buffers."""


def validate_options(noslip_iterations, native_ccd, options):
    if type(noslip_iterations) is not int or noslip_iterations < 0:
        raise ValueError("noslip_iterations must be a nonnegative integer")
    if type(native_ccd) is not bool:
        raise ValueError("native_ccd must be boolean")
    if options.get("use_mujoco_cpu", False) or not options.get("use_mujoco_contacts", True):
        raise ValueError("mujoco-autobio requires MuJoCo-Warp with native MuJoCo contacts")
    if options.get("update_data_interval", 1) != 1:
        raise ValueError("mujoco-autobio requires update_data_interval=1 for scene writes and reset")
    if noslip_iterations:
        if options.get("jacobian", "dense") not in (None, "auto", "dense", 0, 2):
            raise ValueError("Noslip requires a dense Jacobian")
        if options.get("cone", "elliptic") not in ("elliptic", 1):
            raise ValueError("Noslip requires elliptic friction cones")
        if options.get("integrator", "implicitfast") not in ("euler", "implicitfast", 0, 3):
            raise ValueError("Noslip requires the Euler or implicitfast integrator")
        if options.get("enable_sleeping", False):
            raise ValueError("Noslip does not support sleeping")
