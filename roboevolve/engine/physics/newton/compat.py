"""Small runtime compatibility shims for the installed Newton SDK."""


def patch_articulation_view() -> None:
    """Bridge the private actuator mapping rename across Newton 1.6/IsaacLab.

    IsaacLab's Newton adapter is imported transitively by sensor/view setup,
    before a selected physics backend necessarily gets a chance to construct
    its configuration.  Apply the alias at the common import boundary so both
    PhysX and Newton scenes see the same SDK compatibility surface.
    """
    try:
        from newton.selection import ArticulationView
    except (ImportError, AttributeError):
        return
    if (not hasattr(ArticulationView, "_create_actuator_dof_mapping")
            and hasattr(ArticulationView, "_get_actuator_dof_mapping")):
        ArticulationView._create_actuator_dof_mapping = (
            ArticulationView._get_actuator_dof_mapping
        )


def patch_rigid_layouts() -> None:
    """Bridge Isaac Lab's newer replication API for rigid Newton 1.6.1 worlds."""
    from inspect import signature

    import newton
    from newton.selection import ArticulationView

    if newton.__version__ != "1.6.1":
        return

    # The newer cloner always enumerates both kinds of deformable body,
    # including in rigid-only scenes. Refuse to misreport a real soft body.
    def empty_ranges(builder):
        if builder._soft_particle_start:
            raise NotImplementedError("Newton 1.6.1 cannot split surface and volume ranges")
        return ()

    for kind in ("surface", "volume"):
        for name in (f"{kind}_label", f"_{kind}_particle_start", f"_{kind}_particle_end"):
            if not hasattr(newton.ModelBuilder, name):
                setattr(newton.ModelBuilder, name, property(empty_ranges))

    init = ArticulationView.__init__
    if "allow_partial_layouts" not in signature(init).parameters:
        def init_view(self, *args, allow_partial_layouts=False, **kwargs):
            # The original constructor still enforces identical layouts.
            init(self, *args, **kwargs)

        ArticulationView.__init__ = init_view
