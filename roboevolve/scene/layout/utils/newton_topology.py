"""Import the authored envs after USD layout edits, before Newton hard reset."""
from time import perf_counter


def uses_newton(world):
    physics = world.cfg.sim.physics
    return any(cls.__module__.startswith("isaaclab_newton.") for cls in type(physics).__mro__)


def validate_resources(world, configs):
    """Gate mixed rigid assets on the GPU solver's per-world geom mapping."""
    if not uses_newton(world):
        return
    solver = world.cfg.sim.physics.solver_cfg
    if solver.solver_type != "mujoco_warp":
        return
    mixed = [cfg for cfg in configs if len(set(cfg.resource_paths)) > 1]
    if not mixed:
        return
    from importlib.util import find_spec

    # Earlier Newton releases silently reuse the first world's mesh even
    # when shape counts match. Native construction validates joint/geom layout.
    if (getattr(solver, "use_mujoco_cpu", False)
            or getattr(solver, "separate_worlds", None) is False
            or find_spec("newton._src.solvers.mujoco.geometry") is None):
        names = ", ".join(cfg.name for cfg in mixed)
        raise ValueError(
            f"Mixed collision assets ({names}) require GPU newton_mjwarp with "
            "per-world geometry support and separate worlds; install the project mesh runtime."
        )


def align_fixed_world_anchors(stage, roots):
    """Move cloned world anchors with their authored child-body bind poses.

    USD inheritance remaps body relationships but copies localPos0/localRot0
    literally. For a joint whose parent is the world these are world coordinates,
    so importing each clone separately would pin every robot to the source env.
    Internal body-to-body joints keep their authored local frames.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims

    cache = UsdGeom.XformCache()
    for root in roots:
        for prim in schema_prims(stage.GetPrimAtPath(root), UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            if joint.GetBody0Rel().GetTargets() or joint.GetJointEnabledAttr().Get() is False:
                continue
            children = joint.GetBody1Rel().GetTargets()
            if len(children) != 1 or not children[0].HasPrefix(Sdf.Path(root)):
                continue
            child = stage.GetPrimAtPath(children[0])
            if not child:
                continue
            local = Gf.Matrix4d(1)
            local.SetRotate(Gf.Quatd(joint.GetLocalRot1Attr().Get()))
            local.SetTranslateOnly(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
            anchor = local * cache.GetLocalToWorldTransform(child)
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(anchor.ExtractTranslation()))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(anchor.ExtractRotationQuat()))


def rebuild_from_stage(world):
    """Reimport each env independently; retain shared assets and native lifecycle.

    A hard reset alone finalizes the cached builder, including stale shapes.
    USD replication must not run here: it would overwrite selected-env edits.
    Isaac Lab's physics-only importer builds from the actual authored env roots.
    The caller then performs the ordinary hard reset to rebind every native view.
    """
    import numpy as np
    from isaaclab.cloner import path
    from isaaclab_newton.cloner.replicate import newton_physics_replicate
    from isaaclab_newton.physics import NewtonBuilderCfg

    start = perf_counter()
    sim = world.sim
    plan = sim.get_clone_plan()
    sources = path.get_asset_prototype_paths(plan)
    shared = plan.topology.world_prototypes[:plan.topology.world_prototype_starts[1]]
    globals_ = tuple(dict.fromkeys(sources[int(index)] for index in shared if sources[int(index)] is not None))
    roots = tuple(world.scene.env_prim_paths)
    align_fixed_world_anchors(sim.stage, roots)
    # Release only builder construction data. The hard reset owns solver, graph,
    # contacts and native-view invalidation and preserves registered callbacks.
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
    sim.close_backend(builder)
    newton_physics_replicate(
        sim.stage, roots, (plan.env_template,) * len(roots),
        np.arange(len(roots)), np.eye(len(roots), dtype=bool),
        positions=world.scene.env_origins.cpu().numpy(), global_paths=globals_,
    )
    return (perf_counter() - start) * 1000
