"""PhysX module: shallow adapter over Isaac Lab's Isaac Sim PhysX backend."""
from .._isaaclab import IsaacLabPhysics


class PhysXPhysics(IsaacLabPhysics):
    backend_id = "physx"
    manager_prefix = "physx"
    capabilities = IsaacLabPhysics.capabilities | {"rigid_dynamics", "articulation"}

    @staticmethod
    def make_isaaclab_config(**options):
        from isaaclab_physx.physics import PhysxCfg
        return PhysxCfg(**options)

    @staticmethod
    def bind_resources(sim, resources):
        """Optional Isaac Lab PhysX hook. Do not extend the World's lifetime."""
        from weakref import WeakMethod
        lookup = WeakMethod(resources.rigid_body_paths)

        def resolve(stage):
            method = lookup()
            return method(stage) if method is not None else None

        sim.rigid_body_path_resolver = resolve

    @staticmethod
    def size_gpu_buffers(sim, *, num_envs: int, actors_per_env: int, stage=None) -> None:
        """Reserve scene-wide contact capacity before PhysX starts its GPU scene."""
        if num_envs < 2 or not str(sim.device).startswith("cuda"):
            return
        cfg = sim.physics
        if not hasattr(cfg, "gpu_max_rigid_patch_count"):
            return
        # Dense piles measured ~19 patches per rigid actor. Leave headroom
        # for settling and a floor for articulated links and static fixtures.
        patches = num_envs * max(512, 24 * actors_per_env)
        capacities = (
            ("gpu_max_rigid_patch_count", "gpuMaxRigidPatchCount", patches),
            ("gpu_max_rigid_contact_count", "gpuMaxRigidContactCount", 4 * patches),
            ("gpu_collision_stack_size", "gpuCollisionStackSize", num_envs * 128 * 1024),
        )
        # ManagerBasedEnv creates SimulationContext before declarations.
        # The physics scene already exists on USD when we know the actor
        # count. PhysX reads that prim (not the Python cfg) at first play.
        for key, attr_name, minimum in capacities:
            if getattr(cfg, key) >= minimum:
                continue
            if stage is not None:
                prim = stage.GetPrimAtPath(getattr(sim, "physics_prim_path", "/physicsScene"))
                attr = prim.GetAttribute(f"physxScene:{attr_name}")
                minimum = max(minimum, attr.Get())
                if not attr.Set(minimum):
                    raise RuntimeError(f"Unable to reserve PhysX capacity for {key}")
            setattr(cfg, key, minimum)
