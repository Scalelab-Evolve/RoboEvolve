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
