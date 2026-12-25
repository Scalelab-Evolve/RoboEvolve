"""Lazy physics packages sharing one instance-scoped lifecycle."""
from ..registry import BackendRegistry
from .backend import PhysicsBackend, StepResult, UnsupportedCapabilityError
from ._isaaclab.config import with_isaaclab_physics_options

physics_backends = BackendRegistry("roboevolve.engine.physics", {
    "physx": "roboevolve.engine.physics.physx:PhysXPhysics",
    "mujoco": "roboevolve.engine.physics.mujoco:MuJoCoPhysics",
    "mujoco_autobio": "roboevolve.engine.physics.mujoco_autobio:MuJoCoAutobioPhysics",
    "mujoco-autobio": "roboevolve.engine.physics.mujoco_autobio:MuJoCoAutobioPhysics",
    "newton": "roboevolve.engine.physics.newton:NewtonPhysics",
    # Public Isaac Lab CLI selections resolve through the same backend hooks.
    "newton_mjwarp": "roboevolve.engine.physics.mujoco:MuJoCoPhysics",
    "newton_vbd": "roboevolve.engine.physics.newton:NewtonPhysics",
    "alphacore": "roboevolve.engine.physics.alphacore:AlphacorePhysics",
    "lambdasim": "roboevolve.engine.physics.lambdasim:LambdaSimPhysics",
})

__all__ = ["PhysicsBackend", "StepResult", "UnsupportedCapabilityError", "physics_backends",
           "with_isaaclab_physics_options"]
