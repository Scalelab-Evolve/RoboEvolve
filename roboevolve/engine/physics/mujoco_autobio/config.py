"""Loaded only when configuring this backend in an Isaac Lab environment."""
from math import isfinite

from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg


@configclass
class MuJoCoAutobioSolverCfg(MJWarpSolverCfg):
    class_type: str = "roboevolve.engine.physics.mujoco_autobio.manager:NewtonMJWarpAutobioManager"

    # Original config/physics/autobio_mujoco.yaml, with dt owned by SimulationCfg.
    cone: str = "elliptic"
    impratio: float = 10.0
    enable_multiccd: bool = True
    nconmax: int = 4096
    njmax: int = 8192
    # CPU mj_forward during conversion uses a separate arena from the Warp buffers.
    arena_bytes: int | None = None
    noslip_iterations: int = 2
    native_ccd: bool = False
    jacobian: str = "dense"
    integrator: str = "implicitfast"
    # Include free-body velocity derivatives even when noslip is disabled.
    implicit_free_bodies: bool = False
    separate_worlds: bool | None = None
    # Set only un-authored builder defaults; per-asset joint settings take precedence.
    joint_armature: float = 0.0
    # Owners use resolved USD prim paths. Declarations are copied per config/solver.
    mechanisms: dict = {}
    contact_pairs: dict = {}

    def __post_init__(self):
        super().__post_init__()
        from .options import validate_options

        validate_options(self.noslip_iterations, self.native_ccd, self.to_dict())
        if self.arena_bytes is not None and (type(self.arena_bytes) is not int or self.arena_bytes <= 0):
            raise ValueError("arena_bytes must be a positive integer or None")
        if isinstance(self.joint_armature, bool) or not isfinite(self.joint_armature) or self.joint_armature < 0:
            raise ValueError("joint_armature must be finite and nonnegative")
