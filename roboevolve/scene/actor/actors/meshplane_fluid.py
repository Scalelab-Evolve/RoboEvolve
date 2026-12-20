"""Bind constant-volume liquid surfaces to rigid vessels on the physical clock."""
import numpy as np
import torch

from roboevolve.engine.physics.backend import PhysicsStepError

from roboevolve.utils.indexing import as_tensor
from roboevolve.utils.pose import Pose

from .base_actor import BaseActor
from .fluid import FluidActor, FluidCfg


class MeshPlaneFluidActor(FluidActor):
    """One group of liquid cavities per environment, with no particle population."""
    has_particles = False

    def __init__(self, cfg, *, states, offsets, rotation, **kwargs):
        super().__init__(cfg, **kwargs)
        self.states = tuple(states)
        self.offsets = np.asarray(offsets, dtype=np.float64)
        self.rotation = np.asarray(rotation, dtype=np.float64)
        if len(self.states) != self.num_envs or any(
            len(state.geometry) != len(cfg.boundary_containers) for state in self.states
        ):
            raise ValueError("Each environment needs one surface for each vessel")

    def initialize(self, prim_paths=None):
        if self.is_initialized:
            return self
        BaseActor.initialize(self, prim_paths)
        self.boundaries = tuple(self._owner.get(name) for name in self.cfg.boundary_containers)
        for actor in self.boundaries:
            actor.require_present(range(self.num_envs))
        self._device_surfaces = None
        if all(actor.native is not None for actor in self.boundaries):
            device = as_tensor(self.boundaries[0].native.data.root_pose_w).device
            if device.type == "cuda":
                from roboevolve.engine.physics.meshplane_device import DeviceSurfaces
                self._device_surfaces = DeviceSurfaces(self.states, self.offsets, self.rotation, device)
        self.reset()
        return self

    @property
    def integration_device(self):
        return "cpu" if self._device_surfaces is None else str(self._device_surfaces.device)

    def _motion_views(self):
        # A Pose per vessel would synchronize CUDA for each quaternion check.
        # Gather the current native views, then validate the whole batch on CPU.
        views = []
        for actor in self.boundaries:
            if actor.native is None:
                views.extend((actor.get_poses().q, actor.get_velocity()))
            else:
                data = actor.native.data
                views.extend((as_tensor(data.root_pose_w)[..., 3:7], as_tensor(data.root_link_vel_w)))
        return views

    def _kinematics(self):
        motion = torch.cat(self._motion_views(), dim=-1).reshape(self.num_envs, len(self.boundaries), 10)
        motion = motion.detach().cpu().numpy()
        from scipy.spatial.transform import Rotation
        quaternions = motion[..., :4].reshape(-1, 4)
        if not np.isfinite(motion).all() or (np.linalg.norm(quaternions, axis=1) <= 1e-8).any():
            raise ValueError("Fluid vessel motion must be finite with a nonzero quaternion")
        rotations = Rotation.from_quat(quaternions).as_matrix()
        rotations = rotations.reshape(*motion.shape[:2], 3, 3)
        offset = (rotations @ self.offsets[..., None])[..., 0]
        velocities = motion[..., 4:7] + np.cross(motion[..., 7:], offset)
        return rotations @ self.rotation, velocities

    def reset(self, env_ids=None):
        rotations, _ = self._kinematics()
        dt = float(self._owner.world.cfg.sim.dt)
        ids = self._ids(env_ids)
        for env in ids:
            self.states[env].initialize(rotations[env], dt)
        if self._device_surfaces is not None:
            self._device_surfaces.reset(ids)

    def update(self, dt=0.0):
        super().update(dt)
        if self._device_surfaces is not None:
            self._device_surfaces.publish()

    def post_physics_step(self, dt):
        if self._device_surfaces is not None:
            system = self._device_surfaces
            torch.cat(self._motion_views(), dim=-1, out=system.motion.view(self.num_envs, -1))
            system.step(dt)
            return
        rotations, velocities = self._kinematics()
        for env, state in enumerate(self.states):
            state.step(dt, rotations[env], velocities[env])
            if state.failure is not None:
                key, reason = state.failure
                raise PhysicsStepError(f"Liquid integration failed in env {env}, vessel {key}: {reason}")

    def get_poses(self, env_ids=None, *, frame="world"):
        centers = torch.stack([b.get_poses(env_ids, frame=frame).p for b in self.boundaries]).mean(0)
        poses = centers.new_zeros((len(centers), 7))
        poses[:, :3] = centers
        poses[:, 6] = 1
        return Pose(poses)

    def describe(self):
        return dict(type="fluid", solver=self.cfg.solver, containers=self.cfg.boundary_containers)


def attach_tube_liquids(world, vessels, states, *, offsets=(0., 0., 0.), rotation=None):
    paths = tuple(path + "/tube_liquids" for path in world.scene.env_prim_paths)
    cfg = FluidCfg(name="tube_liquids", prim_path="{ENV_REGEX_NS}/tube_liquids", num_envs=len(paths),
                   boundary_containers=tuple(vessels), solver="meshplane")
    return world.actor_manager.add(MeshPlaneFluidActor(
        cfg, states=states, offsets=offsets, rotation=np.eye(3) if rotation is None else rotation,
        prim_paths=paths, env_origins=world.scene.env_origins,
    ))
