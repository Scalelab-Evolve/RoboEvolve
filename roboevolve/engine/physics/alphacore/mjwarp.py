"""Alphacore/LambdaSim's MuJoCo-Warp rigid solver, behind engine contracts.

The vendor solver remains the authority for joints, contacts and integration.
Only version compatibility, lifecycle and publication live in this adapter.
"""
from __future__ import annotations

from functools import lru_cache

from ...contracts import SceneFrame, SceneLayout
from ..backend import PhysicsBackend, StepResult, UnsupportedCapabilityError


@lru_cache(maxsize=1)
def compatible_solver_type():
    """Load the vendor lazily; keep its 3.6 options meaningful on MuJoCo 3.11."""
    import mujoco
    from lambdasim.solvers.solver_mujoco import SolverMuJoCoMusa

    class CompatibleMuJoCoSolver(SolverMuJoCoMusa):
        def _convert_to_mjc(self, *args, **kwargs):
            if hasattr(mujoco.mjtEnableBit, 'mjENBL_MULTICCD'):
                result = super()._convert_to_mjc(*args, **kwargs)
            else:
                requested = self.multiccd
                self.multiccd = False
                try:
                    result = super()._convert_to_mjc(*args, **kwargs)
                finally:
                    self.multiccd = requested
                # New MuJoCo enables multi-CCD by default and exposes a disable bit.
                bit = int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
                for option in (result.spec.option, result.mj_model.opt if result.mj_model is not None else None):
                    if option is not None:
                        option.disableflags = (int(option.disableflags) & ~bit if requested
                                               else int(option.disableflags) | bit)
            priority = getattr(getattr(self.model, 'alphacore', None), 'geom_priority', None)
            if priority is not None and result.mj_model is not None:
                import numpy as np
                values = priority.numpy()
                mapping = np.asarray(result.mjc_geom_to_lambdasim_shape)
                mapping = mapping[0] if mapping.ndim == 2 else mapping
                for geom, shape in enumerate(mapping):
                    if shape >= 0:
                        result.mj_model.geom_priority[geom] = values[shape]
                for geom in result.spec.geoms:
                    geom.priority = int(result.mj_model.geom(geom.name).priority[0])
            return result

    return CompatibleMuJoCoSolver


class _RigidSceneData:
    def __init__(self, physics, body_ids, origins):
        self.physics, self.origins = physics, origins
        self.layout = SceneLayout(tuple(f'env/{env}/{name}' for env in range(physics.num_envs)
                                        for name in body_ids), affine_transforms=False)
        self.frame = None

    def read(self):
        import torch
        from roboevolve.utils.pose import Pose

        p = self.physics
        p._require_ready()
        if self.frame is None or self.frame.transform_revision != p.revision:
            poses = p.tensor('rigid', 'body_q').clone()
            poses[..., :3] += self.origins[:, None, :]
            matrices = Pose(poses.reshape(-1, 7)).to_transformation_matrix()
            if matrices.is_cuda:
                torch.cuda.synchronize(matrices.device)
            self.frame = SceneFrame(self.layout, matrices, {}, p.revision, p.revision, owner=matrices)
        return self.frame


class AlphacoreMuJoCoPhysics(PhysicsBackend):
    """Rigid/articulated path from ro_LambdaSim/add_ektro; IPC remains separate."""
    backend_id = 'alphacore'
    implementation = 'lambdasim.solvers.solver_mujoco.SolverMuJoCoMusa'
    capabilities = frozenset({'rigid_dynamics', 'articulation', 'scene_data', 'subset_reset'})

    def __init__(self, *, model, sim_data, physics_dt=1/480, decimation=8,
                 solver_options=None, body_ids=None, env_origins=None):
        super().__init__(physics_dt=physics_dt, decimation=decimation)
        self.model, self.sim_data = model, sim_data
        self.options = dict(solver_options or {})
        self.num_envs = int(sim_data.data['rigid']['body_q'].shape[0])
        self.body_ids = tuple(body_ids if body_ids is not None else (f'body/{i}' for i in range(model.body_count)))
        if len(self.body_ids) != model.body_count or len(set(self.body_ids)) != len(self.body_ids):
            raise ValueError('Supply one distinct body ID per native body')
        self.env_origins = env_origins
        self.solver = self._source = None
        self._views, self._initial = {}, {}

    def tensor(self, section, name):
        """Borrow a native Tensor until close; controls upload at step, state at forward."""
        from .arrays import ektro_to_torch
        import ektro as ek

        array = self.sim_data.data[section][name]
        key = section, name
        cached = self._views.get(key)
        if cached is None or cached[0] is not array:
            cached = self._views[key] = (array, ektro_to_torch(array))
        ek.synchronize(self.model.device)
        return cached[1]

    def _initialize(self):
        import torch

        for section, names in (('rigid', ('body_q', 'body_qd')),
                               ('joint', ('joint_q', 'joint_qd')),
                               ('control', ('joint_target_pos', 'joint_target_vel', 'joint_f'))):
            for name in names:
                if name in self.sim_data.data.get(section, {}):
                    self._initial[section, name] = self.tensor(section, name).clone()
        if str(self.model.device).startswith('cuda'):
            torch.cuda.synchronize(str(self.model.device))
        self.solver = compatible_solver_type()(self.model, device=self.model.device,
            env_num=self.num_envs, **self.options)
        try:
            self.solver.initialize(self.sim_data)
            self.solver._forward_mjw_data()
            self.solver._write_joint_state_from_mjw_data(self.sim_data)
            self.solver._write_rigid_state_from_mjw_data(self.sim_data)
            origins = self.env_origins
            if origins is None:
                origins = self.tensor('rigid', 'body_q').new_zeros((self.num_envs, 3))
            origins = torch.as_tensor(origins, device=self.tensor('rigid', 'body_q').device, dtype=torch.float32)
            if origins.shape != (self.num_envs, 3) or not torch.isfinite(origins).all():
                raise ValueError('env_origins must be finite [N,3]')
            self._source = _RigidSceneData(self, self.body_ids, origins)
        except BaseException:
            self.solver.close()
            self.solver = None
            raise

    def _step(self):
        return self._advance(self.decimation)

    def _step_single(self):
        return self._advance(1)

    def _advance(self, steps):
        import torch
        if str(self.model.device).startswith('cuda'):
            torch.cuda.synchronize(str(self.model.device))
        self.solver.upload_control(self.sim_data)
        for _ in range(steps):
            self.solver.step(self.sim_data, self.physics_dt)
        # mj_step integrates qpos after computing xpos/xquat. The vendor's
        # body writeback therefore lags its joint state by one substep. Publish
        # the native articulation FK of the accepted joint state at this clock.
        self.solver._write_rigid_state_from_joint_fk(self.sim_data)
        return StepResult(steps, self.physics_dt*steps)

    def _forward(self):
        import torch
        if str(self.model.device).startswith('cuda'):
            torch.cuda.synchronize(str(self.model.device))
        self.solver.upload_state(self.sim_data)
        self.solver._write_joint_state_from_mjw_data(self.sim_data)
        self.solver._write_rigid_state_from_mjw_data(self.sim_data)

    def _reset(self, env_ids, *, state):
        import torch
        from roboevolve.utils.indexing import select_env_ids
        if state is not None:
            raise UnsupportedCapabilityError('MuJoCo path currently restores initial state only')
        ids = select_env_ids(env_ids, self.num_envs)
        if self.phase == 'recovery_required' and len(ids) != self.num_envs:
            raise RuntimeError('Reset all environments after a failed batched MuJoCo step')
        if not ids:
            return
        for (section, name), initial in self._initial.items():
            self.tensor(section, name)[list(ids)] = initial[list(ids)]
        if str(self.model.device).startswith('cuda'):
            torch.cuda.synchronize(str(self.model.device))
        self.solver.reset_environments(self.sim_data, list(ids))

    def get_state(self):
        self._require_ready()
        return self.sim_data

    def get_scene_data_source(self):
        self._require_ready()
        return self._source

    def _close(self):
        try:
            if self.solver is not None:
                self.solver.close()
        finally:
            self.solver = self._source = None
            self._views.clear()
            self._initial.clear()
            self.model = self.sim_data = None
