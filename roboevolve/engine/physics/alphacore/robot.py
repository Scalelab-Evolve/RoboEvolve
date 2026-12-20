"""Alphacore's CPU IK/FK, with explicit kinematic-only robot semantics.

Robot links are published to the common scene stream. They are not IPC contact
proxies and receive no contact feedback. Articulation dynamics stays unsupported.
"""
from __future__ import annotations

from ...contracts import SceneFrame, SceneLayout
from ..backend import UnsupportedCapabilityError
from .backend import AlphacorePhysics
from .worlds import CombinedSceneData


class KinematicRobotModel:
    def __init__(self, usd_path, *, end_effectors, active_joints):
        import numpy as np
        import ektro as ek
        import alphacore_ektro as ace

        domain = ek.usd.load_geo_domain(str(usd_path), device='cpu')
        metadata = domain.metadata['usd_physics']
        self.body_paths = tuple(row['path'] for row in metadata['rigid_bodies'])
        self.source_root = domain.attributes['default_prim']
        self.ee_names = tuple(end_effectors)
        self.data = ace.robotics.load_robo_data_from_usd(str(usd_path), domain,
            config={'end_effectors': end_effectors}, device='cpu')
        records = {row['body1']: row for row in metadata['joints']}
        children = self.data.joint_child_body_id.to_numpy()
        names = [records[self.body_paths[int(i)]]['name'] for i in children]
        starts = self.data.joint_q_start.to_numpy()
        counts = self.data.joint_dof_count.to_numpy()
        self.dof_names = tuple(name for name, count in zip(names, counts) if count)
        self.active = {arm: np.array([starts[names.index(name)] for name in joints], dtype=np.int32)
                       for arm, joints in active_joints.items()}


class KinematicRobot:
    def __init__(self, model, *, prefix, root_transform, device):
        import numpy as np
        import torch

        self.model, self.device = model, device
        self.root_transform = np.asarray(root_transform, dtype=np.float32).copy()
        self.layout = SceneLayout(tuple(prefix+path.removeprefix(model.source_root)
                                       for path in model.body_paths), affine_transforms=False)
        self.matrices = torch.empty(model.data.num_bodies, 4, 4, dtype=torch.float32, device=device)
        self.revision = 0
        self._frame = None
        self.reset()

    def reset(self):
        import ektro as ek
        import alphacore_ektro as ace

        self.state = ace.robotics.create_robo_state(self.model.data, device='cpu')
        self.state.root_world_xform = ek.array(self.root_transform[None], dtype=ek.mat44, device='cpu')
        ace.robotics.robo_update_fk(self.model.data, self.state)
        self._motion = None
        self.revision += 1

    def tcp(self, arm='left'):
        import alphacore_ektro as ace
        return ace.robotics.ee_world_xform(self.model.data, self.state, ee_id=self.model.ee_names.index(arm))

    def solve_ik(self, target, *, arm='left'):
        """Solve into a separate candidate; failure cannot partially move the robot."""
        import numpy as np
        import ektro as ek
        import alphacore_ektro as ace

        candidate = ace.robotics.create_robo_state(self.model.data, device='cpu')
        candidate.q = ek.array(self.state.q.to_numpy(), dtype=ek.float32, device='cpu')
        candidate.root_world_xform = ek.array(self.root_transform[None], dtype=ek.mat44, device='cpu')
        ee_id = self.model.ee_names.index(arm)
        ace.robotics.robo_solve_ik_stable(self.model.data, candidate, ee_id=ee_id,
            target_world_xform=target, active_dof_ids=self.model.active[arm], posture_weight=0.,
            max_iters=100, position_tol=1e-4, rotation_tol=.005)
        actual = ace.robotics.ee_world_xform(self.model.data, candidate, ee_id=ee_id)
        position_error = float(np.linalg.norm(actual[:3, 3]-target[:3, 3]))
        rotation_error = float(np.arccos(np.clip((np.trace(actual[:3, :3].T@target[:3, :3])-1)/2, -1, 1)))
        q = candidate.q.to_numpy().copy()
        if not np.isfinite(q).all() or position_error > .0025 or rotation_error > .03:
            raise RuntimeError(f"IK target rejected: position error {position_error:.6f} m, rotation {rotation_error:.6f} rad")
        return q, {'position_error': position_error, 'rotation_error': rotation_error}

    def set_target(self, q, *, duration=.4):
        import numpy as np
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('IK duration must be finite and positive')
        self._motion = [self.state.q.to_numpy().copy(), q.copy(), float(duration), 0.]

    @property
    def moving(self):
        return self._motion is not None

    def advance(self, dt):
        import ektro as ek
        import alphacore_ektro as ace

        if self._motion is None:
            return
        start, target, duration, elapsed = self._motion
        elapsed = min(elapsed+dt, duration)
        t = elapsed/duration
        q = start+(3*t*t-2*t*t*t)*(target-start)
        qd = (6*t*(1-t)/duration)*(target-start)
        self.state.q = ek.array(q, dtype=ek.float32, device='cpu')
        self.state.qd = ek.array(qd, dtype=ek.float32, device='cpu')
        ace.robotics.robo_update_fk(self.model.data, self.state)
        self._motion = None if t >= 1 else [start, target, duration, elapsed]
        self.revision += 1

    def read(self):
        import torch
        if self._frame is None or self._frame.transform_revision != self.revision:
            self.matrices.copy_(torch.as_tensor(self.state.body_world_xforms.to_numpy(), device=self.device))
            if self.matrices.is_cuda:
                torch.cuda.synchronize(self.matrices.device)
            self._frame = SceneFrame(self.layout, self.matrices, {}, self.revision, self.revision, owner=self)
        return self._frame


class AlphacoreRobotPhysics(AlphacorePhysics):
    """IPC objects plus an independently driven kinematic robot in one env."""
    capabilities = AlphacorePhysics.capabilities | {'kinematic_ik'}

    def __init__(self, *, robot, **kwargs):
        super().__init__(**kwargs)
        self.robot = robot

    def _initialize(self):
        super()._initialize()
        if self._scene_data is None:
            raise ValueError('Robot debug scene requires an IPC scene data source')
        self._scene_data = CombinedSceneData((self._scene_data, self.robot), check_ready=self._require_ready)

    def _advance(self, steps):
        result = super()._advance(steps)
        self.robot.advance(result.simulated_dt)
        return result

    def _reset(self, env_ids, *, state):
        if state is not None:
            raise UnsupportedCapabilityError('Combined robot/IPC snapshot restore is not implemented; reset to initial state')
        super()._reset(env_ids, state=state)
        self.robot.reset()

    def get_state(self):
        return {'ipc': super().get_state(), 'robot': self.robot.state}

    def _close(self):
        super()._close()
        self.robot = None
