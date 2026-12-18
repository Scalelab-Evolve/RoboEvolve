"""Fixed-base Pink differential IK in the active Pinocchio joint order."""

import numpy as np
import pink
import pinocchio as pin
from pink.exceptions import NoSolutionFound
from pink.tasks import FrameTask, PostureTask
from qpsolvers import available_solvers
from scipy.spatial.transform import Rotation


def transform(position, quaternion):
    return pin.SE3(Rotation.from_quat(quaternion, scalar_first=True).as_matrix(), np.array(position))


def errors(actual, targets):
    return np.max(
        [
            (np.linalg.norm(a.translation - b.translation), np.linalg.norm(pin.log3(a.rotation.T @ b.rotation)))
            for a, b in zip(actual, targets, strict=True)
        ],
        axis=0,
    )


class Kinematics:
    def __init__(self, kin, names, frames, options, posture):
        full = pin.buildModelFromUrdf(options.get("urdf_path", kin["urdf_path"]))
        reference = pin.neutral(full)
        for name, value in (kin.get("lock_joints") or {}).items():
            if name in names or not full.existJointName(name):
                raise ValueError(f"Invalid locked joint {name!r}")
            joint = full.joints[full.getJointId(name)]
            if joint.nq == 1:
                reference[joint.idx_q] = value
            elif joint.nq == 2 and joint.nv == 1:
                reference[joint.idx_q : joint.idx_q + 2] = (np.cos(value), np.sin(value))
            else:
                raise ValueError(f"Unsupported locked joint {name!r}")
        locked = [i for i, name in enumerate(full.names) if i and name not in names]
        model = pin.buildReducedModel(full, locked, reference)
        self.model = model
        if set(model.names[1:]) != set(names) or model.nq != model.nv or model.nq != len(names):
            raise ValueError("Pink requires one scalar URDF coordinate per active joint")
        self.order = [names.index(name) for name in model.names[1:]]
        self.output = np.argsort(self.order)
        base = kin["base_link"]
        if options.get("base_link", base) != base or not model.existFrame(base):
            raise ValueError(f"Inconsistent planner base {base!r}")
        base_frame = model.frames[model.getFrameId(base)]
        if base_frame.parentJoint:
            raise ValueError("Planner base must be fixed relative to the reduced model root")
        self.base = base_frame.placement.copy()
        if not frames or any(not model.existFrame(name) for name in frames):
            raise ValueError(f"Invalid URDF tool frames {frames}")
        self.frames = frames
        self.frame_ids = [model.getFrameId(name) for name in frames]
        self.data = model.createData()
        cspace = kin["cspace"]
        columns = [cspace["joint_names"].index(name) for name in model.names[1:]]

        def array(key, default=1.0):
            values = np.asarray(cspace.get(key, default), dtype=float)
            return np.broadcast_to(values, (len(cspace["joint_names"]),))[columns]

        clip = array("position_limit_clip", 0.0)
        self.lower = model.lowerPositionLimit.copy() + clip
        self.upper = model.upperPositionLimit.copy() - clip
        model.lowerPositionLimit = self.lower
        model.upperPositionLimit = self.upper
        self.velocity = model.velocityLimit * array("velocity_scale")
        self.acceleration = array("max_acceleration", 10.0) * array("acceleration_scale")
        if np.any(self.lower >= self.upper) or np.any(self.velocity <= 0) or np.any(self.acceleration <= 0):
            raise ValueError("Invalid joint limits")
        self.jerk = array("max_jerk", np.inf) * array("jerk_scale")
        if np.any(self.jerk <= 0):
            raise ValueError("Joint jerk limits must be positive")
        self.weights = array("null_space_weight")
        self.posture = posture
        self.iterations = int(options.get("ik_iterations", 80))
        self.solver = options.get("solver", "quadprog" if "quadprog" in available_solvers else "daqp")
        if self.solver not in available_solvers:
            raise ValueError(f"QP solver {self.solver!r} unavailable, installed solvers: {available_solvers}")
        self.tasks = [
            FrameTask(frame, position_cost=1.0, orientation_cost=0.25, lm_damping=0.02) for frame in frames
        ]

    def forward(self, q):
        pin.framesForwardKinematics(self.model, self.data, q)
        return [self.data.oMf[i].copy() for i in self.frame_ids]

    def solve(self, seed, goals, tolerance, start, *, path=False):
        configuration = pink.Configuration(self.model, self.data, seed, copy_data=False)
        tasks = list(self.tasks)
        for task, goal in zip(tasks, goals, strict=True):
            task.set_target(goal)
        weight = self.posture.get("trajopt_weight" if path else "ik_weight", 0.0)
        if weight:
            # Pink squares task costs. Scale the regularizer relative to metre errors.
            posture = PostureTask(cost=0.001 * np.sqrt(weight * self.weights))
            posture.set_target(start)
            tasks.append(posture)
        best, score = None, np.inf
        for _ in range(self.iterations):
            current = [self.data.oMf[i] for i in self.frame_ids]
            residual = errors(current, goals)
            ratio = np.max(residual / tolerance)
            if ratio < score:
                best, score = configuration.q.copy(), ratio
            if np.all(residual <= np.minimum(tolerance, [1e-6, 1e-5])):
                break
            try:
                # This is an internal integration step, independent of execution dt.
                velocity = pink.solve_ik(configuration, tasks, 0.1, solver=self.solver, damping=1e-7)
            except NoSolutionFound:
                break
            if not np.isfinite(velocity).all() or np.max(np.abs(velocity)) < 1e-7:
                break
            configuration.integrate_inplace(velocity / max(1.0, np.max(np.abs(velocity)) / 4.0), 0.1)
        return best if score <= 1 else None
