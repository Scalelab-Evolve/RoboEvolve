"""Rearrange labeled tubes of different sizes on the laboratory rack."""

import json
from functools import cached_property
from itertools import combinations

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import BaseLabTask
from .common import (
    BASE_XY,
    BENCH_HEIGHT,
    RACK_YAW_DEG,
    WELLS_MM,
    SettlingWindow,
    sample_prints,
    TUBE_SEAT_Z_TOLERANCE,
    sample_rack_center,
    tube_still,
    ur5e_pad_paths,
    with_label,
)

CAPACITIES = (15, 15, 50, 50)
WELLS = tuple((ml, x, y) for ml in (15, 50) for x, y in WELLS_MM[ml])
# Keep open fingers clear at both ends of every transfer.
COLUMN_SETS = tuple(
    small + large
    for small in combinations(sorted({x for x, _ in WELLS_MM[15]}), 2)
    for large in combinations(sorted({x for x, _ in WELLS_MM[50]}), 2)
    if all(abs(a - b) >= 50 for a, b in combinations(small + large, 2))
)


@task("lab.B_rearrange_tubes", category="laboratory")
class B_RearrangeTubes(BaseLabTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/wrist_camera",
    )
    session_observation_keys = (
        "scene/env_origin/world",
        "background/collision/*",
        "robot/robot/qpos",
        "robot/robot/qvel",
        "robot/robot/target_qpos",
        "robot/robot/link/*/pose",
        "sensor/rearrangement/rack_contacts",
        "sensor/rearrangement/floor_contacts",
        "sensor/rearrangement/robot_contacts",
        "sensor/rearrangement/pad_contacts",
        "sensor/rearrangement/tube_velocities",
    )

    _sensor_name = "rearrangement"
    _rack_name = "rearrangement_rack"
    default_robot_pose = (*BASE_XY, BENCH_HEIGHT, 0.0, 0.0, -1.0, 0.0)

    def __init__(self, **options):
        super().__init__(observation_keys=self.session_observation_keys, **options)
        self.solver_options = {"jacobian": "sparse", "noslip_iterations": 0}

    def instruction(self, env_id: int) -> str:
        def slot_name(slot):
            ml, x, y = WELLS[slot]
            row = "back" if y > 0 else "front" if y < 0 else "middle"
            column = sorted({u for u, _ in WELLS_MM[ml]}).index(x) + 1
            return f"{ml} mL {row} row, slot {column} from the left"

        placements = "; ".join(
            f"tube {self.labels[index]} into the {slot_name(slot)}" for index, slot in self._moves
        )
        return (
            f"Move the tubes in order, placing {placements}. "
            "Leave all tubes upright and steady in the rack, with every other tube in its original slot."
        )

    def resource(self, env_id):
        return []

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.window = SettlingWindow(self.cfg)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        self.window.clear(session.env_ids)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        rigid = self.asset_resources.assets_root / "objects" / "rigid"
        path = rigid / "lab_workbench/0/object.usdc"
        self.table = self.create_actor("table", actor_type="static", ref_or_path=path, frame="env")
        self.add_arm("robot", self.default_robot_pose)
        if self.cameras_enabled:
            if self.robot_name.startswith("autobio-"):
                self.add_camera(
                    "head_camera",
                    eye=(0.0, -1.2, BENCH_HEIGHT + 0.626),
                    target=(0.0, -0.26, BENCH_HEIGHT + 0.285),
                    parent=None,
                    fovy=45.0,
                    data_types=("rgb",),
                )
            self.cfg.observation_keys.append("sensor/*/rgb")

    def resample_episode(self, rng, layout):
        center = sample_rack_center(rng)
        yaw = rng.uniform(-RACK_YAW_DEG, RACK_YAW_DEG)
        rack_pose = (*center, *Rotation.from_euler("z", yaw, degrees=True).as_quat())
        labels = tuple(rng.sample(range(1, 5), 4))
        columns = rng.choice(COLUMN_SETS)
        choices = [
            [i for i, (size, u, _) in enumerate(WELLS) if size == ml and u == x]
            for ml, x in zip(CAPACITIES, columns, strict=True)
        ]
        routes = [rng.sample(options, 2) for options in choices]
        initial = tuple(route[0] for route in routes)
        moves = tuple((i, routes[i][1]) for i in rng.sample(range(4), 3))
        prints = sample_prints(
            self,
            rng,
            [(f"tube_{label}", None, ml, label) for label, ml in zip(labels, CAPACITIES, strict=True)],
        )
        return rack_pose, labels, initial, moves, yaw, prints

    def build_station(self):
        from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        rack_pose, self.labels, self._initial_slots, self._moves, self.yaw_deg, prints = self.episodes[0]
        self.prints, self.sample_visuals = prints
        tubes = self.asset_resources.assets_root / "objects" / "rigid" / "tube"
        catalog = {item["id"]: item for item in json.loads((tubes / "sizes.json").read_text())}
        sizes = [catalog[f"{ml}ml"] for ml in CAPACITIES]
        self.names = tuple(f"tube_{label}" for label in self.labels)
        self.cfg.observation_keys.extend(
            [
                f"actor/{name}/pose/{frame}"
                for name in (*self.names, self._rack_name)
                for frame in ("env", "world")
            ]
        )
        self.goal = dict(self._moves)
        self.tube_rack(self._rack_name, rack_pose)
        self.slots = np.repeat(np.eye(4)[None], len(WELLS), axis=0)
        self.slots[:, :3, 3] = [(x / 1000, y / 1000, -0.024) for _, x, y in WELLS]
        rotation = Rotation.from_quat(rack_pose[3:])
        facing = Rotation.from_euler("z", self.yaw_deg - 90, degrees=True).as_quat()
        self.grasp_marks = tuple(size["grasp_mark"] for size in sizes)
        for index, (name, label, size) in enumerate(zip(self.names, self.labels, sizes, strict=True)):
            slot = self.slots[self._initial_slots[index]]
            pose = (*(rack_pose[:3] + rotation.apply(slot[:3, 3])), *facing)
            self.create_actor(
                name,
                actor_type="rigid",
                ref_or_path=tubes / size["id"] / "object.usd",
                pose=pose,
                frame="env",
                source_prim_path="/Asset",
                configure_prim=with_label(self.sample_visuals[name], configure_body),
            )
        sensor_prefix = f"sensor/{self._sensor_name}/"
        native = MechanismSensorCfg(
            prim_path="{ENV_REGEX_NS}/" + self.names[0],
            output_fields=tuple(
                key.removeprefix(sensor_prefix)
                for key in self.session_observation_keys
                if key.startswith(sensor_prefix)
            ),
            output_callback=_RackReadback(
                self.names,
                self._rack_name,
                ur5e_pad_paths(self.asset_resources),
            ),
        )
        self.create_sensor(SensorCfg(self._sensor_name, native_cfg=native, wrapper=native))
        if self.cameras_enabled:
            self.add_camera(
                "rack_view",
                eye=(0.0, -0.32, 0.16),
                target=(0.0, 0.0, 0.062),
                parent=self._rack_name,
                fovy=42.0,
                width=640,
                height=480,
                data_types=("rgb",),
            )

    @cached_property
    def check(self):
        return Check(
            name=self.task_name,
            initial_state="arrange",
            process_check_score=30,
            step_check_score=70,
            step_check=lambda obs: StepCheckResult(points=self._score(obs)),
            process_nodes=(
                CheckNode("arrange", score=0, transitions={FINISH: self._finished}),
                CheckNode(FINISH, score=30, progress=0.3, success=True),
            ),
        )

    def _seated(self, observation, slots):
        poses = torch.stack([observation.read(f"actor/{name}/pose/world") for name in self.names], dim=1)
        rack = Pose(observation.read(f"actor/{self._rack_name}/pose/world").to(poses))
        inverse = rack.R.transpose(-1, -2)
        roots = (inverse[:, None] @ (poses[..., :3] - rack.p[:, None]).unsqueeze(-1)).squeeze(-1)
        axes = Pose(poses.flatten(0, 1)).R[..., 2].reshape(len(poses), len(self.names), 3)
        upright = (inverse[:, None] @ axes.unsqueeze(-1))[..., 2, 0] > 0.98
        desired = poses.new_tensor(self.slots)[list(slots), :3, 3]
        return (
            ((roots[..., :2] - desired[:, :2]).norm(dim=-1) < 0.009)
            & ((roots[..., 2] - desired[:, 2]).abs() <= TUBE_SEAT_Z_TOLERANCE)
            & upright
        )

    def _placement(self, observation):
        return self._seated(
            observation, (self.goal.get(i, initial) for i, initial in enumerate(self._initial_slots))
        )

    def _score(self, observation):
        correct = self._placement(observation)[:, list(self.goal)]
        return correct.float().mean(-1) * 70.0

    def _finished(self, observation):
        placed = self._placement(observation).all(-1)
        velocity = observation.read(f"sensor/{self._sensor_name}/tube_velocities").reshape(
            -1, len(self.names), 6
        )
        still = tube_still(velocity).all(-1)
        return self.window.observe(observation, placed & still)


class _RackReadback:
    """Read constraint-bearing rack, robot and gripper contacts while physics runs."""

    def __init__(self, names, rack_name, pads):
        self.names = names
        self.rack_name = rack_name
        self.pad_paths = pads
        self.extensions = None

    def bind(self, extensions, device):
        import mujoco
        from isaaclab.sim import SimulationContext

        solver = SimulationContext.instance().physics_manager._solver
        model = solver.mj_model
        root = "/World/envs/env_0/"
        shapes = {
            model.geom(i).name.rpartition("_")[0]: i
            for i in range(model.ngeom)
            if model.geom(i).name.rpartition("_")[2].isdigit()
        }
        owner = np.full(model.ngeom, -1, dtype=np.int64)
        role = np.full_like(owner, -1)
        dofs = []
        for index, name in enumerate(self.names):
            geoms = [i for path, i in shapes.items() if path.startswith(f"{root}{name}/")]
            (body,) = set(model.body_rootid[model.geom_bodyid[geoms]])
            joint = model.body_jntadr[body]
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Expected a free joint for {name}")
            first = model.jnt_dofadr[joint]
            dofs.extend(range(first, first + 6))
            owner[geoms] = index
        for path, index in shapes.items():
            if path.startswith(f"{root}{self.rack_name}/"):
                role[index] = 0 if path.endswith("/Collisions/shape_0") else 1
            elif path.startswith(f"{root}robot/"):
                role[index] = 2
        for side, paths in enumerate(self.pad_paths.values(), start=3):
            for path in paths:
                role[shapes[root + path]] = side
        if not np.any(role == 0):
            raise ValueError("No native rack floor collider")
        self.owner = torch.as_tensor(owner, device=device)
        self.role = torch.as_tensor(role, device=device)
        self.dofs = torch.tensor(dofs, device=device, dtype=torch.long)
        self.rows = torch.arange(extensions.contact_capacity, device=device)
        self.data, self.extensions = solver.mjw_data, extensions

    def __call__(self, extensions, owner, mask, *, device):
        import warp as wp

        if self.extensions is not extensions:
            self.bind(extensions, device)
        contact = extensions.contact
        geoms = wp.to_torch(contact.geom).long()
        first, second = geoms.clamp(0, len(self.owner) - 1).unbind(-1)
        world_ids = wp.to_torch(contact.worldid).long()
        world = world_ids.clamp(0, extensions.nworld - 1)
        count = wp.to_torch(extensions.contact_count)[0]
        torch._assert_async(count <= extensions.contact_capacity, "Contact capacity overflow")
        active = (
            (self.rows < count)
            & ((geoms >= 0) & (geoms < len(self.owner))).all(-1)
            & (world == world_ids)
            & wp.to_torch(extensions.contact_valid)[world]
            & (wp.to_torch(contact.efc_address)[:, 0] >= 0)
            & (wp.to_torch(contact.dist) <= 0.001)
        )
        n = len(self.names)
        counts = torch.zeros(extensions.nworld * n * 5, device=device)
        for tube, other in ((first, second), (second, first)):
            part, surface = self.owner[tube], self.role[other]
            column = (world * n + part.clamp_min(0)) * 5 + surface.clamp_min(0)
            valid = active & (part >= 0) & (surface >= 0)
            counts.scatter_add_(0, column, valid.to(counts.dtype))
        counts = counts.reshape(extensions.nworld, n, 5)
        return {
            "rack_contacts": counts[..., :2].sum(-1),
            "floor_contacts": counts[..., 0],
            "robot_contacts": counts[..., 2:].sum(-1),
            "pad_contacts": counts[..., 3:].flatten(1),
            "tube_velocities": wp.to_torch(self.data.qvel).index_select(1, self.dofs),
        }
