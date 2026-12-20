"""Retrieve a named item from the island's middle drawer and close it."""

import json
import math
from functools import cached_property

import torch

from plugin.check import FINISH, CheckNode
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import (
    ASSETS,
    ISLAND_SURFACE,
    ITEMS,
    RESTING_ORIENTATION,
    KitchenCheck,
    add_drawer_item,
    countertop_placement,
    drawer_geometry,
    drawers_shut,
    stable_poses,
)


@task("kitchen.A_retrieve_spice", category="kitchen")
class RetrieveSeasoning(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    review_view = ((-1.6, 3.25, 1.5), (-2.25, 2.37, 0.56))
    names = ITEMS
    labels = {"pepper": "pepper bottle", "spice_packet": "spice packet", "trash_roll": "roll of trash bags"}
    object_scales = {"pepper": 0.85, "spice_packet": 1.0, "trash_roll": 1.0}
    instruction_template = (
        "Take the {item} from the middle drawer of the kitchen island and place it "
        "{orientation} on the island countertop. Release it, leave both grippers clear, "
        "and close the middle drawer."
    )
    instruction_text = instruction_template.format(item="requested item", orientation="in its resting orientation")
    room_asset = ASSETS / "articulation/kitchen/search_drawer_room/object.usda"
    drawer_dir = ASSETS / "articulation/kitchen"
    object_dir = ASSETS / "rigid/kitchen"
    table_height = 0.79705
    base_jitter = (0.046, 0.04)
    robot_pose = (-2.34252, 2.775, 0.015, 0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))

    def __init__(self, **options):
        super().__init__(**options)
        self.cfg.observation_keys += ("actor/*/qpos", "actor/*/qvel", "actor/*/qlimits", "actor/*/link/*/pose")
        self.drawers = drawer_geometry()
        self.stability = {}
        self.sizes = {}
        for name in self.names:
            metadata = json.loads((self.object_dir / name / "metadata.json").read_text())
            self.sizes[name] = tuple(size * self.object_scales[name] for size in metadata["size"])

    def sample(self, env, episode):
        return self.episode_at(env, episode)

    def resample_episode(self, rng, layout):
        self.sample_base(rng, layout)
        layout = self.sampler(rng)
        zones = rng.sample(range(3), len(self.names))
        target = rng.choice(self.names)
        for name, lane in zip(self.names, zones, strict=True):
            add_drawer_item(rng, layout, self.drawers[1], lane, name, self.sizes[name])
        poses = layout.randomize().poses
        return target, {name: pose[0].tolist() for name, pose in poses.items()}

    def selected(self, env):
        return self.sample(env, 0)[0]

    def instruction(self, env_id):
        name = self.selected(env_id)
        return self.instruction_template.format(item=self.labels[name], orientation=RESTING_ORIENTATION[name])

    def build_station(self):
        for i, drawer in enumerate(self.drawers):
            self.create_actor(
                name=f"drawer_{i}",
                type="articulation",
                fix_root_link=True,
                res_path=str(self.drawer_dir / f"island_drawer_{i}/object.usda"),
                pose=[*drawer["origin"], 0, 0, 0, 1],
                joint_positions={"slide": 0.0},
                joint_drives={
                    "slide": {
                        "joint_names_expr": ["slide"],
                        "stiffness": 0.0,
                        "damping": 2.0,
                        "friction": 1.0,
                        "dynamic_friction": 0.8,
                        "effort_limit_sim": 100.0,
                    }
                },
            )
        layouts = [self.sample(env, 0)[1] for env in range(self.cfg.scene.num_envs)]
        pads = [f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8)]
        for name in self.names:
            self.create_actor(
                name=name,
                type="rigid",
                res_path=str(self.object_dir / name / "object.usda"),
                scale=(self.object_scales[name],) * 3,
                pose=[layout[name] for layout in layouts],
                collision_exclusions=("drawer_1",),
                configure_prim=configure_body,
            )
            self.contact_sensor(f"{name}_fingers", name, pads)
            self.contact_sensor(f"{name}_island", name, [ISLAND_SURFACE])

    def place_station(self, session, rows):
        self.place_rows(session, (row[-1] for row in rows.values()))

    def bounds(self, pose, name):
        half = pose.p.new_tensor(self.sizes[name]) * 0.5
        extent = pose.R.abs() @ half
        return pose.p - extent, pose.p + extent

    def ready(self, obs):
        drawer = obs.read("actor/drawer_1/link/drawer/pose")[:, :3]
        valid = obs.read("actor/drawer_1/qpos")[:, 0].abs() < 0.01
        spec = self.drawers[1]
        for name in self.names:
            low, high = self.bounds(Pose(obs.read(f"actor/{name}/pose")), name)
            valid &= ((low - drawer)[:, :2] > low.new_tensor(spec["bounds"][0][:2])).all(-1)
            valid &= ((high - drawer)[:, :2] < high.new_tensor(spec["bounds"][1][:2])).all(-1)
            valid &= (low[:, 2] - drawer[:, 2] - spec["floor"]).abs() < 0.009
        return valid

    def target_bounds(self, obs):
        names = [self.selected(env) for env in obs.env_ids]
        bounds = {n: self.bounds(Pose(obs.read(f"actor/{n}/pose")), n) for n in set(names)}
        low = torch.stack([bounds[n][0][i] for i, n in enumerate(names)])
        high = torch.stack([bounds[n][1][i] for i, n in enumerate(names)])
        return low, high

    def clear_history(self, session):
        for env in session.env_ids:
            self.stability.pop((session.world_id, env), None)

    def held(self, obs):
        low, _ = self.target_bounds(obs)
        rim_z = obs.read("actor/drawer_1/link/drawer/pose")[:, 2] + self.drawers[1]["rim"]
        return low[:, 2] > rim_z

    def lost(self, obs):
        low, _ = self.target_bounds(obs)
        return low[:, 2] < obs.read("actor/drawer_1/link/drawer/pose")[:, 2] - 0.05

    def completion_transition(self, obs, *, complete_only=False):
        names = [self.selected(env) for env in obs.env_ids]
        poses, placed = countertop_placement(self, obs, names, pad_sensors=True)
        closed = drawers_shut(obs, (1,)) & self.held(obs)
        stable = stable_poses(obs, poses[:, None], placed & closed, self.stability,
                              dt=getattr(self, "step_seconds", 1 / 60))
        states = []
        for on_counter, shut, done in zip(placed.tolist(), closed.tolist(), stable, strict=True):
            if done:
                states.append(FINISH)
            elif not complete_only and on_counter:
                states.append("placed")
            elif not complete_only and shut:
                states.append("closed")
            else:
                states.append(None)
        return states

    @cached_property
    def check(self):
        def opened(obs):
            return obs.read("actor/drawer_1/qpos")[:, 0] > 0.19

        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="ready",
            dropped=self.lost,
            process_nodes=(
                CheckNode(name="ready", transitions={"retrieved": self.held, "held": opened, "opened": self.ready}),
                CheckNode(
                    name="opened",
                    transitions={"retrieved": self.held, "held": opened},
                ),
                CheckNode(name="held", progress=0.4, transitions={"retrieved": self.held}),
                CheckNode(
                    name="retrieved",
                    progress=0.6,
                    targets=("placed", "closed", FINISH),
                    transition=self.completion_transition,
                ),
                *(
                    CheckNode(
                        name=state,
                        progress=0.8,
                        targets=(FINISH,),
                        transition=lambda obs: self.completion_transition(obs, complete_only=True),
                    )
                    for state in ("placed", "closed")
                ),
                CheckNode(name=FINISH, progress=1.0, success=True),
            ),
        )
