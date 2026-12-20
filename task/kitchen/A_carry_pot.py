"""Carry a stockpot from the east edge of the island to the opposite stove."""

import math
from functools import cached_property

import torch

from plugin.check import FINISH, CheckNode
from roboevolve.scene.actor import configure_body
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import (
    ASSETS,
    COOKWARE_BURNER_TOLERANCE,
    COOKWARE_HEIGHT_TOLERANCE,
    COOKWARE_SETTLE_STEPS,
    COOKWARE_TILT_TOLERANCE,
    POTS,
    KitchenCheck,
    contacts_on_opposite_pot_handles,
    cookware_released,
    planar,
    pot_path,
    stable_poses,
    supported,
)


@task("kitchen.A_carry_pot", category="kitchen")
class CarryPot(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    review_view = ((0.35, 0.8, 2.24), (0.36, 2.2, 0.82))
    instruction_template = (
        "Carry the empty pot from the island to the {burner} burner as seen when facing the stove. "
        "Keep the pot upright and hold one side handle in each hand throughout the transfer. "
        "Release the pot on the burner and leave it upright and steady with both grippers clear "
        "of the handles."
    )
    instruction_text = instruction_template.format(burner="designated")
    # The island spans X [-2.630, -.426], whereas the stove sits on the +X counter.
    room_asset = ASSETS / "articulation/kitchen/two_burner_room/object.usda"
    robot_pose = (0.075, 1.99, 0.015, 0.0, 0.0, 1.0, 0.0)
    island_top = 0.797047
    # Centers of the two support rings, including their independently measured top heights.
    # Facing the stove (+X), the robot has +Y on its left.
    burners = (("right", (1.263807, 1.989441, 0.842438)), ("left", (1.263807, 2.406710, 0.842412)))
    # Preserve the original stockpot lift criterion in the bottom frame.
    lift_bottom_z = 0.915 - POTS["silver_stockpot"].bottom

    @staticmethod
    def upright(pose, tolerance=0.10):
        q = torch.nn.functional.normalize(pose[:, 3:], dim=-1)
        return 1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2) > math.cos(tolerance)


    def held(self, obs):
        pot = obs.read("actor/pot/pose")
        grasp = torch.stack([
            contacts_on_opposite_pot_handles(obs, "pot", pot, **self.pot(env).contact)[i]
            for i, env in enumerate(obs.env_ids)
        ])
        return obs.read("actor/pot/exists") & self.upright(pot, tolerance=0.20) & grasp

    def lifted(self, obs):
        pose = obs.read("actor/pot/pose")
        return (obs.read("actor/pot/exists") & self.upright(pose, tolerance=0.20)
                & (pose[:, 2] - self.bottoms(obs, pose) > self.lift_bottom_z))

    def pot(self, env):
        return POTS[self.episode_at(env)[2]]

    def bottoms(self, obs, pose):
        return pose.new_tensor([self.pot(env).bottom for env in obs.env_ids])

    def burner_surfaces(self, obs, pose):
        return pose.new_tensor([self.target_burner(env)[1] for env in obs.env_ids])


    def placed(self, obs):
        p = obs.read("actor/pot/pose")
        target = self.burner_surfaces(obs, p)
        return (
            obs.read("actor/pot/exists")
            & self.upright(p, tolerance=COOKWARE_TILT_TOLERANCE)
            & ((p[:, :2] - target[:, :2]).norm(dim=-1) < COOKWARE_BURNER_TOLERANCE)
            & ((p[:, 2] - target[:, 2] - self.bottoms(obs, p)).abs() < COOKWARE_HEIGHT_TOLERANCE)
        )

    def released(self, obs):
        return self.placed(obs) & supported(obs, "pot_burner") & cookware_released(obs, "pot")

    def settled_release(self, obs):
        return stable_poses(obs, obs.read("actor/pot/pose")[:, None], self.released(obs),
                            self.release_history, steps=COOKWARE_SETTLE_STEPS,
                            dt=getattr(self, "step_seconds", 1 / 60))

    def initial_valid(self, obs):
        if "scene_layout" in obs.metadata and "actor/pot" not in obs.metadata["scene_layout"]["objects"]:
            return torch.zeros(obs.read("robot/robot/qpos").shape[0], dtype=torch.bool)
        return self.initial_supported(obs)

    def __init__(self, **options):
        super().__init__(**options)
        self.release_history = {}

    def sample_target(self, env, episode):
        return self.episode_at(env, episode)[1]

    def target_burner(self, env):
        return self.sample_target(env, 0)

    def instruction(self, env_id):
        label, _ = self.target_burner(env_id)
        return self.instruction_template.format(burner=label)

    def sample(self, env, episode):
        return self.episode_at(env, episode)[0]

    def resample_episode(self, rng, layout):
        # The two side bands extend toward the stove. The central lane leaves
        # room for the base to turn between the island and the cabinet plinth.
        if not self._explicit_spawn:
            for _ in range(128):
                x = rng.uniform(0.002, 0.44)
                y = rng.uniform(1.58, 2.81)
                if x < 0.205 or y < 1.925 or y > 2.47:
                    layout.robot_poses["robot"] = (x, y, *self.robot_pose[2:])
                    break
            else:
                raise RuntimeError("No free chassis pose beside the stove")
        model = rng.choice(tuple(POTS))
        pot = POTS[model]
        yaw = math.radians(rng.uniform(-15, 15))
        x = rng.uniform(-0.68, -0.578)
        y = rng.uniform(1.805 + pot.handles[0][1] + 0.096, 2.222 - pot.footprint)
        pose = planar(x, y, self.island_top + pot.bottom + 0.002, math.pi + yaw)
        burner = rng.randrange(2)
        label, (bx, by, _) = self.burners[burner]
        return pose, (label, (bx, by, pot.burner_top[burner])), model

    def build_station(self):
        self.create_actor(
            name="pot",
            type="rigid",
            res_path=[pot_path(row[2]) for row in self.episodes],
            pose=[self.sample(env, 0) for env in range(self.cfg.scene.num_envs)],
            configure_prim=configure_body,
        )
        self.track_pot_grasp("pot")

    def clear_history(self, session):
        for env in session.env_ids:
            self.release_history.pop((session.world_id, env), None)

    def place_station(self, session, rows):
        if any(row[2] != self.episodes[env][2] for env, row in rows.items()):
            self.replace_rigid(session, "pot", [pot_path(r[2]) for r in rows.values()], [r[0] for r in rows.values()])
        else:
            self.place_rows(session, ({"pot": row[0]} for row in rows.values()))

    def initial_supported(self, obs):
        p = obs.read("actor/pot/pose")
        starts = p.new_tensor([self.sample(env, 0)[:2] for env in obs.env_ids])
        return (
            obs.read("actor/pot/exists")
            & self.upright(p)
            & ((p[:, :2] - starts).norm(dim=-1) < 0.014)
            & ((p[:, 2] - self.island_top - self.bottoms(obs, p)).abs() < 0.006)
        )

    @cached_property
    def check(self):
        def dropped(obs):
            return obs.read("actor/pot/pose")[:, 2] < self.island_top - 0.05

        def carried(obs):
            return self.lifted(obs) | self.placed(obs)

        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="acquire",
            dropped=dropped,
            process_nodes=(
                CheckNode(name="acquire", transitions={"place": carried, "lift": self.held, "grasp": self.initial_valid}),
                CheckNode(name="grasp", transitions={"place": carried, "lift": self.held}),
                CheckNode(name="lift", progress=0.15, transitions={"place": carried}),
                CheckNode(name="place", progress=0.75, transitions={FINISH: self.settled_release}),
                CheckNode(name=FINISH, progress=1.0, success=True, score=100.0),
            ),
        )
