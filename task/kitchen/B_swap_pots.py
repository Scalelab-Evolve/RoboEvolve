"""Swap two distinguishable stockpots with one staging trivet."""

import math
from functools import cached_property, partial

import torch

from plugin.check import FINISH, CheckNode
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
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


@task("kitchen.B_swap_pots", category="kitchen")
class SwapPots(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    review_view = ((0.15, 2.22, 1.91), (1.18, 2.29, 0.83))
    pots = ("wide_steel_pot", "teal_shallow_pot")
    burner_xy = ((1.263807, 1.989441), (1.263807, 2.406710))
    counter_top = 0.797042
    trivet_height = 0.031613
    room_asset = ASSETS / "articulation/kitchen/two_burner_room/object.usda"
    # Keep the front chassis clear of the cabinet toe kick at reset.
    # At X=0.54 the contact solver can eject the base into the aisle.
    base_jitter = (0.017, 0.065)
    robot_pose = (0.485, 2.198, 0.015, 0.0, 0.0, 0.0, 1.0)

    @staticmethod
    def upright(pose, tolerance=0.10):
        q = torch.nn.functional.normalize(pose[:, 3:], dim=-1)
        return 1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2) > math.cos(tolerance)

    def __init__(self, *, first=None, **options):
        super().__init__(**options)
        if first not in (None, *self.pots):
            raise ValueError("first must be teal_shallow_pot or wide_steel_pot")
        self.first = first
        self.assignments = {}
        self.release_history = {}

    def sample(self, env, episode):
        return self.episode_at(env, episode)

    def resample_episode(self, rng, layout):
        first = self.first or rng.choice(self.pots)
        starts = dict(zip(self.pots, rng.sample(range(2), 2), strict=True))
        # Keep actor names stable across environments. One large two-handle pot
        # and one narrow pot leave room between the inner loops for both pads.
        models = {self.pots[0]: rng.choice(("wide_steel_pot", "silver_stockpot")), self.pots[1]: self.pots[1]}
        poses = {}
        for name, burner in starts.items():
            pot = POTS[models[name]]
            yaw = math.radians(rng.uniform(-15, 15))
            poses[name] = planar(*self.burner_xy[burner], pot.burner_top[burner] + pot.bottom + 0.003, yaw)
        # A 304 mm trivet cannot fit in the 134 mm strip directly in front of
        # the hob. Reject the projected corners on the two flanking worktops.
        side = rng.choice((-1, 1))
        yaw = math.radians(rng.uniform(-30, 30))
        extent = 0.152 * (math.cos(yaw) + abs(math.sin(yaw))) + 0.004
        x = rng.uniform(0.843 + extent, 1.154)
        edge = 2.568 if side > 0 else 1.819
        y = edge + side * rng.uniform(extent, 0.253)
        poses["trivet"] = planar(x, y, self.counter_top, yaw)
        self.sample_base(rng, layout)
        return first, starts, poses, models

    def pot(self, env, name):
        models = getattr(self, "models", {})
        if env in models:
            return POTS[models[env][name]]
        return POTS[name]

    def build_station(self):
        layouts = [self.sample(env, 0)[2] for env in range(self.cfg.scene.num_envs)]
        self.assignments = {env: row[:2] for env, row in enumerate(self.episodes)}
        self.models = {env: row[3] for env, row in enumerate(self.episodes)}
        for name in layouts[0]:
            self.create_actor(
                name=name,
                type="static" if name == "trivet" else "rigid",
                res_path=pot_path(name) if name == "trivet" else [pot_path(row[3][name]) for row in self.episodes],
                pose=[layout[name] for layout in layouts],
                configure_prim=configure_body if name in self.pots else None,
            )
        for name in self.pots:
            self.track_pot_grasp(name)

    def clear_history(self, session):
        for env in session.env_ids:
            self.release_history.pop((session.world_id, env), None)

    def place_station(self, session, rows):
        for name in self.pots:
            if any(self.models[env][name] != row[3][name] for env, row in rows.items()):
                self.replace_rigid(session, name, [pot_path(row[3][name]) for row in rows.values()],
                                   [row[2][name] for row in rows.values()])
        self.place_rows(session, (row[2] for row in rows.values()))
        self.models.update({env: row[3] for env, row in rows.items()})
        self.assignments.update({env: row[:2] for env, row in rows.items()})

    def instruction(self, env_id):
        if env_id in self.assignments:
            first = self.assignments[env_id][0]
            pot = self.pot(env_id, first).description
        else:
            first, _, _, models = self.sample(env_id, 0)
            pot = POTS[models[first]].description
        return (
            f"Use both arms to move the {pot} onto the trivet first. "
            "Move the other pot onto the empty burner, then move the first pot from the trivet to the remaining burner. "
            "While carrying either pot, keep the other pot on its current support. Do not drop the pots. "
            "After each placement, open both grippers and move them slightly away until they clear the handles. "
            "Leave both pots upright and steady on their swapped burners at the end."
        )

    def moves(self, env):
        first, origins = self.assignments[env]
        second = next(name for name in self.pots if name != first)
        return (
            (first, origins[first], "trivet"),
            (second, origins[second], origins[first]),
            (first, "trivet", origins[second]),
        )

    def support(self, obs, row, name, location):
        trivet = obs.read("actor/trivet/pose")[row].to(obs.read("actor/wide_steel_pot/pose").device)
        if location == "trivet":
            return trivet[:2], trivet[2] + self.trivet_height
        return trivet.new_tensor(self.burner_xy[location]), self.pot(obs.env_ids[row], name).burner_top[location]

    def on_support(self, obs, row, name, location):
        p = obs.read(f"actor/{name}/pose")[row : row + 1]
        xy, top = self.support(obs, row, name, location)
        delta = p[0, :2] - xy
        geometry = self.pot(obs.env_ids[row], name)
        radius = geometry.footprint
        if location == "trivet":
            # The entire round pot bottom must fit on the 29 cm square pad.
            local = Pose(obs.read("actor/trivet/pose")).R[row, :2, :2].to(delta).T @ delta
            inside = bool((local.abs() + radius < 0.145).all())
        else:
            inside = bool(delta.norm() < COOKWARE_BURNER_TOLERANCE)
        up = Pose(p).R[0, :, 2]
        bottom_z = p[0, 2] - geometry.bottom * up[2]
        return bool(
            up[2] > math.cos(COOKWARE_TILT_TOLERANCE) and inside and (bottom_z - top).abs() < COOKWARE_HEIGHT_TOLERANCE
        )

    def held(self, obs, name, row):
        pose = obs.read(f"actor/{name}/pose")
        grasp = contacts_on_opposite_pot_handles(obs, name, pose, **self.pot(obs.env_ids[row], name).contact)
        return bool(grasp[row] & self.upright(pose[row : row + 1], tolerance=math.radians(25))[0])

    def condition(self, obs, *, step, phase):
        released = {name: cookware_released(obs, name) for name in self.pots} if phase == "release" else {}
        result = []
        for row, env in enumerate(obs.env_ids):
            if env not in self.assignments:
                result.append(False)
                continue
            moves = self.moves(env)
            name, origin, goal = moves[step]
            other = next(pot for pot in self.pots if pot != name)
            other_support = (moves[1][1], "trivet", moves[1][2])[step]
            resting = self.on_support(obs, row, other, other_support)
            at_origin = self.on_support(obs, row, name, origin)
            at_goal = self.on_support(obs, row, name, goal)
            z = obs.read(f"actor/{name}/pose")[row, 2]
            if phase == "ready":
                passed = resting and at_origin
            elif phase == "lift":
                _, top = self.support(obs, row, name, origin)
                pose = obs.read(f"actor/{name}/pose")[row : row + 1]
                upright = self.upright(pose, tolerance=math.radians(25))[0]
                passed = resting and upright and z > top + self.pot(env, name).bottom + 0.045
            else:
                passed = resting and at_goal and bool(released[name][row]) and bool(released[other][row])
            result.append(bool(passed))
        return result

    def settled_swap(self, obs):
        released = self.condition(obs, step=2, phase="release")
        on_burners = torch.stack([supported(obs, f"{name}_burner") for name in self.pots]).all(0)
        released = [ok and bool(on_burners[i]) for i, ok in enumerate(released)]
        poses = torch.stack([obs.read(f"actor/{name}/pose") for name in self.pots], dim=1)
        return stable_poses(obs, poses, released, self.release_history, steps=COOKWARE_SETTLE_STEPS,
                            dt=getattr(self, "step_seconds", 1 / 60))

    @cached_property
    def check(self):
        states = (
            "lift_to_trivet",
            "release_on_trivet",
            "lift_second",
            "release_second",
            "retrieve_from_trivet",
            "release_first",
        )
        progress = (0.0, 0.30, 0.45, 0.60, 0.75, 0.90)
        process_nodes = [
            CheckNode(name="ready", transitions={
                states[1]: partial(self.condition, step=0, phase="lift"),
                states[0]: partial(self.condition, step=0, phase="ready"),
            })
        ]
        for index, (state, score) in enumerate(zip(states, progress, strict=True)):
            target = states[index + 1] if index + 1 < len(states) else FINISH
            process_nodes.append(
                CheckNode(
                    name=state,
                    progress=score,
                    transitions={
                        target: self.settled_swap
                        if target == FINISH
                        else partial(
                            self.condition, step=index // 2, phase="release" if index % 2 else "lift"
                        ),
                    },
                )
            )
        process_nodes.append(CheckNode(name=FINISH, progress=1.0, success=True, score=100.0))

        def dropped(obs):
            heights = torch.stack([obs.read(f"actor/{pot}/pose")[:, 2] for pot in self.pots])
            return (heights < self.counter_top - 0.05).any(dim=0)

        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="ready",
            dropped=dropped,
            process_nodes=tuple(process_nodes),
        )
