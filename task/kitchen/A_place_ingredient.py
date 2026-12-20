"""Put the requested ingredient on the chopping board, clear of its handle."""

import json
import math
from functools import cached_property
from typing import NamedTuple

import numpy as np
import shapely
import torch

from plugin.check import FINISH, CheckNode, StepCheckResult
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import (
    ASSETS,
    BOARD_SURFACE,
    COUNTER_SURFACE,
    KitchenCheck,
    planar,
    stable_poses,
    supported,
    touching_fingers,
)


class IngredientLayout(NamedTuple):
    requested: str
    positions: dict[str, tuple[float, float]]
    target_xy: tuple[float, float]
    yaws: dict[str, float]


@task("kitchen.A_place_ingredient", category="kitchen")
class PlaceIngredient(BaseKitchenTask):
    # Keep the detailed visual mesh, with a planar collision surface for resting produce.
    chopping_board_asset = ASSETS / "rigid/kitchen/chopping_board/flat_support.usda"
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    robot_pose = (0.0, 0.67, 0.015, 0.0, 0.0, -0.70710678, 0.70710678)
    food_names = ("tomato", "cucumber")
    counter_top = 0.79705
    board_top = 0.81206187
    # One small patch at each side and depth. +Y is nearer the robot.
    spawn_centers = ((0.335, 0.114), (0.335, -0.084), (-0.335, 0.114), (-0.335, -0.084))

    def __init__(self, *, ingredient=None, region=None, **options):
        super().__init__(**options)
        if ingredient not in (None, *self.food_names):
            raise ValueError("ingredient must be tomato or cucumber")
        if region not in (None, "board", "right", "negative-x"):
            raise ValueError("A1 uses the chopping board excluding the handle area")
        self.ingredient = ingredient
        self.vertices = {}
        for name in self.food_names:
            metadata = json.loads((ASSETS / f"rigid/kitchen/{name}/metadata.json").read_text())
            self.vertices[name] = torch.tensor(metadata["convex_vertices"])
        self.counter_contact = {}
        self.stability = {}

    def episode(self, env):
        return self.episode_at(env)

    def resample_episode(self, rng, layout):
        # Reject overlapping hulls even when both foods share one side of the board.
        centers = rng.sample(self.spawn_centers, len(self.food_names))
        for _ in range(128):
            yaws = {name: math.radians(rng.uniform(-30, 30)) for name in self.food_names}
            positions = {}
            bounds = []
            for food, (x, y) in zip(self.food_names, centers, strict=True):
                c, s = math.cos(yaws[food]), math.sin(yaws[food])
                hull = self.vertices[food][:, :2].numpy() @ np.array([[c, s], [-s, c]])
                low, high = hull.min(0), hull.max(0)
                side = 1 if x > 0 else -1
                edge = -low[0] if side > 0 else high[0]
                px = side * rng.uniform(max(0.303, 0.261 + edge), 0.399)
                py = rng.uniform(y - 0.046, y + 0.046)
                positions[food] = (float(px), py)
                bounds.append((low + (px, py), high + (px, py)))
            (lo, hi), (other_lo, other_hi) = bounds
            if np.any(hi + 0.015 < other_lo) or np.any(other_hi + 0.015 < lo):
                break
        else:
            raise RuntimeError("No separated produce placement")
        requested = self.ingredient or rng.choice(self.food_names)
        target_xy = (
            (rng.uniform(-0.142, -0.105), rng.uniform(0.035, 0.065))
            if requested == "tomato"
            else (rng.uniform(-0.125, -0.110), rng.uniform(0.025, 0.045))
        )
        return IngredientLayout(requested, positions, target_xy, yaws)

    def instruction(self, env_id):
        name = self.episode(env_id).requested
        return (
            f"Pick up the {name} and place it on the chopping board, clear of the handle area. "
            "Keep it off the countertop once lifted. Release it and leave both grippers clear."
        )

    def food_pose(self, env, food, row=None):
        row = row or self.episode(env)
        floor = self.counter_top - self.vertices[food][:, 2].min().item()
        return planar(*row.positions[food], floor + 0.002, row.yaws[food])

    @staticmethod
    def configure_food(prim, stage):
        from pxr import PhysxSchema, Usd, UsdPhysics

        configure_body(prim, stage)
        for body in Usd.PrimRange(prim):
            if body.HasAPI(UsdPhysics.CollisionAPI):
                # The board is only 15 mm thick. Avoid a speculative contact
                # with the worktop through the board while the food settles.
                shape = PhysxSchema.PhysxCollisionAPI.Apply(body)
                shape.CreateContactOffsetAttr(0.0015)
                shape.CreateRestOffsetAttr(0.0)
            if body.HasAPI(UsdPhysics.RigidBodyAPI):
                dynamics = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
                dynamics.CreateSolverPositionIterationCountAttr(16)
                dynamics.CreateSolverVelocityIterationCountAttr(4)

    def build_station(self):
        pads = [f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8)]
        for food in self.food_names:
            self.create_actor(
                name=food,
                type="rigid",
                res_path=str(ASSETS / f"rigid/kitchen/{food}/object.usda"),
                pose=[self.food_pose(env, food) for env in range(self.cfg.scene.num_envs)],
                configure_prim=self.configure_food,
            )
            self.contact_sensor(f"{food}_fingers", food, pads)
            self.contact_sensor(f"{food}_board", food, [BOARD_SURFACE])
            self.track_counter_contact(food)

    def track_counter_contact(self, food):
        from isaaclab.sensors import ContactSensorCfg

        from roboevolve.scene.sensor import SensorCfg

        name = f"{food}_counter"
        fields = ("contact_pos_w", "normal_force_matrix_w_history")
        self.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
        self.create_sensor(
            SensorCfg(
                name=name,
                prim_path=food,
                native_cfg=ContactSensorCfg(
                    prim_path=food,
                    track_contact_points=True,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/" + COUNTER_SURFACE],
                    max_contact_data_count_per_prim=1024,
                    history_length=self.env_builder.world.cfg.decimation,
                ),
                metadata={"observation_fields": fields},
            )
        )

    def clear_history(self, session):
        for env in session.env_ids:
            self.stability.pop((session.world_id, env), None)
            self.counter_contact.pop((session.world_id, env), None)

    def place_station(self, session, rows):
        self.place_rows(
            session,
            ({food: self.food_pose(env, food, row) for food in self.food_names} for env, row in rows.items()),
        )

    def world_vertices(self, pose, name):
        points = self.vertices[name].to(pose)
        return points @ Pose(pose).R.transpose(-2, -1) + pose[:, None, :3]

    def hull_bounds(self, pose, name):
        world = self.world_vertices(pose, name)
        return world.amin(1), world.amax(1)

    @cached_property
    def usable_board(self):
        from pxr import Usd, UsdGeom

        # The scoring boundary always comes from the original board, including the handle.
        stage = Usd.Stage.Open(str(BaseKitchenTask.chopping_board_asset))
        mesh = UsdGeom.Mesh(next(p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)))
        transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        xyz = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        # The board collision mesh is triangulated. Its flat top includes the rounded rim and handle slot.
        faces = xyz[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
        top = faces[faces[:, :, 2].min(axis=1) >= xyz[:, 2].max() - 0.0001]
        surface = shapely.union_all(shapely.polygons(top[:, :, :2]))
        # Exclude the slot and the grip between it and the +X outer edge.
        (slot,) = surface.interiors
        xmin, ymin, _, ymax = slot.bounds
        usable = surface.difference(shapely.box(xmin, ymin, surface.bounds[2], ymax))
        shapely.prepare(usable)
        return usable

    def initial_valid(self, obs):
        valid = []
        for name in self.food_names:
            pose = obs.read(f"actor/{name}/pose")
            starts = pose.new_tensor([self.episode(env).positions[name] for env in obs.env_ids])
            low, _ = self.hull_bounds(pose, name)
            valid.append(
                ((pose[:, :2] - starts).norm(dim=-1) < 0.025) & ((low[:, 2] - self.counter_top).abs() < 0.008)
            )
        return valid[0] & valid[1]

    def in_target(self, pose, name):
        world = self.world_vertices(pose, name)
        footprints = shapely.convex_hull(shapely.multipoints(world[:, :, :2].detach().cpu().numpy()))
        inside = torch.as_tensor(shapely.covers(self.usable_board, footprints), device=pose.device)
        return inside & ((world[:, :, 2].amin(1) - self.board_top).abs() < 0.008)

    def condition(self, obs, phase):
        rows = []
        for name in self.food_names:
            pose = obs.read(f"actor/{name}/pose")
            if phase == "lift":
                low, _ = self.hull_bounds(pose, name)
                value = low[:, 2] > self.counter_top + 0.065
            elif phase == "fell":
                value = pose[:, 2] < self.counter_top - 0.05
            else:
                touching = touching_fingers(obs, name)
                value = touching if phase == "contact" else (
                    self.in_target(pose, name) & ~touching & supported(obs, f"{name}_board")
                )
            selected = pose.new_tensor([self.episode(e).requested == name for e in obs.env_ids]).bool()
            rows.append(selected & value)
        return rows[0] | rows[1]

    def clean_placement_bonus(self, obs):
        world = obs.metadata["world_id"]
        episodes = obs.metadata["episode_ids"]
        bonuses = []
        for row, env in enumerate(obs.env_ids):
            food = self.episode(env).requested
            key = (world, env)
            episode = episodes[env]
            previous, lifted, touched = self.counter_contact.get(key, (episode, False, False))
            if previous != episode:
                lifted, touched = False, False
            if lifted and not touched:
                prefix = f"sensor/{food}_counter"
                points = obs.read(f"{prefix}/contact_pos_w")[row]
                forces = obs.read(f"{prefix}/normal_force_matrix_w_history")[row]
                touched = bool(points.isfinite().all(dim=-1).any() | (forces.abs().sum(dim=-1) > 0).any())
            elif not lifted:
                pose = obs.read(f"actor/{food}/pose")[row : row + 1]
                low, _ = self.hull_bounds(pose, food)
                lifted = bool(low[0, 2] > self.counter_top + 0.008)
            self.counter_contact[key] = (episode, lifted, touched)
            bonuses.append(0.0 if touched else 20.0)
        return bonuses

    @cached_property
    def check(self):
        def fallen(obs):
            return self.condition(obs, "fell")

        def lifted(obs):
            return self.condition(obs, "lift")

        def settled(obs):
            poses = torch.stack([obs.read(f"actor/{self.episode(env).requested}/pose")[i]
                                 for i, env in enumerate(obs.env_ids)])
            return stable_poses(obs, poses[:, None], self.condition(obs, "release"), self.stability,
                                dt=getattr(self, "step_seconds", 1 / 60))

        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="initial",
            dropped=fallen,
            process_check_score=80,
            step_check_score=20,
            step_check=lambda obs: StepCheckResult(points=self.clean_placement_bonus(obs)),
            process_nodes=(
                CheckNode(name="initial", transitions={
                    "place": lifted, "lift": lambda obs: self.condition(obs, "contact"), "contact": self.initial_valid,
                }),
                CheckNode(
                    name="contact",
                    transitions={"place": lifted, "lift": lambda obs: self.condition(obs, "contact")},
                ),
                CheckNode(name="lift", progress=0.3, transitions={"place": lifted}),
                CheckNode(
                    name="place",
                    progress=0.65,
                    transitions={FINISH: settled},
                ),
                CheckNode(name=FINISH, success=True, progress=0.8, score=80.0),
            ),
        )
