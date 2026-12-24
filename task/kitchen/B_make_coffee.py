"""Move a countertop mug onto a coaster and pour in instant coffee granules."""

import json
import math
from functools import cached_property
from pathlib import Path

import shapely
import torch

from plugin.check import FINISH, CheckNode
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import (
    ASSETS,
    KitchenCheck,
    hold_steps,
    planar,
    rotate_about,
    stable_poses,
    touching_fingers,
)


@task("kitchen.B_make_coffee", category="kitchen")
class MakeCoffee(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    review_view = ((-1.36, 2.99, 1.65), (-2.0, 3.69, 0.91))
    instruction_text = (
        "Pick up the upright empty mug from the countertop, set it upright on the coaster, and release it. "
        "Take the spoon by its handle from the open glass jar and pour one small scoop of coarse instant "
        "coffee granules, at least 10 granules, into the mug. Keep the mug on the coaster and the "
        "granules in the mug. Return the spoon bowl to the open jar with the handle above the rim, "
        "let go, and leave it steady."
    )
    assets = ASSETS / "rigid/kitchen/coffee"
    mug_library = ASSETS / "rigid/039_mug"
    # Models that retained every test granule across the 60 Hz pour screening.
    retention_tested_mug_ids = (0, 1, 2, 4, 5, 8, 9, 10, 12, 14, 15, 16, 17, 18, 19)
    granule_asset = assets / "coffee_granule/object.usda"
    jar_scale = 1.35
    spoon_scale = 0.58
    coaster_scale = 0.40
    granule_scale = 2.55
    granule_mass_kg = 9.3680969e-6 * granule_scale**3
    granule_volume_ml = 0.01615189 * granule_scale**3
    robot_pose = (-2.0093, 3.1307, -0.010, 0, 0, 0.71131, 0.70288)
    counter_top = 0.79705
    coaster_top = counter_top + 0.0081
    jar_rim = 0.09617 * jar_scale
    jar_center = (0.0, -0.0075 * jar_scale)
    spoon_bowl = (-0.046 * spoon_scale, 0.0, 0.035 * spoon_scale)
    spoon_handle_point = (0.160 * spoon_scale, 0.0, 0.015 * spoon_scale)
    minimum_dose = 10
    dose_hold_seconds = 0.15
    spoon_hold_seconds = 0.4

    def __init__(self, **options):
        super().__init__(**options)
        self.cfg.observation_keys += ("actor/mug/bbox",)
        # Replay a physically settled fill as individual dynamic rigid bodies.
        with (self.assets / "settled_instant_coffee.json").open() as source:
            self.coffee_fill = json.load(source)
        self.granules = tuple(f"coffee_granule_{i:04d}" for i in range(len(self.coffee_fill["granules"])))
        self.mug_ids = tuple(
            ident for ident in self.retention_tested_mug_ids if Path(self.mug_path(ident)).is_file()
        )
        if not self.mug_ids:
            raise FileNotFoundError(f"No B3 retention-tested mugs found in {self.mug_library}")
        self.windows = {}
        self.spoon_rest = {}

    def mug_path(self, ident):
        return str(self.mug_library / str(ident) / "object.usd")

    @cached_property
    def counter_regions(self):
        # Circumscribed radii at the foot of all 15 mugs, the coaster and
        # the scaled jar about its cavity. Leave another 10 mm at every edge.
        return tuple(self.counter_top_polygon.buffer(-radius - 0.010) for radius in (0.080, 0.074, 0.065))

    def resample_episode(self, rng, layout):
        # The arm on the cup side handles the rim. The opposite arm handles the scoop.
        side = rng.choice((-1, 1))
        mug_region, coaster_region, jar_region = self.counter_regions
        for _ in range(96):
            mx = self.robot_pose[0] + side * rng.uniform(0.09, 0.32)
            my = rng.uniform(3.68, 3.84)
            cx = self.robot_pose[0] + side * rng.uniform(0.015, 0.138)
            cy = rng.uniform(3.548, 3.687)
            jx = self.robot_pose[0] - side * rng.uniform(0.132, 0.292)
            jy = rng.uniform(3.57, 3.756)
            if (
                math.hypot(mx - cx, my - cy) > 0.165
                and math.hypot(jx - cx, jy - cy) > 0.182
                and shapely.contains_xy(mug_region, mx, my)
                and shapely.contains_xy(coaster_region, cx, cy)
                and shapely.contains_xy(jar_region, jx, jy)
            ):
                break
        else:
            raise RuntimeError("No clear coffee arrangement")
        mug_yaw = math.radians(rng.uniform(-75, 5))
        scoop = math.radians(rng.uniform(-42, 15))
        if side == 1:
            mug_yaw = math.pi - mug_yaw
            scoop = math.pi - scoop
        # Preserve the coaster and mug draws for existing episode seeds.
        rng.uniform(-math.pi, math.pi)
        # The cavity is not axisymmetric. Rotate the entire pre-settled assembly together.
        jar = rotate_about(planar(jx, jy - self.jar_center[1], self.counter_top, 0), (jx, jy), scoop)
        coaster = planar(cx, cy, self.counter_top, rng.uniform(-math.pi, math.pi))
        return rng.choice(self.mug_ids), (mx, my), mug_yaw, jar, coaster

    def cup_arm(self, env):
        return "left" if self.mug_position(env, 0)[0] < self.robot_pose[0] else "right"


    def sample_mug(self, env, episode):
        return self.episode_at(env, episode)[0]

    def active_mug(self, world, env):
        return self.sample_mug(env, 0)

    def mug_position(self, env, episode):
        return self.episode_at(env, episode)[1]

    def mug_start(self, ident, env=0, episode=0, row=None):
        _, (mx, my), yaw, *_ = row or self.episode_at(env, episode)
        datum = self.mug_geometry[ident]["foot"]
        x, y, z = datum
        return [
            mx - x * math.cos(yaw) + y * math.sin(yaw),
            my - x * math.sin(yaw) - y * math.cos(yaw),
            self.counter_top + 0.001 - z,
            0.0,
            0.0,
            math.sin(yaw / 2),
            math.cos(yaw / 2),
        ]

    def coffee_layout(self, row=None):
        _, _, _, jar, coaster = row or self.episode_at(0)
        angle = 2 * math.atan2(jar[5], jar[6])

        def from_jar(pose):
            xyz = [jar[i] + pose[i] for i in range(3)]
            return rotate_about([*xyz, *pose[3:]], jar[:2], angle)

        poses = {"jar": jar, "spoon": from_jar(self.coffee_fill["spoon"]), "coaster": coaster}
        poses.update((name, from_jar(pose)) for name, pose in zip(self.granules, self.coffee_fill["granules"], strict=True))
        return poses

    @staticmethod
    def configure_granule(prim, stage):
        from pxr import UsdPhysics

        UsdPhysics.MassAPI(prim).CreateMassAttr(MakeCoffee.granule_mass_kg)

    def build_station(self):
        layouts = [self.coffee_layout(row) for row in self.episodes]
        envs = range(self.cfg.scene.num_envs)
        self.mug_geometry = {}
        initial_ids = [self.sample_mug(env, 0) for env in envs]
        info = self.asset_resources.describe_actor("rigid", [self.mug_path(ident) for ident in initial_ids])
        for ident, entry in zip(initial_ids, info.entries):
            self.register_mug(ident, entry.metadata, entry.bbox[1, 2])
        self.create_actor(
            name="mug",
            type="rigid",
            res_path=[self.mug_path(ident) for ident in initial_ids],
            pose=[self.mug_start(ident, env) for env, ident in enumerate(initial_ids)],
            configure_prim=configure_body,
        )
        for name, asset, kind, scale in (
            ("jar", "D00444", "static", self.jar_scale),
            ("coaster", "D00970", "static", self.coaster_scale),
            ("spoon", "D00978", "rigid", self.spoon_scale),
        ):
            self.create_actor(
                name=name,
                type=kind,
                res_path=str(self.assets / asset / "object.usda"),
                configure_prim=configure_body if name == "spoon" else None,
                scale=(scale,) * 3,
                pose=[layout[name] for layout in layouts],
                # The spoon starts inside the open jar. Skip only the layout
                # overlap check for that pair. PhysX still simulates contact.
                collision_exclusions=("jar",) if name == "spoon" else (),
            )
        # The settled fill already contains physical contacts. Declare the
        # fixed starting poses directly and leave contact resolution to PhysX.
        granule_scale = (self.granule_scale,) * 3
        for name in self.granules:
            granule = self.create_actor(
                name,
                actor_type="rigid",
                ref_or_path=self.granule_asset,
                frame="env",
                scale=granule_scale,
                configure_prim=self.configure_granule,
                pose=[layout[name] for layout in layouts],
            )
            granule.native_cfg.spawn.scale = granule_scale
        pads = [f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8)]
        self.contact_sensor("mug_fingers", "mug" + info.body_path(), pads)
        spoon = self.asset_resources.describe_actor("rigid", str(self.assets / "D00978/object.usda"))
        self.contact_sensor("spoon_fingers", "spoon" + spoon.body_path(allow_root=True), pads)

    def register_mug(self, ident, metadata, height):
        points = metadata["points"]
        support = torch.tensor(points["functional"][1]["matrix"])
        # The two opposite X-side rim annotations locate the cup body center.
        sides = torch.tensor([points["contact"][index]["matrix"] for index in (4, 10)])
        center = sides[:, :2, 3].mean(dim=0)
        rim_radius = (sides[0, :2, 3] - sides[1, :2, 3]).norm() / 2
        self.mug_geometry[ident] = {
            "support": support.tolist(),
            "foot": support[:3, 3].tolist(),
            "center": center.tolist(),
            "top": float(height),
            "rim_radius": float(rim_radius),
        }

    def mug_data(self, obs, key):
        return obs.read("actor/mug/pose").new_tensor(
            [self.mug_geometry[self.active_mug(self._bound_world_id, env)][key] for env in obs.env_ids]
        )

    def on_counter(self, obs):
        mug = Pose(obs.read("actor/mug/pose"))
        base = mug.p + (mug.R @ self.mug_data(obs, "foot")[..., None]).squeeze(-1)
        return (
            (
                (base[:, :2] - base.new_tensor([self.mug_position(env, 0) for env in obs.env_ids])).norm(
                    dim=-1
                )
                < 0.025
            )
            & ((base[:, 2] - self.counter_top).abs() < 0.005)
            & (mug.R[:, 2, 2] > 0.99)
        )

    def mug_fingers(self, obs):
        points = obs.read("sensor/mug_fingers/contact_pos_w")
        pads = points.reshape(len(points), -1, 2, 2, 3).isfinite().all(-1).any(1)
        return torch.stack([pads[i, int(self.cup_arm(env) == "right")] for i, env in enumerate(obs.env_ids)])

    def coaster_surface(self, obs, reference):
        coaster = Pose(obs.read("actor/coaster/pose").to(reference))
        return coaster.p + (self.coaster_top - self.counter_top) * coaster.R[:, :, 2]

    def on_coaster(self, obs):
        mug = Pose(obs.read("actor/mug/pose"))
        foot = self.mug_data(obs, "foot")
        foot[:, :2] = self.mug_data(obs, "center")
        base = mug.p + (mug.R @ foot[..., None]).squeeze(-1)
        error = base - self.coaster_surface(obs, base)
        upright = mug.R[:, 2, 2]
        # A slightly tilted cup first touches the coaster at the edge of its foot.
        edge_drop = self.mug_data(obs, "rim_radius") * (1 - upright.square()).clamp_min(0).sqrt()
        return (
            (error[:, :2].norm(dim=-1) < 0.014) & ((error[:, 2] - edge_drop).abs() <= 0.010) & (upright > 0.99)
        )

    def released(self, obs):
        return self.on_coaster(obs) & ~touching_fingers(obs, "mug")

    def clear_history(self, session):
        for env in session.env_ids:
            self.windows.get(session.world_id, {}).pop(env, None)
            self.spoon_rest.pop((session.world_id, env), None)

    def place_station(self, session, rows):
        self.place_rows(session, (self.coffee_layout(row) for row in rows.values()))
        ids = [row[0] for row in rows.values()]
        for ident in set(ids) - self.mug_geometry.keys():
            info = self.asset_resources.describe_actor("rigid", self.mug_path(ident))
            self.register_mug(ident, info.metadata, info.bbox[1, 2])
        poses = torch.tensor([self.mug_start(row[0], row=row) for row in rows.values()])
        interaction = session.tools("interaction")
        if any(row[0] != self.episodes[env][0] for env, row in rows.items()):
            result = interaction.replace_actor(
                name="mug",
                actor_type="rigid",
                res_path=[self.mug_path(i) for i in ids],
                pose=poses,
                configure_prim=configure_body,
            )
        else:
            result = interaction.place_authored(poses={"mug": poses})
        if not result:
            raise RuntimeError(result.reason)

    @staticmethod
    def local_contents(obs, receiver, actors):
        frame = Pose(obs.read(f"actor/{receiver}/pose"))
        centers = torch.stack([obs.read(f"actor/{name}/pose")[:, :3] for name in actors], dim=1)
        return (centers.to(frame.p) - frame.p[:, None]) @ frame.R

    def on_spoon(self, obs):
        positions = self.local_contents(obs, "spoon", self.granules)
        delta = positions - positions.new_tensor(self.spoon_bowl)
        return (delta[:, :, :2].norm(dim=-1) < 0.020) & (delta[:, :, 2].abs() < 0.018)

    def loaded(self, obs):
        return self.on_spoon(obs).sum(1) >= self.minimum_dose

    def spoon_in_jar(self, obs):
        spoon = Pose(obs.read("actor/spoon/pose"))
        jar = obs.read("actor/jar/pose").to(spoon.p)
        bowl = spoon.p + spoon.R @ spoon.p.new_tensor(self.spoon_bowl)
        center = jar[:, :2] + Pose(jar).R[:, :2, :2] @ jar.new_tensor(self.jar_center)
        handle = spoon.p + spoon.R @ spoon.p.new_tensor(self.spoon_handle_point)
        return (
            ((bowl[:, :2] - center).norm(dim=-1) < 0.030)
            & (bowl[:, 2] - jar[:, 2] > 0.020)
            & (bowl[:, 2] - jar[:, 2] < self.jar_rim)
            & (handle[:, 2] - jar[:, 2] > self.jar_rim + 0.004)
        )


    def scoop_in_cup_frame(self, obs):
        mug = Pose(obs.read("actor/mug/pose"))
        spoon = Pose(obs.read("actor/spoon/pose").to(mug.p))
        return Pose.from_matrix(
            torch.linalg.solve(mug.to_transformation_matrix(), spoon.to_transformation_matrix())
        )


    def tipped(self, obs):
        scoop = self.scoop_in_cup_frame(obs)
        bowl = scoop.p + scoop.R @ scoop.p.new_tensor(self.spoon_bowl)
        radius = (bowl[:, :2] - self.mug_data(obs, "center")).norm(dim=-1)
        clearance = bowl[:, 2] - self.mug_data(obs, "top")
        return (
            (radius < self.mug_data(obs, "rim_radius"))
            & (clearance > -0.010)
            & (clearance < 0.140)
            & (scoop.R[:, 2, 2] < 0.75)
        )

    def inside_mug(self, obs):
        positions = self.local_contents(obs, "mug", self.granules)
        center = self.mug_data(obs, "center")
        radius = self.mug_data(obs, "rim_radius") - 0.004
        bottom = self.mug_data(obs, "foot")[:, 2]
        top = self.mug_data(obs, "top")
        return (
            ((positions[:, :, :2] - center[:, None]).norm(dim=-1) < radius[:, None])
            & (positions[:, :, 2] > bottom[:, None] + 0.003)
            & (positions[:, :, 2] < top[:, None] - 0.002)
        )

    def received_dose_ml(self, obs):
        return (self.inside_mug(obs) & ~self.on_spoon(obs)).sum(1) * self.granule_volume_ml

    def dose_retained(self, obs):
        released = self.released(obs)
        if not released.any():
            for env in obs.env_ids:
                self.windows.get(obs.metadata["world_id"], {}).pop(env, None)
            return released
        inside = self.inside_mug(obs) & ~self.on_spoon(obs) & released[:, None]
        revision = obs.metadata.get("revision")
        world = self.windows.setdefault(obs.metadata["world_id"], {})
        result = []
        required = hold_steps(self.dose_hold_seconds, obs.metadata["control_dt"])
        for row, env in enumerate(obs.env_ids):
            last, count = world.get(env, (None, None))
            if count is None:
                count = torch.zeros_like(inside[row], dtype=torch.long)
            if revision is None or last != revision:
                count = count + 1
            count = torch.where(inside[row], count, 0)
            world[env] = revision, count
            stable = count > required
            result.append(stable.sum() >= self.minimum_dose)
        return torch.stack(result)

    def served(self, obs):
        poses = torch.stack([obs.read(f"actor/{name}/pose") for name in ("spoon", "mug")], 1)
        valid = self.dose_retained(obs) & self.spoon_in_jar(obs) & ~touching_fingers(obs, "spoon")
        valid &= ~touching_fingers(obs, "mug")
        # The granules compact slowly under the spoon. Require both objects
        # to stay within tolerance over the most recent hold interval.
        return stable_poses(obs, poses, valid, self.spoon_rest,
                            steps=1 + hold_steps(self.spoon_hold_seconds, obs.metadata["control_dt"]))

    @cached_property
    def check(self):
        def lost(obs):
            return obs.read("actor/mug/pose")[:, 2] < self.counter_top - 0.09

        def removed(obs):
            mug = Pose(obs.read("actor/mug/pose"))
            return (
                (obs.read("actor/mug/bbox")[:, 0, 2] > self.counter_top + 0.030)
                & (mug.R[:, 2, 2] > 0.93)
            )

        def lifted(obs):
            raised = obs.read("actor/spoon/pose")[:, 2] > self.counter_top + self.jar_scale * 0.1025 + 0.025
            return raised & self.released(obs) & self.loaded(obs) if raised.any() else raised

        def placed(obs):
            return self.released(obs) & self.spoon_in_jar(obs)

        def poured(obs):
            tipping = self.released(obs) & self.tipped(obs)
            if tipping.any():
                # An empty spoon over an empty mug proves no transfer.
                tipping &= self.loaded(obs) | (self.received_dose_ml(obs) > 0)
            return tipping

        # The measured dose can arrive between observations of the spoon.
        # Its retention window always requires the mug to remain on the coaster.
        transfer = {"return_spoon": self.dose_retained, "dose": poured, "tip": lifted}
        mug = {**transfer, "pick_spoon": placed, "set_down": removed}
        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="setup",
            dropped=lost,
            process_nodes=(
                CheckNode(name="setup", transitions={**mug, "take_mug": lambda o: o.read("actor/mug/bbox")[:, 0, 2] > self.counter_top + .010}),
                CheckNode(name="take_mug", transitions=mug, progress=0.15),
                CheckNode(name="set_down", transitions={**transfer, "pick_spoon": placed}, progress=0.36),
                CheckNode(name="pick_spoon", transitions=transfer, progress=0.55),
                CheckNode(name="tip", transitions={"return_spoon": self.dose_retained, "dose": poured}, progress=0.72),
                CheckNode(name="dose", transitions={"return_spoon": self.dose_retained}, progress=0.79),
                CheckNode(name="return_spoon", transitions={FINISH: self.served}, progress=0.85),
                CheckNode(name=FINISH, success=True, progress=1.0),
            ),
        )
