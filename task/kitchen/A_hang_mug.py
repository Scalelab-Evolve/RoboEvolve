"""Take the upright mug off its coaster and hang it on the two-tier rack."""

import math
from functools import cached_property

import torch

from plugin.check import FINISH, CheckNode
from plugin.tool.check import height_tolerance, stable_pose_window
from roboevolve.observation.utils.values import index_points
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import ASSETS, KitchenCheck


@task("kitchen.A_hang_mug", category="kitchen")
class HangKitchenMug(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    review_view = ((-1.0, 2.95, 1.68), (-1.8, 3.66, 0.95))
    instruction_text = (
        "Take the mug from the coaster and hang it by its handle on a peg of the mug rack. "
        "Release it and leave it hanging steadily with both grippers clear. Do not drop the mug."
    )
    counter_z = 0.79705
    sink_floor = 0.637
    coaster_height = 0.009493
    robot_pose = (-1.645, 2.90, 0.015, 0.0, 0.0, 0.70710678, 0.70710678)

    rack_asset = "040_rack/2"
    rack_height = .365  # Collision bounds of 040_rack/2.
    mug_asset = ASSETS / "rigid/kitchen/mug_side_070/object.usda"
    peg_angles = (-90.0, 30.0, 150.0, 90.0, 210.0, 330.0)
    release_stability_steps = 20
    contact_window_steps = 10

    def instruction(self, env_id):
        return self.instruction_text

    def __init__(self, *, source="coaster", orientation="upright", **options):
        super().__init__(**options)
        self.cfg.observation_keys += ("actor/mug/bbox",)
        if source != "coaster" or orientation != "upright":
            raise ValueError("A2 currently supports an upright mug on the coaster")
        self.stability = {}
        self.rack_rest = {}

    def layout(self, env, episode):
        return self.episode_at(env, episode)

    def resample_episode(self, rng, layout):
        # Place both objects in front of the left shoulder, on either side of one another.
        for _ in range(128):
            x, y = rng.uniform(-2.10, -1.65), rng.uniform(3.54, 3.725)
            rack_x, rack_y = rng.uniform(-2.085, -1.67), rng.uniform(3.61, 3.81)
            yaw = math.radians(rng.uniform(-120, -60))
            rack_yaw = math.radians(rng.uniform(-15, 15))
            c, s = math.cos(rack_yaw), abs(math.sin(rack_yaw))
            dx, dy = 0.105 * c + 0.1142 * s, 0.1142 * c + 0.105 * s
            if abs(x - rack_x) > dx + 0.103 or rack_y - y > dy + 0.098:
                break
        else:
            raise RuntimeError("Unable to separate the coaster from the mug rack")
        coaster_yaw = rng.uniform(-math.pi, math.pi)
        radius, angle = 0.012 * math.sqrt(rng.random()), rng.uniform(-math.pi, math.pi)
        ox, oy = radius * math.cos(angle), radius * math.sin(angle)
        # The support annulus is 15.68 mm along +Y from this mug USD's origin.
        foot_x, foot_y = -math.sin(yaw) * 0.01568, math.cos(yaw) * 0.01568
        return {
            "coaster": [x, y, self.counter_z, 0, 0, math.sin(coaster_yaw / 2), math.cos(coaster_yaw / 2)],
            "mug": [
                x + ox - foot_x,
                y + oy - foot_y,
                self.counter_z + self.coaster_height + 0.001,
                0,
                0,
                math.sin(yaw / 2),
                math.cos(yaw / 2),
            ],
            # The lower front peg faces the aisle.
            "rack": [rack_x, rack_y, self.counter_z, 0, 0, math.sin(rack_yaw / 2), math.cos(rack_yaw / 2)],
        }

    @staticmethod
    def configure_mug(prim, stage):
        from pxr import PhysxSchema, UsdPhysics
        from roboevolve.utils.usd_structure import schema_prims

        configure_body(prim, stage)
        for body in schema_prims(prim, UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateAngularDampingAttr(1.5)

    @staticmethod
    def configure_rack(prim, stage):
        from pxr import PhysxSchema, UsdPhysics
        from roboevolve.utils.usd_structure import schema_prims

        configure_body(prim, stage, fixed=True)
        for body in schema_prims(prim, UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateEnableCCDAttr(False)

    def build_station(self):
        layouts = [self.layout(env, 0) for env in range(self.cfg.scene.num_envs)]
        mug_path = str(self.mug_asset)
        self.mug_info = self.asset_resources.describe_actor("rigid", mug_path)
        self.create_actor(
            name="coaster",
            type="static",
            res_path=str(ASSETS / "rigid/kitchen/coaster/object.usda"),
            scale=(1.5, 1.5, 1.0),
            pose=[row["coaster"] for row in layouts],
        )
        self.create_actor(
            name="rack",
            type="rigid",
            res_path=self.rack_asset,
            configure_prim=self.configure_rack,
            pose=[row["rack"] for row in layouts],
        )
        self.create_actor(
            name="mug",
            type="rigid",
            res_path=mug_path,
            configure_prim=self.configure_mug,
            pose=[row["mug"] for row in layouts],
        )
        mug_body = "mug" + self.mug_info.body_path()
        rack_info = self.asset_resources.describe_actor("rigid", self.rack_asset)
        self.contact_sensor("mug_rack", mug_body, ["rack" + rack_info.body_path()])
        pads = [f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8)]
        self.contact_sensor("mug_fingers", mug_body, pads)

    def clear_history(self, session):
        for env in session.env_ids:
            self.stability.pop((session.world_id, env), None)
            self.rack_rest.pop((session.world_id, env), None)

    def lifted(self, obs):
        return obs.read("actor/mug/bbox")[:, 0, 2] > self.counter_z + self.coaster_height + 0.035

    def peg_segments(self, rack):
        """Measured shaft centerlines from the rack's native collision meshes."""
        yaw = rack.p.new_tensor(self.peg_angles).deg2rad()
        radial = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        height = rack.p.new_tensor((0.0, 0.0, 0.0, 0.130, 0.130, 0.130))
        start = torch.cat((0.009 * radial, (height + 0.165)[:, None]), dim=-1)
        tip = torch.cat((0.111 * radial, (height + 0.189)[:, None]), dim=-1)
        return tuple(points @ rack.R.transpose(-1, -2) + rack.p[:, None] for points in (start, tip))

    def hook_attachment(self, obs):
        """Return distance along each peg piercing the aperture, NaN for a miss."""
        handle = self.functional_pose(obs, "mug", self.mug_info, "hang/handle")
        rack = Pose(obs.read("actor/rack/pose"))
        start, tip = self.peg_segments(rack)
        shaft = tip - start
        normal = handle.R[:, None, :, 2]
        dot = (shaft * normal).sum(-1)
        distance = ((handle.p[:, None] - start) * normal).sum(-1) / dot.masked_fill(dot.abs() < 0.01, 1.0)
        crossing = start + distance[..., None] * shaft
        threaded = (
            (dot.abs() > 0.025)
            & (distance > 0.05)
            & (distance < 1.0)
            & ((crossing - handle.p[:, None]).norm(dim=-1) < 0.012)
        )
        return (distance * shaft.norm(dim=-1)).masked_fill(~threaded, float("nan"))

    def fingers_clear(self, obs):
        return ~self.finger_contacts(obs).any(-1)

    @staticmethod
    def functional_pose(obs, name, info, point):
        index = info.for_env(0).functional_index(point)
        return Pose(index_points(obs.read(f"actor/{name}/point/functional/env"), (slice(None), index)))

    @staticmethod
    def finger_contacts(obs):
        points = obs.read("sensor/mug_fingers/contact_pos_w")
        return points.reshape(len(points), -1, 4, 3).isfinite().all(-1).any(dim=1)

    def released(self, obs):
        attachment = self.hook_attachment(obs)
        threaded = attachment.isfinite()
        contact = obs.read("sensor/mug_rack/contact_pos_w").isfinite().all(-1).flatten(1).any(-1)
        rack = Pose(obs.read("actor/rack/pose"))
        allowance = height_tolerance(self.rack_height / 2, .006)
        standing = (rack.R[:, 2, 2] > 0.99) & ((rack.p[:, 2] - self.counter_z).abs() <= allowance + 1e-7)
        valid = standing & threaded.any(dim=-1) & self.fingers_clear(obs)
        revision = obs.metadata.get("revision")
        passed = torch.zeros_like(valid)
        for row, env in enumerate(obs.env_ids):
            key = (obs.metadata["world_id"], env)
            if not valid[row]:
                self.stability.pop(key, None)
                continue
            # A freely suspended mug can swing about the shaft. Track whether
            # its attachment slides along the peg, rather than its body centre.
            peg = int(threaded[row].nonzero()[0, 0])
            position = float(attachment[row, peg])
            last, count, old_peg, anchor, age = self.stability.get(
                key, (None, 0, peg, position, self.contact_window_steps)
            )
            if peg != old_peg or abs(position - anchor) >= 0.003:
                count, anchor, age = 0, position, self.contact_window_steps
            if revision is None or last != revision:
                count = min(count + 1, self.release_stability_steps)
                age = 0 if contact[row] else min(age + 1, self.contact_window_steps)
            passed[row] = count >= self.release_stability_steps and age < self.contact_window_steps
            self.stability[key] = (revision, count, peg, anchor, age)
        stable = stable_pose_window(
            obs, rack[:], valid, self.rack_rest, steps=self.release_stability_steps, distance=.010, angle_deg=1.
        )
        return passed & valid.new_tensor(stable)

    @cached_property
    def check(self):
        def dropped(obs):
            return obs.read("actor/mug/pose")[:, 2] < self.sink_floor - 0.06

        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="lift",
            dropped=dropped,
            process_nodes=(
                CheckNode(name="lift", transitions={FINISH: self.released, "release": self.lifted}),
                CheckNode(name="release", progress=0.4, transitions={FINISH: self.released}),
                CheckNode(name=FINISH, success=True, progress=1.0),
            ),
        )
