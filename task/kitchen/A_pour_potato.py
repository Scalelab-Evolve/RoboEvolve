"""A5. Pour a potato into the black bowl of peas on the kitchen island."""

import math
from functools import cached_property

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
    optional_field,
    stable_poses,
    touching_fingers,
)


def local_contents(obs, receiver, ingredients):
    """Ingredient centers in the receiver's current frame, [env, item, xyz]."""
    import torch

    from roboevolve.utils.pose import Pose

    frame = Pose(obs.read(f"actor/{receiver}/pose"))
    centers = torch.stack([obs.read(f"actor/{name}/pose")[:, :3] for name in ingredients], dim=1)
    return (centers - frame.p[:, None]) @ frame.R


@task("kitchen.A_pour_potato", category="kitchen")
class PourYolk(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    instruction_text = (
        "Pour the potato from its bowl into the bowl of peas. Keep the potato and peas from "
        "touching the robot, countertop or floor throughout. Release the empty bowl on the countertop "
        "and leave the filled bowl on the chopping board. Leave both bowls and their contents stable."
    )
    board_top = 0.81206
    counter_top = 0.79705
    counter_surface = COUNTER_SURFACE
    room_floor = "room/Scene/model_05kitchen/body/E_MMMMMM_5443063/P_1348d5f4ec7c89f7"
    board_surface = BOARD_SURFACE
    peas = tuple(f"pea_{index:03d}" for index in range(200))
    finger_links = tuple(f"{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8))
    gripper_links = ("fl_link6", "fr_link6", *finger_links)
    food_groups = ("potato", "peas")
    grip_contact_fields = ("contact_pos_w", "normal_force_matrix_w_history")
    pea_scales = ((1.0, 1.0, 1.0), (0.96, 0.98, 1.0), (1.03, 1.0, 0.97))
    potato_scale = 0.44  # 53 mm long in the 117 mm source opening.
    robot_pose = (0, 0.85, 0.015, 0, 0, -0.70710678, 0.70710678)
    # With the head's 640 x 480 calibration, the near edge of its footprint
    # at board height is y=0.206 m. The two zones clear the rim and handle hole.
    bowl_center_ranges = (
        ((0.046, 0.005), (0.108, 0.105)),
        ((-0.171, 0.005), (-0.102, 0.105)),
    )
    bowl_bounds = {
        "potato_bowl": ((-0.061, -0.061, 0.0), (0.061, 0.061, 0.050)),
        "pea_bowl": ((-0.071, -0.071, 0.0), (0.071, 0.071, 0.065)),
    }

    def instruction(self, env_id):
        return self.instruction_text

    def __init__(self, **options):
        super().__init__(**options)
        self.cfg.observation_keys += (
            "sensor/potato_bowl_support/contact_pos/env",
            "sensor/pea_bowl_support/contact_pos/env",
        )
        self.windows = {}
        self.receiver_homes = {}
        self.home_positions = {}
        self.food_touch_episodes = {}

    # 002_bowl: measured outside radius, lip height, inner floor and opening.
    # The pea receiver keeps its own measured profile and support sensor.
    sources = {
        0: (0.0601, 0.0478, 0.0030, 0.0566),
        1: (0.0556, 0.04585, 0.0032, 0.0523),
        2: (0.0599, 0.0476, 0.0032, 0.0566),
        6: (0.0601, 0.04681, 0.0050, 0.0566),
    }

    def layout(self, env, episode=0):
        return self.episode_at(env, episode)[0]

    def resample_episode(self, rng, layout):
        bowls = rng.sample(tuple(self.bowl_bounds), len(self.bowl_bounds))
        source = rng.choice(tuple(self.sources))
        plane = self.sampler(rng)
        for name, position_range in zip(bowls, self.bowl_center_ranges, strict=True):
            plane.add_asset(
                name,
                self.bowl_bounds[name],
                position_range=position_range,
                yaw_range=(-0.38, 0.38),
                z_offset=self.board_top + 0.001,
            )
        poses = {name: pose[0].tolist() for name, pose in plane.randomize().poses.items()}

        def contents(bowl, x, y, z):
            center = poses[bowl]
            return [center[0] + x, center[1] + y, center[2] + z, 0, 0, 0, 1]

        poses["potato"] = contents("potato_bowl", 0.002, -0.001, 0.009)
        poses.update(self.scatter_peas(poses["pea_bowl"], rng))
        return poses, source

    def scatter_peas(self, receiver, rng):
        # Sample a volume across the entire opening, with clearance between
        # seeds. Gravity, the cavity and pea contacts determine the final bed.
        points = []
        for _ in range(10000):
            z = rng.uniform(0.025, 0.079)
            # Inner radius at this height, less the maximum pea radius.
            radius = min(0.0675, 0.059 + 0.27 * (z - 0.025)) - 0.0048
            azimuth = rng.uniform(-math.pi, math.pi)
            r = radius * math.sqrt(rng.uniform(0.0, 1.0))
            xyz = (r * math.cos(azimuth), r * math.sin(azimuth), z)
            if all(math.dist(xyz, other) >= 0.0095 for other in points):
                points.append(xyz)
                if len(points) == len(self.peas):
                    break
        if len(points) != len(self.peas):
            raise RuntimeError(f"Could not scatter all {len(self.peas)} non-overlapping peas")
        return {
            name: [receiver[0] + x, receiver[1] + y, receiver[2] + z, 0, 0, 0, 1]
            for name, (x, y, z) in zip(self.peas, points, strict=True)
        }

    def build_station(self):
        from pxr import Usd, UsdPhysics

        robot_stage = Usd.Stage.Open(str(self.robot_cfgs[0].asset_path))
        root = robot_stage.GetDefaultPrim()
        env = "{ENV_REGEX_NS}/"
        links = "robot/Embodies/aloha_agilex/Links/"
        fingers = [links + link for link in self.finger_links]
        grippers = [env + links + link for link in self.gripper_links]
        forbidden = [
            env + "robot/" + str(prim.GetPath().MakeRelativePath(root.GetPath()))
            for prim in Usd.PrimRange(root)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() not in self.gripper_links
        ]
        forbidden += [
            env + self.counter_surface,
            env + self.room_floor,
            "/World/defaultGroundPlane/geometry/mesh",
        ]
        layouts = [self.layout(i) for i in range(self.cfg.scene.num_envs)]
        self.source_ids = [row[1] for row in self.episodes]
        self.home_positions = {env: row["potato_bowl"][:3] for env, row in enumerate(layouts)}
        self.receiver_homes = {env: row["pea_bowl"] for env, row in enumerate(layouts)}
        pea_scales = {name: self.pea_scales[i % 3] for i, name in enumerate(self.peas)}
        for name in layouts[0]:
            if name == "pea_bowl":
                path = str(ASSETS / "rigid/kitchen/black_flour_bowl/object.usda")
            elif name == "potato_bowl":
                path = [f"002_bowl/{i}" for i in self.source_ids]
            elif name == "potato":
                path = "069_vagetable/0"
            else:
                path = str(ASSETS / "rigid/kitchen/pea/object.usda")
            receiver = "potato_bowl" if name == "potato" else "pea_bowl"
            exclusions = ("chopping_board",) if name.endswith("_bowl") else (receiver,)
            self.create_actor(
                name=name,
                type="rigid",
                res_path=path,
                scale=(self.potato_scale,) * 3 if name == "potato" else pea_scales.get(name, (1.0,) * 3),
                collision_exclusions=exclusions,
                pose=[row[name] for row in layouts],
                configure_prim=configure_body,
            )
            if name.endswith("_bowl"):
                surfaces = [self.board_surface]
                if name == "potato_bowl":
                    surfaces.append(self.counter_surface)
                body = name + self.asset_resources.describe_actor("rigid", path).body_path()
                self.contact_sensor(f"{name}_support", body, surfaces)
                if name == "potato_bowl":
                    self.contact_sensor("potato_bowl_fingers", body, fingers)
        # Peas have their rigid body at the actor root; the potato has a nested body.
        potato_body = "potato" + self.asset_resources.describe_actor("rigid", "069_vagetable/0").body_path()
        for name, body in zip(self.food_groups, (potato_body, r"pea_[0-9][0-9][0-9]"), strict=True):
            self.add_food_contact_sensor(
                f"{name}_forbidden", body, forbidden, history=self.env_builder.world.cfg.decimation
            )
            self.add_food_contact_sensor(
                f"{name}_grippers", body, grippers, history=self.env_builder.world.cfg.decimation
            )

    def add_food_contact_sensor(self, name, body, targets, *, history=0):
        from isaaclab.sensors import ContactSensorCfg

        from roboevolve.scene.sensor import SensorCfg

        fields = self.grip_contact_fields if history else ("contact_pos_w",)
        self.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
        self.create_sensor(
            SensorCfg(
                name=name,
                prim_path=body,
                native_cfg=ContactSensorCfg(
                    prim_path=body,
                    track_contact_points=True,
                    filter_prim_paths_expr=targets,
                    max_contact_data_count_per_prim=256,
                    history_length=history,
                ),
                metadata={"observation_fields": fields},
            )
        )

    def clear_history(self, session):
        for env in session.env_ids:
            self.windows.pop((session.world_id, env), None)
            self.food_touch_episodes.pop((session.world_id, env), None)

    def place_station(self, session, rows):
        if any(self.source_ids[env] != model for env, (_, model) in rows.items()):
            self.replace_rigid(session, "potato_bowl", [f"002_bowl/{m}" for _, m in rows.values()],
                               [poses["potato_bowl"] for poses, _ in rows.values()])
        self.place_rows(session, (poses for poses, _ in rows.values()))
        for env, (row, model) in rows.items():
            self.source_ids[env] = model
            self.home_positions[env] = row["potato_bowl"][:3]
            self.receiver_homes[env] = row["pea_bowl"]

    def cavity(self, obs, bowl, names):
        centers = local_contents(obs, bowl, names)
        if names == ("potato",):
            # 069_vagetable/0 has its origin at the base of its 83.71 mm AABB.
            item = Pose(obs.read("actor/potato/pose"))
            frame = Pose(obs.read(f"actor/{bowl}/pose"))
            axis = frame.R.transpose(1, 2) @ item.R[:, :, 2:3]
            centers = centers + axis.transpose(1, 2) * (0.04186 * self.potato_scale)
        z = centers[:, :, 2]
        if bowl == "pea_bowl":
            # Conservative inner-wall profile from horizontal mesh sections.
            heights = z.new_tensor([0.004, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.065])
            radii = z.new_tensor([0.000, 0.022, 0.033, 0.049, 0.0554, 0.059, 0.0609, 0.064, 0.0657, 0.0675])
            hi = torch.searchsorted(heights, z.contiguous()).clamp(1, len(heights) - 1)
            fraction = ((z - heights[hi - 1]) / (heights[hi] - heights[hi - 1])).clamp(0, 1)
            radius = torch.lerp(radii[hi - 1], radii[hi], fraction)
            floor, rim = 0.004, self.receiver_mouth[2]
        else:
            ids = getattr(self, "source_ids", None)
            geometry = z.new_tensor([self.sources[ids[env] if ids else 0] for env in obs.env_ids])
            _, rim, floor, opening = geometry.split(1, dim=1)
            radius = 0.044 + (opening - 0.044) * ((z - floor) / (rim - floor)).clamp(0, 1)
        if bowl == "pea_bowl" and names == ("potato",):
            # The centre may rest above the rim on peas. Require part of the
            # potato below the rim, with its centre over the actual opening.
            extents = z.new_tensor([0.060, 0.03872, 0.04186]) * self.potato_scale
            half_height = ((frame.R.transpose(1, 2) @ item.R)[:, 2].abs() * extents).sum(-1)
            return (z > floor) & (z < rim + half_height[:, None]) & (centers[:, :, :2].norm(dim=-1) < radius)
        return (z > floor) & (z < rim) & (centers[:, :, :2].norm(dim=-1) < radius)

    def potato_in_receiver(self, obs):
        return self.cavity(obs, "pea_bowl", ("potato",))[:, 0]

    def peas_present(self, obs):
        return self.cavity(obs, "pea_bowl", self.peas).all(-1)

    def source_loaded(self, obs):
        return self.cavity(obs, "potato_bowl", ("potato",))[:, 0]

    def grasped(self, obs):
        source = obs.read("actor/potato_bowl/pose")
        lifted = source[:, 2] > self.board_top + 0.025
        points = optional_field(obs, "sensor/potato_bowl_fingers/contact_pos_w")
        if points is None:
            return lifted
        pads = points.reshape(len(points), -1, 2, 2, 3).isfinite().all(-1).any(dim=1)
        return lifted | pads.all(-1).any(-1)

    def at_home(self, obs, name, homes):
        bowl = Pose(obs.read(f"actor/{name}/pose"))
        home = bowl.p.new_tensor([homes[e][:3] for e in obs.env_ids])
        return (
            ((bowl.p[:, :2] - home[:, :2]).norm(dim=-1) < 0.025)
            & ((bowl.p[:, 2] - home[:, 2]).abs() < 0.006)
            & (bowl.R[:, 2, 2] > 0.97)
        )

    def on_surface(self, obs, bowl, height):
        points = obs.read(f"sensor/{bowl}_support/contact_pos/env")
        heights = points[..., 2].flatten(1)
        return ((heights - height).abs() < 0.006).any(-1)

    def delivered(self, obs):
        return self.potato_in_receiver(obs) & ~self.source_loaded(obs)

    def put_down(self, obs):
        pose = Pose(obs.read("actor/potato_bowl/pose"))
        return (self.on_surface(obs, "potato_bowl", self.counter_top)
                & (pose.R[:, 2, 2] > 0.97) & ~touching_fingers(obs, "potato_bowl"))

    def returned(self, obs):
        valid = (
            self.put_down(obs)
            & self.on_surface(obs, "pea_bowl", self.board_top)
            & (Pose(obs.read("actor/pea_bowl/pose")).R[:, 2, 2] > 0.97)
            & self.delivered(obs)
            & self.peas_present(obs)
        )
        poses = torch.stack([obs.read(f"actor/{name}/pose") for name in ("potato_bowl", "pea_bowl", "potato")], 1)
        return poses.new_tensor(stable_poses(obs, poses, valid, self.windows, distance=0.005, alignment=0.999,
                                             dt=getattr(self, "step_seconds", 1 / 60)), dtype=torch.bool)

    def clean_handling_bonus(self, obs):
        world = obs.metadata["world_id"]
        episodes = obs.metadata["episode_ids"]
        keys = tuple((world, env) for env in obs.env_ids)
        clean = [
            self.food_touch_episodes.get(key) != episodes[env]
            for key, env in zip(keys, obs.env_ids, strict=True)
        ]
        if any(clean):
            fields = tuple(
                f"sensor/{name}_{group}/{field}"
                for name in self.food_groups
                for group in ("grippers", "forbidden")
                for field in self.grip_contact_fields
            )
            try:
                values = obs.read(fields)
            except KeyError:
                # Missing violation history cannot prove clean handling. Keep
                # the outcome check available without awarding the bonus.
                self.food_touch_episodes.update({key: episodes[key[1]] for key in keys})
                return [0.0] * len(keys)
            touching = torch.stack(
                [
                    (
                        values[field].isfinite().all(dim=-1)
                        if field.endswith("contact_pos_w")
                        else (values[field].abs().sum(dim=-1) > 0)
                    )
                    .flatten(1)
                    .any(dim=-1)
                    for field in fields
                ]
            ).any(dim=0)
            for row, (key, env, touched) in enumerate(zip(keys, obs.env_ids, touching.tolist(), strict=True)):
                if touched:
                    self.food_touch_episodes[key] = episodes[env]
                    clean[row] = False
        return [20.0 if passed else 0.0 for passed in clean]

    def food_dropped(self, obs):
        poses = obs.read(tuple(f"actor/{food}/pose" for food in ("potato", *self.peas)))
        heights = torch.stack([pose[:, 2] for pose in poses.values()])
        return (heights < self.counter_top - 0.06).any(dim=0)

    @cached_property
    def check(self):
        def setup(obs):
            return (
                self.at_home(obs, "potato_bowl", self.home_positions)
                & self.at_home(obs, "pea_bowl", self.receiver_homes)
                & self.on_surface(obs, "potato_bowl", self.board_top)
                & self.on_surface(obs, "pea_bowl", self.board_top)
                & self.source_loaded(obs)
                & self.peas_present(obs)
            )

        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state="source",
            dropped=self.food_dropped,
            process_check_score=80,
            step_check_score=20,
            step_check=lambda obs: StepCheckResult(points=self.clean_handling_bonus(obs)),
            process_nodes=(
                CheckNode(name="source", transitions={"return_bowl": self.delivered, "transfer": self.grasped, "grasp": setup}),
                CheckNode(name="grasp", transitions={"return_bowl": self.delivered, "transfer": self.grasped}),
                CheckNode(name="transfer", progress=0.5, transitions={"return_bowl": self.delivered}),
                CheckNode(
                    name="return_bowl",
                    progress=0.7,
                    transitions={"stabilize": lambda obs: self.put_down(obs) & self.delivered(obs)},
                ),
                CheckNode(name="stabilize", progress=0.75, transitions={FINISH: self.returned}),
                CheckNode(name=FINISH, progress=0.8, score=80.0, success=True),
            ),
        )

    # Visual mesh vertices in actor metres, in the top 1 mm of each lip.
    # 002_bowl/0 contact points at z=0.03125 are only used for grasping.
    receiver_mouth = (0.0, 0.0, 0.065)
