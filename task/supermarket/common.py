"""Supermarket scenes, layout sampling, observations and scoring."""

from abc import abstractmethod
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property, lru_cache, partial
import json
import os
from math import cos, degrees, radians, sin, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from plugin.check import FINISH, CheckNode
from plugin.randomizer import RandomSlotSwap, jitter_xy, sample_valid
from plugin.tool.check import (
    ActorKeys, RobotKeys, contact_mask, grasp_established, pad_contacts, paired_grasps,
)
from roboevolve.interface import VisualPrim
from roboevolve.scene.actor import configure_body
from roboevolve.scene.sensor import BarcodeScannerCfg
# The RoboRSIBench native camera probe imports this decoder from the task package.
from roboevolve.scene.sensor.sensors.barcode_scanner import code39_widths, decode_centered_barcode as decode_centered_barcode
from roboevolve.utils.pose import Pose
from task.base_task import ALOHA_POLICY_KEYS, BaseTask, TaskCfg, DEFAULT_OBSERVATION_KEYS


ASSET_ROOT = Path(__file__).resolve().parents[2] / "assets"
ROOM = ASSET_ROOT / "scene/supermarket/00004"
TASK_ASSETS = ASSET_ROOT / "objects/rigid/supermarket"
LABEL_ASSETS = TASK_ASSETS / "label"
HAND_EXPLORATION_HINT = (
    "You can move either arm a little to see how its wrist-camera view changes. "
    "You can also try opening and closing either gripper in free space to see how it responds."
)

def milestone(name, score, description, **edges):
    return CheckNode(name=name, score=score, progress=score / 100, description=description, **edges)


EXPIRY_CODES = {"rice_early": "1001", "rice_late": "1002", "water": "2001", "flour": "3001"}
# Store actors with different prints can share the same physical package.
EXPIRY_PRODUCTS = {
    "rice_early": ("rice", 0),
    "rice_late": ("rice", 0),
    "flour": ("flour", 0),
    "water": ("water", 1),
}
EXPIRY_ASSETS = {name: TASK_ASSETS / sku / str(index) / "object.usda"
                 for name, (sku, index) in EXPIRY_PRODUCTS.items()}
SCANNER_RESULT_KEY = "sensor/scanner/result"
SCANNER_POLICY_KEYS = (*ALOHA_POLICY_KEYS, SCANNER_RESULT_KEY)


def clear_display_levels(prim, stage, *, levels, configure=None):
    """Remove both the fixed merchandise and its collider before physics binds."""
    for display, level in levels:
        path = prim.GetPath().AppendPath(f"{display}/Level{level}")
        stage.GetPrimAtPath(path).SetActive(False)
    if configure is not None:
        configure(prim, stage)


class BaseSupermarketTask(BaseTask):

    default_policy_keys = ALOHA_POLICY_KEYS
    policy_available_entity: tuple[str, ...] = ()
    room_file = ROOM / "room.usda"
    fixtures = ("freezer", "freezer_south")
    working_shelves = ()
    working_freezer_levels = ()
    actor_poses = {}
    actor_options = {}
    report_contacts = ()
    actor_assets = EXPIRY_ASSETS
    robot_pose = (1.65, -4.4, .025, 0, 0, 1, 0)

    def __init__(self, *, include_sensors=False):
        observations = list(DEFAULT_OBSERVATION_KEYS)
        if include_sensors:
            observations.extend(f"sensor/{name}/rgb"
                                for name in ("head_camera", "left_camera", "right_camera"))
        super().__init__(TaskCfg(tools=("interaction", "skill", "tool.planner", "skill.navigation"), observation_keys=[
            *observations, "actor/*/qpos", "actor/*/qvel", "actor/*/qlimits",
        ]))
        self.include_sensors = include_sensors
        self.robot_name = "aloha-agilex-mobile"

    @property
    def policy_available_keys(self):
        """Narrow the configured field list for tasks that declare public entities."""
        fields = super().policy_available_keys
        entities = self.policy_available_entity
        # ALOHA's derived robot views have no entity segment in their public path.
        robot_views = ("view/description", "view/arms", "view/kinematics")

        def allowed(field):
            entity = "robot/robot" if field in robot_views else "/".join(field.split("/", 2)[:2])
            if entity not in entities:
                return False
            return entity != "sensor/scanner" or field == SCANNER_RESULT_KEY

        return tuple(field for field in fields if allowed(field))

    @abstractmethod
    def instruction(self, env_id: int) -> str:
        """Describe the selected environment's current episode goal in English."""

    @property
    @abstractmethod
    def check(self):
        """Define the observation-driven milestones for this task."""

    def configure_world(self, cfg):
        super().configure_world(cfg)
        cfg.scene.env_spacing = 18.
        viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
        viewer.origin_type = "env"
        viewer.eye = (3.8, -5.6, 2.2)
        viewer.lookat = (.45, -4.15, 1.)

    @cached_property
    def store(self):
        """Authored 00004 fixture metadata, before task-specific replacements."""
        return json.loads((ROOM / "layout.json").read_text())

    def complete_layout(self, rng, layout, *, accept_base=None, base=None, barcode_variants=None):
        """Place the base and label only goods declared by this episode."""
        dx, dy = self.base_jitter
        if base is None:
            base = jitter_xy(rng, self.robot_pose, x=dx, y=dy, accept=accept_base)
        layout.robot_poses["robot"] = base
        names = [name for name in EXPIRY_CODES if name in layout.actors]
        days = sample_dates(rng, len(names))
        for name, day in zip(names, days, strict=True):
            if name == "water":
                layout.visuals[name] = drink_label(name, day)
            else:
                sku, _ = EXPIRY_PRODUCTS[name]
                variant = (barcode_variants or {}).get(name, 0)
                layout.visuals[name] = barcode_label(sku, EXPIRY_CODES[name], day, variant=variant)

    def architecture(self):
        # Use the lights authored in the room and fixtures without a fallback dome.
        self.env_builder.world.cfg.background = {"hide_ground": True}
        self.cfg.background = {"hide_ground": True}
        room_options = {}
        if self.working_shelves:
            levels = tuple((f"Store/ShelfBox6/BP_StandardShelf{bay}/Display", level)
                           for bay, level in self.working_shelves)
            room_options["configure_prim"] = partial(clear_display_levels, levels=levels)
        self.create_actor(name="room", type="prim", res_path=str(self.room_file),
                          pose=(0, 0, 0, 0, 0, 0, 1), **room_options)
        for name in self.fixtures:
            entry = self.store[name]
            options = dict(self.actor_options.get(name, {}))
            if name in self.report_contacts:
                options["configure_prim"] = configure_body
            if name == "freezer_south" and self.working_freezer_levels:
                levels = tuple(("Display", level) for level in self.working_freezer_levels)
                options["configure_prim"] = partial(clear_display_levels, levels=levels,
                                                    configure=options.get("configure_prim"))
            path = ROOM / entry["file"]
            self.create_actor(name=name, type=entry["type"], res_path=str(path),
                              pose=self.actor_poses.get(name, entry["pose"]), **options)
        self.robot = self.create_robot(name="robot", res_path=self.robot_name,
                                       include_sensors=self.include_sensors, pose=self.robot_pose)
        if self.cfg.launch.get("camera_name") == "review_camera":
            self._declare_review_camera()

    def bind_observations(self, session, world):
        # Only infinite lights are shared. Area lights must follow each room.
        if len(world.scene.env_prim_paths) > 1:
            from pxr import Usd, UsdLux

            for path in world.scene.env_prim_paths[1:]:
                root = world.sim.stage.GetPrimAtPath(f"{path}/room/Lighting")
                infinite = [p for p in Usd.PrimRange(root)
                            if p.IsA(UsdLux.DomeLight) or p.IsA(UsdLux.DistantLight)]
                for light in infinite:
                    light.SetActive(False)
        super().bind_observations(session, world)

    def contact_sensor(self, name, source, targets, *, track_pose=False):
        from isaaclab.sensors import ContactSensorCfg
        from roboevolve.scene.sensor import SensorCfg
        fields = ("contact_pos_w", "pos_w") if track_pose else ("contact_pos_w",)
        # ContactSensorCfg has no data_types, so the current sensor catalog
        # cannot expand contact globs. Declare concrete permission keys.
        self.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
        self.create_sensor(SensorCfg(name=name, prim_path=source,
            native_cfg=ContactSensorCfg(prim_path=source, track_contact_points=True, track_pose=track_pose,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/" + p for p in targets],
                max_contact_data_count_per_prim=1024),
            metadata={"observation_fields": fields}))

    def _declare_review_camera(self):
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg
        from roboevolve.scene.sensor import SensorCfg
        from roboevolve.scene.sensor.sensors.camera import aperture_from_fov, look_at_offset

        cfg = self.env_builder.world.cfg
        viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
        width, height = 640, 480
        aperture = aperture_from_fov(70.)
        if cfg.render.get("backend") == "ovrtx":
            # Match the three ALOHA cameras for a single tiled RenderProduct.
            from roboevolve.configs import CONFIG_ROOT, read_config

            calibration = read_config(CONFIG_ROOT / "world/sensor/aloha.yml")
            aperture = aperture_from_fov(calibration["vertical_fov"]) * width / height
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/review_camera", width=width, height=height,
            update_period=0., update_latest_camera_pose=True, data_types=["rgb"],
            spawn=PinholeCameraCfg(focal_length=24., horizontal_aperture=aperture,
                                   clipping_range=(.03, 25.)),
            offset=look_at_offset(viewer.eye, viewer.lookat),
        )
        self.create_sensor(SensorCfg("review_camera", requires_render=True, native_cfg=camera))
        self.cfg.observation_keys += ("sensor/review_camera/rgb",)


def settled_states(obs, valid, poses, anchors, retry, *, waiting="settle", steps=20, distance=.005):
    """Require the same released poses throughout the requested physics window."""
    states = []
    step = obs.metadata['physics_step']
    for row, env in enumerate(obs.env_ids):
        if not valid[row]:
            anchors.pop(env, None)
            states.append(retry)
            continue
        if env not in anchors:
            anchors[env] = step, poses[row].clone()
        start, anchor = anchors[env]
        moved = (poses[row,:,:3]-anchor[:,:3]).norm(dim=1).max() > distance
        rotated = (poses[row,:,3:]*anchor[:,3:]).sum(1).abs().min() < .999
        if moved or rotated or step < start:
            anchors[env] = step, poses[row].clone()
            start = step
        states.append(FINISH if step-start >= steps else waiting)
    return states


def upright_goods(poses, home_z, *, min_up, drop):
    up = Pose(poses.flatten(0, 1)).R[:, 2, 2].reshape(poses.shape[:2])
    return (up >= min_up) & (poses[..., 2] >= home_z - drop)


# Freezer layout, bottle contacts and reachability.

# World Z of the load-bearing plates. The freezer origin is 10 mm above the floor.
LEVEL_Z = (.554876, .968995, 1.383113)
FREEZER_RAIL_HEIGHT = .03157
# Keep 20 mm available for tracking error and small tilts during a crossing.
FREEZER_LIFT = FREEZER_RAIL_HEIGHT + .020
FREEZER_PUSH_HEIGHT = FREEZER_RAIL_HEIGHT + .025
FREEZER_SHELF_FRONT = -13.105739
CABINET_FRONT = -12.97
# Inner face of the guard at -13.14268, plus room for the bottle and ±10 mm jitter.
ROW_Y = -13.193
FREEZER_LANES = tuple(round(1.545 + .076 * column, 3) for column in range(-4, 5))
DEPTH_PITCH = .070
PICK_LANES = tuple(range(len(FREEZER_LANES)))
# At 80° the outer edge crosses the mobile base's right side. A right
# angle keeps the entire door behind the hinge across the XY jitter range.
OPEN_ANGLE = radians(90)


@dataclass(frozen=True)
class Drink:
    sku: str
    label: str
    radius: float = .025
    height: float = .185


DRINKS = (
    Drink("rock_ipa", "HOPPERS ROCK IPA"),
    Drink("swan_lake", "SWAN LAKE"),
    Drink("water", "water", .022, .160),
)
AMBER = Drink("amber_beer", "amber beer")
WINE = Drink("wine", "wine", .035, .285)


def bottle_pose(x, level, row=0, *, front=ROW_Y, heights=LEVEL_Z):
    return (x, front - row * DEPTH_PITCH, heights[level] + .002, 0., 0., 1., 0.)


@dataclass(frozen=True)
class FreezerEpisode:
    poses: dict[str, tuple]
    target: str
    source: int
    destination: int | None = None
    blocker: str | None = None


# Facing -Y, the robot's left is +X. Keep the entire sampling region
# left of the door, and clear of the produce stand at X = 2.25.
FREEZER_BASE_JITTER = (.11, .11)
FREEZER_ROBOT_POSE = (1.544851 + .14, -12.530, .002, 0., 0., -sqrt(.5), sqrt(.5))


def configure_freezer(task, cfg):
    task.settle_anchors = {}
    viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
    viewer.eye = (2.48, -11.83, 1.71)
    viewer.lookat = (1.50, -13.22, .95)


def _set_freezer_hinge(prim, stage, *, angle):
    """PhysX steps once before Isaac Lab applies the articulation reset state."""
    from pxr import PhysxSchema

    hinge = stage.GetPrimAtPath(prim.GetPath().AppendChild("Hinge"))
    state = PhysxSchema.JointStateAPI.Apply(hinge, "angular")
    state.CreatePositionAttr().Set(degrees(angle))
    state.CreateVelocityAttr().Set(0.)


def freezer_door_options(*, open_door):
    """Initialize the existing hinge without replacing the store fixture."""
    angle = OPEN_ANGLE if open_door else 0.
    drive = {"joint_names_expr": ["Hinge"], "stiffness": 1200. if open_door else 0.,
             "damping": 100. if open_door else .15}
    options = dict(fix_root_link=True, joint_positions={"Hinge": angle}, initial_qpos={"Hinge": angle},
                   joint_drives={"door": drive})
    if open_door:
        options["configure_prim"] = partial(_set_freezer_hinge, angle=angle)
    return options


@lru_cache(maxsize=2)
def arm_chain(arm):
    """The host URDF solver needs neither a running World nor a planner process."""
    from plugin.tool.planner.curobo_planner.waypoint import KinematicChain

    return KinematicChain.from_urdf(
        ASSET_ROOT / "embodiments/aloha-agilex-mobile/urdf/aloha-mobile.urdf",
        "footprint", f"{arm}_link6", tuple(f"{arm}_joint{i}" for i in range(1, 7)),
    )


def reachable(base, arm, point, orientation, seed):
    """Check a TCP pose against the settled mobile footprint and URDF joint limits."""
    # The initial root Z is a spawn clearance. After settling the footprint is on the floor.
    inverse = Rotation.from_quat(base[3:]).inv()
    target = np.eye(4)
    target[:3, :3] = (inverse * orientation).as_matrix()
    target[:3, 3] = inverse.apply(np.asarray(point) - [*base[:2], 0.]) - TCP_OFFSET * target[:3, 0]
    chain = arm_chain(arm)
    try:
        chain.solve(target, seed, iterations=18, tolerance=.001)
    except ValueError:
        return False
    return True


def freezer_seed(side, level):
    sign = 1. if side == "right" else -1.
    return ((sign * 1.36, 1.24, .46, -.60, sign * .77, sign * 1.29),
            (sign * .65, 1.5, 1., 1., sign * .58, 0.),
            (sign * .50, 2., 2.4, .45, sign * .45, -sign * .30))[level]


def freezer_station(task, rng, source, destination=None):
    """Choose a joint sample of base, facing and slot before declaring any actors."""
    dx, dy = jitter_xy(rng, (0., 0.), x=.015, y=.01)
    sorting = destination is not None
    pitch = (45., 20., -38. if sorting else -44.)[source]
    offset = (.005 if sorting else .018) if source == 2 else .008
    orientation = Rotation.from_quat(shelf_orientation(radians(pitch)))

    def cell(x, level):
        return task.cell(x, level) if sorting else bottle_pose(x, level)

    def accepts(candidate):
        base, lane = candidate
        # The neutral grippers project about 0.48 m ahead of the base.
        # Allow 20 mm for the pads at the shelf lip before warm-up.
        if base[1] < FREEZER_SHELF_FRONT + .50:
            return False
        x = FREEZER_LANES[lane] + dx
        side, arm = ("left", "fl") if x >= base[0] else ("right", "fr")
        if sorting:
            _, y, z, *_ = cell(x, destination)
            high = destination == 2
            push = (x, y + dy - (.044 if high else .036), z + (.085 if high else FREEZER_PUSH_HEIGHT))
            angle = (45., 35., -31.6)[destination]
            if not reachable(base, arm, push, Rotation.from_quat(shelf_orientation(radians(angle))),
                             freezer_seed(side, destination)):
                return False
        _, y, z, *_ = cell(x, source)
        return all(reachable(base, arm, (x, y + dy + offset, z + .085 + lift), orientation,
                             freezer_seed(side, source)) for lift in (0., FREEZER_LIFT))

    center, (width, depth) = task.robot_pose, task.base_jitter
    if 2 in (source, destination):
        # The top row is close to full extension. Sample the front part of the aisle.
        center = (center[0], center[1] - depth + .025, *center[2:])
        depth = .025

    def draw(stream):
        return jitter_xy(stream, center, x=width, y=depth), stream.choice(PICK_LANES)

    base, lane = sample_valid(rng, draw, accepts, attempts=512)
    return lane, base, (dx, dy)


def add_bottles(task, layout, episode, rng, *, base=None, shift=None):
    poses = episode.poses
    # All facings move together so the tight gaps and push lanes stay aligned.
    dx, dy = shift if shift is not None else jitter_xy(rng, (0., 0.), x=.015, y=.01)
    for name, (x, y, *rest) in poses.items():
        poses[name] = (x + dx, y + dy, *rest)
    days = sample_dates(rng, len(task.bottles))
    for (actor, drink), day in zip(task.bottles.items(), days, strict=True):
        asset = EXPIRY_ASSETS["water"] if drink.sku == "water" else TASK_ASSETS / drink.sku / "0/object.usda"
        layout.actor(actor, "rigid", asset, poses[actor], configure_prim=configure_body,
                     collision_exclusions=("freezer_south",), visual=drink_label(drink.sku, day))
    task.complete_layout(rng, layout, base=base)
    return episode


def declare_bottle_contacts(task):
    for actor in task.contact_actors:
        task.contact_sensor(actor + "_fingers", actor, PAD_PATHS)


ALOHA_HANDS = (
    RobotKeys("robot/robot/link/fl_link6/pose", (0, 1), "left", tcp=(.146, 0., 0.), travel=.045),
    RobotKeys("robot/robot/link/fr_link6/pose", (2, 3), "right", tcp=(.146, 0., 0.), travel=.045),
)


FREEZER_HANDS = ALOHA_HANDS


class FreezerObservations:
    """Read the current episode on each call, including after partial resets."""

    def __init__(self, task):
        self.task = task

    def target_field(self, obs, template):
        names = [self.task.episodes[env].target for env in obs.env_ids]
        fields = {name: obs.read(template.format(name)) for name in set(names)}
        return torch.stack([fields[name][row] for row, name in enumerate(names)])

    def target_pose(self, obs):
        return self.target_field(obs, "actor/{}/pose")

    def target_dimensions(self, obs, pose):
        drinks = [self.task.bottles[self.task.episodes[env].target] for env in obs.env_ids]
        return pose.new_tensor([(drink.radius, drink.height) for drink in drinks]).unbind(1)

    def target_contacts(self, obs):
        points = self.target_field(obs, "sensor/{}_fingers/contact_pos_w")
        return contact_mask(points).unflatten(-1, (2, 2))

    def grasp_actor(self, obs, pose):
        points = self.target_field(obs, "sensor/{}_fingers/contact_pos_w")
        return ActorKeys(pose, points, center=(0., 0., .075))

    def target_held(self, obs, pose):
        actor = self.grasp_actor(obs, pose)
        held = [grasp_established(obs, actor, hand, max_distance=.070) for hand in FREEZER_HANDS]
        return torch.stack(held, dim=1).any(1)

    @staticmethod
    def door_open(obs):
        return obs.read("actor/freezer_south/qpos")[:, 0] > radians(72)

    def at_source(self, obs, pose):
        starts = pose.new_tensor([self.task.episodes[env].poses[self.task.episodes[env].target][:3]
                                  for env in obs.env_ids])
        return ((pose[:, :3] - starts).norm(dim=-1) < .045) & (Pose(pose).R[:, 2, 2] > .94)

    def grasp_at_source(self, obs):
        pose = self.target_pose(obs)
        return self.door_open(obs) & self.at_source(obs, pose) & self.target_held(obs, pose)

    def protected_bottles_upright(self, obs, *, min_up=.90, drop=.05):
        names = tuple(self.task.bottles)
        poses = torch.stack([obs.read(f"actor/{name}/pose") for name in names], dim=1)
        episodes = [self.task.episodes[env] for env in obs.env_ids]
        home_z = poses.new_tensor([[episode.poses[name][2] for name in names] for episode in episodes])
        return (upright_goods(poses, home_z, min_up=min_up, drop=drop)
                | torch.tensor([[name == episode.target for name in names] for episode in episodes],
                               device=poses.device)).all(-1)


    def target_clear(self, obs, pose):
        axis_y = Pose(pose).R[:, 1, 2]
        radius, height = self.target_dimensions(obs, pose)
        rear = pose[:, 1] + height * axis_y.clamp_max(0.) - radius * (1. - axis_y.square()).clamp_min(0.).sqrt()
        return rear > CABINET_FRONT


def shelf_orientation(pitch):
    """Point the open jaws into the cabinet with a horizontal closing axis."""
    s = sqrt(.5) * sin(pitch / 2)
    c = sqrt(.5) * cos(pitch / 2)
    return (s, s, -c, c)


BREWSKI = Drink("brewski", "Brewski", .029, .169)
BOLT_FROG = Drink("bolt_frog", "BOLT FROG JOLT", .027, .135)
MATCHA = Drink("matcha", "matcha tea", .029, .169)
PEACH_TEA = Drink("tooty_frooty", "Tooty Frooty peach tea", .027, .093)


def mixed_drink_stock(shelves, requested_drinks):
    # Repeat short runs of like packages within each facing. Tall wine
    # bottles occupy rear positions, clear of an approaching wrist.
    front = (PEACH_TEA, DRINKS[2], AMBER, MATCHA, PEACH_TEA, AMBER, DRINKS[2], MATCHA, PEACH_TEA)
    rear = (WINE, MATCHA, PEACH_TEA, WINE, DRINKS[2], AMBER, WINE, PEACH_TEA, DRINKS[2])
    singles = dict(zip(((0, 2), (1, 6), (2, 2), (2, 6)), requested_drinks))
    stock = {}
    for level in shelves:
        for row in range(3):
            for lane in range(len(FREEZER_LANES)):
                unique = singles.get((level, lane)) if row == 0 else None
                drink = unique or (rear if row == 2 else front)[(lane + 2 * level) % len(FREEZER_LANES)]
                name = drink.sku if unique else f"{drink.sku}_{level}_{row}_{lane}"
                stock[name] = (drink, (level, lane, row))
    return stock


def mixed_drink_layout(stock, shelves, candidates):
    slots = {name: cell for name, (_, cell) in stock.items()}
    poses = {cell: bottle_pose(FREEZER_LANES[cell[1]], cell[0], cell[2]) for cell in slots.values()}
    reachable = {
        level: tuple((level, lane, 0) for lane in PICK_LANES)
        for level in shelves
    }
    return RandomSlotSwap(slots, poses, candidates, reachable)


# Shelf layout, object observations.

TRAIN_HEIGHTS = (.438, .857, 1.2205)
SHELF_FRONT = .63
PAD_PATHS = tuple(f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}"
                  for arm in ("fl", "fr") for i in (7, 8))


@dataclass(frozen=True)
class Product:
    asset: str
    label: str
    date: str | None
    model: str
    dimensions: tuple[float, float, float]
    grasp_height: float


@dataclass(frozen=True)
class ShelfEpisode:
    poses: dict
    products: dict[str, Product]
    target: str
    destination: tuple | None


def rice(date=None):
    return Product("rice", "rice pack", date, "00004/SM_RicePack", (.0915,.0756,.1497), .082)


@lru_cache(maxsize=4)
def _label_font(size):
    from PIL import ImageFont

    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def sample_dates(rng, count):
    """Draw distinct ISO dates uniformly from all calendar days of 2024–2026."""
    start = date(2024, 1, 1)
    offsets = rng.sample(range((date(2027, 1, 1) - start).days), count)
    return [(start + timedelta(days=offset)).isoformat() for offset in offsets]


def date_texture(day):
    """Render a production date for products without a barcode."""
    return _label_texture(date.fromisoformat(day).isoformat(), None)


def barcode_texture(code, day=None):
    """Render a Code 39 print with an optional expiry header."""
    return _label_texture(date.fromisoformat(day).isoformat() if day else None, code)


def _label_texture(stamp, code):
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return _render_label(cache, stamp, code)


@lru_cache(maxsize=2048)
def _render_label(cache, stamp, code):
    from PIL import Image, ImageDraw

    widths = code39_widths(code) if code is not None else None
    folder = Path(cache).expanduser().resolve() / "roboevolve/supermarket"
    folder /= f"code39-v2/{code}" if widths else "mfg-v1"
    path = folder / f"{stamp or 'barcode'}.png"
    if path.is_file():
        return path

    folder.mkdir(parents=True, exist_ok=True)
    if widths:
        # Preserve readable bars on the narrower, surface-fitted bag labels.
        # Bread retains its original 55 x 23 mm footprint.
        if stamp:
            size, module, top, bottom = (512, 240), 4, 80, 176
            x = (size[0] - sum(widths) * module) // 2
            lines = ((f"EXP {stamp}", 28, 46), (code, 201, 46))
        else:
            size, module, x, top, bottom = (1100, 460), 9, 110, 60, 400
            lines = ()
        image = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(image)
        for index, width in enumerate(widths):
            end = x + width * module
            if index % 2 == 0:
                draw.rectangle((x, top, end - 1, bottom - 1), fill="black")
            x = end
    else:
        image = Image.new("RGB", (576, 200), "#f8f6e9")
        draw = ImageDraw.Draw(image)
        draw.rectangle((2, 2, 573, 197), outline="#79796e", width=6)
        lines = (("MFG", 51, 40), (stamp, 126, 80))
    for text, y, size in lines:
        font = _label_font(size)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        draw.text((image.width / 2 - (left + right) / 2, y - (top + bottom) / 2), text, fill="#161d14", font=font)
    with TemporaryDirectory(dir=folder) as tmp:
        pending = Path(tmp) / path.name
        image.save(pending)
        pending.replace(path)
    return path


@lru_cache
def barcode_center(sku, variant=0):
    """Read the baked UV center in rigid-body coordinates."""
    path = LABEL_ASSETS / f"{sku}_barcode/{variant}/metadata.json"
    matrix = json.loads(path.read_text())["points"]["functional"][0]["matrix"]
    return tuple(row[3] for row in matrix[:3])


def barcode_label(sku, code, day=None, *, variant=0):
    template = LABEL_ASSETS / f"{sku}_barcode/{variant}/object.usda"
    return VisualPrim("Label", str(template), (("BatchDate/Image.inputs:file", str(barcode_texture(code, day))),))


def drink_label(sku, day):
    template = LABEL_ASSETS / sku / ("1" if sku == "water" else "0") / "object.usda"
    texture = barcode_texture(EXPIRY_CODES[sku], day) if sku == "water" else date_texture(day)
    return VisualPrim("Label", str(template), (("BatchDate/Image.inputs:file", str(texture)),))


def date_label(item, *, assets_root=ASSET_ROOT, prim="RigidBody/Label"):
    """Bind a runtime print to the pre-fitted surface for this SKU."""
    template = Path(assets_root) / "objects/rigid/supermarket/label" / item.asset / "0/object.usda"
    return VisualPrim(prim, str(template), (("BatchDate/Image.inputs:file", str(date_texture(item.date))),))


def slot(x, y, surface, *, quarter_turn=True):
    quat = (0., 0., sqrt(.5), sqrt(.5)) if quarter_turn else (0., 0., 0., 1.)
    return (x, y, surface + .0015, *quat)


RACK_Y = (-7.03, -4.30)
DECK_NAMES = ("lower_deck", "middle_deck", "upper_deck")
AISLE_POSE = (1.43, -5.40, .025, 0., 0., 1., 0.)
AISLE_JITTER = (.14, 1.10)
SHELF_ROBOT_POSE = (1.19, -4.98, .025, 0., 0., 1., 0.)


def configure_shelf(task, cfg):
    task.settling = {}
    viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
    _, y, z = slot(DEPTHS[1], GRAIN_LANES[2], task.heights[1])[:3]
    viewer.eye = (1.04, y + .32, z + .34)
    viewer.lookat = (.62, y, z + .075)


def add_shelf_stock(layout, poses, products):
    for name, product in products.items():
        asset = TASK_ASSETS / product.asset / "0"
        # The rice pack is itself the rigid body. C1 wraps its body in an extra Xform.
        visual = date_label(product, prim="Label") if product.date is not None else None
        layout.actor(name, "rigid", asset / "object.usda", poses[name],
                     configure_prim=configure_body, visual=visual)


def declare_shelf_contacts(task):
    for name in task.contact_actors:
        task.contact_sensor(f"{name}_pads", name, PAD_PATHS)


class ShelfObservations:
    min_pad_span = .025

    def __init__(self, task):
        self.task = task

    @staticmethod
    def pose(obs, name):
        return obs.read(f"actor/{name}/pose")

    @staticmethod
    def at_pose(pose, reference, *, planar=.014, vertical=.008, alignment=.995):
        delta = pose[..., :3] - reference[..., :3]
        return ((delta[..., :2].norm(dim=-1) <= planar)
                & (delta[..., 2].abs() <= vertical)
                & ((pose[..., 3:] * reference[..., 3:]).sum(-1).abs() >= alignment))

    @staticmethod
    def product_clears_front(poses, dimensions, *, margin=0.):
        pose = Pose(poses)
        half = poses.new_tensor(dimensions) / 2
        center_x = pose.p[:, 0] + pose.R[:, 0, 2] * half[:, 2]
        inward_extent = (pose.R[:, 0, :].abs() * half).sum(-1)
        return center_x - inward_extent > SHELF_FRONT + margin

    @staticmethod
    def contacts(obs, name):
        points = obs.read(f"sensor/{name}_pads/contact_pos_w")
        return ShelfObservations.pad_state(points)

    @classmethod
    def pad_state(cls, points):
        pads, spans = pad_contacts(points)
        return pads, pads.all(-1) & (spans > cls.min_pad_span)

    def product_poses(self, obs, names):
        poses = torch.stack([self.pose(obs, name) for name in names], dim=1)
        homes = poses.new_tensor([[self.task.episodes[env].poses[name] for name in names] for env in obs.env_ids])
        return poses, homes

    def layout_state(self, obs):
        episodes = [self.task.episodes[env] for env in obs.env_ids]
        products = [episode.products for episode in episodes]
        names = self.task.grasp_names or tuple(dict.fromkeys(episode.target for episode in episodes))
        poses, homes = self.product_poses(obs, names)
        targets = torch.tensor([names.index(episode.target) for episode in episodes], device=poses.device)
        rows = torch.arange(len(episodes), device=poses.device)
        points = torch.stack([obs.read(f"sensor/{name}_pads/contact_pos_w") for name in names], dim=1)
        product_rotations = Pose(poses.flatten(0, 1)).R.reshape(*poses.shape[:2], 3, 3)
        grasp_heights = poses.new_tensor([[row[name].grasp_height for name in names] for row in products])
        grasp_centers = poses[..., :3] + product_rotations[..., 2] * grasp_heights[..., None]
        pads, confirmed = paired_grasps(obs, grasp_centers, points, ALOHA_HANDS,
                                        min_span=self.min_pad_span, max_distance=.052)
        touching = pads.flatten(2).any(-1)
        grasped = confirmed.any(-1)
        home = self.at_pose(poses, homes, **self.task.home_tolerance)
        return episodes, rows, targets, poses, home, touching, grasped

    def start(self, obs):
        _, rows, targets, _, home, touching, _ = self.layout_state(obs)
        for env_id in obs.env_ids:
            self.task.settling.pop(env_id, None)
        return home[rows, targets] & ~touching[rows, targets]

    def pick_transition(self, obs):
        _, rows, targets, _, home, _, grasped = self.layout_state(obs)
        acquired = home[rows, targets] & grasped[rows, targets]
        return ["carry" if held else "pick" for held in acquired]


# Front and second rank of the original grain bay. Deeper stock stays in the scene.
LANES = tuple(round(-4.98 + (index - 4.5) * .108, 4) for index in range(10))
GRAIN_LANES = tuple(y + delta for y, delta in zip(LANES, (0.,-.015,0.,.015,0.,0.,-.015,0.,.015,0.)))
DEPTHS = (.529, .423)


def grid_cells():
    return [(row, col) for row in range(2) for col in range(len(LANES))]


def stock_grid(rng, task, assignments, *, lanes, depths):
    # The narrowest pair is only 93 mm apart for a 91.5 mm bag.
    # Share lateral drift and keep both ranks aligned for a straight push.
    dx, dy = jitter_xy(rng, (0., 0.), x=.01, y=.02)
    return {name: slot(depths[row] + dx, lanes[col] + dy, task.heights[1])
            for (row, col), name in assignments.items()}


TCP_OFFSET = .146
SHELF_POSTURE = (0., 1.56, .43, 1.17, 0., 0.)


def shelf_reachable(base, pose):
    x, y, z = pose[:3]
    arm = "fl" if y < base[1] else "fr"
    dx, dz, pitch = .005, .111, .23
    grasp = Rotation.from_euler("ZY", (np.pi, pitch))
    return reachable(base, arm, (x + dx, y, z + dz), grasp, SHELF_POSTURE)


# Barcode observations shared by checkout and inventory.


def add_scanner(task, *, name):
    optical = scanner_geometry(task)
    scanner = BarcodeScannerCfg()
    task.create_sensor(scanner.camera(name=name, parent="scanner", prim_path="RigidBody/Scanner", optical=optical))
    fields = ("rgb", "intrinsic_matrices", *scanner.output_fields)
    task.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
    return optical


def contact(obs, sensor):
    return (
        torch.isfinite(obs.read(f"sensor/{sensor}/contact_pos_w"))
        .all(-1)
        .flatten(1)
        .any(-1)
    )


def grasp(obs, name, center, *, gun=False):
    sensor = "gun_pads" if gun else name + "_pads"
    points = obs.read(f"sensor/{sensor}/contact_pos_w")
    item = Pose(obs.read(f"actor/{name}/pose"))
    where = item.p + (item.R @ item.p.new_tensor(center))
    _, confirmed = paired_grasps(obs, where, points, ALOHA_HANDS,
                                 min_span=.007 if gun else .020, max_distance=.049 if gun else .063)
    return confirmed


def gun_grasp(obs):
    return grasp(obs, "scanner", (-0.0028, -0.0094, 0.0238), gun=True)


def scanner_geometry(task):
    file = ROOM / task.store["scanner"]["file"]
    return json.loads(file.with_name("metadata.json").read_text())["points"][
        "functional"
    ][0]["matrix"]


def reads_item(obs, row, name, label, optical, code):
    raw = obs.read("actor/scanner/pose")[row : row + 1]
    gun = Pose(raw)
    transform = raw.new_tensor(optical)
    axis = gun.R[0] @ transform[:3, 2]
    eye = gun.p[0] + gun.R[0] @ transform[:3, 3]
    item = Pose(obs.read(f"actor/{name}/pose")[row : row + 1])
    delta = item.p[0] + item.R[0] @ raw.new_tensor(label) - eye
    depth = torch.dot(delta, axis)
    if not (0.025 < depth < 0.27 and (delta - depth * axis).norm() < 0.035):
        return False
    # The public result may still contain a successful scan from a previous frame.
    return int(obs.read("sensor/scanner/current_code")[row]) == int(code)


def gun_grasp_pose(p, r, *, shelf=False):
    # At checkout the gun is seated on its stand. Center the pads on the
    # straight part of the handle, behind the flare towards the reader.
    grip = (-.0028, -.0094, .0238) if shelf else (-.016, -.007, .023)
    center = p + r.apply(grip)
    slope = np.deg2rad(55.0 if shelf else 60.0)
    x = np.array([np.cos(slope), 0.0, -np.sin(slope)])
    y = np.array([0.0, 1.0, 0.0])
    att = r * Rotation.from_matrix(np.stack((x, y, np.cross(x, y)), 1))
    return center, att
