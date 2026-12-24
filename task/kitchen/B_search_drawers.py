"""Search three initially closed island drawers for the requested item."""

from functools import cached_property, partial

import torch

from plugin.check import FINISH, CheckNode
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_kitchen_task import BaseKitchenTask
from .common import (
    ASSETS,
    ITEMS,
    RESTING_ORIENTATION,
    TABLE_BOUNDS,
    KitchenCheck,
    add_drawer_item,
    countertop_placement,
    drawer_geometry,
    drawer_item_geometry,
    drawers_shut,
    stable_countertop_placement,
)

NAMES = ITEMS
LABELS = {"pepper": "pepper shaker", "spice_packet": "star anise packet", "trash_roll": "roll of trash bags"}


@task("kitchen.B_search_drawers", category="kitchen")
class SearchDrawers(BaseKitchenTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
        "sensor/body_camera",
    )
    review_view = ((-0.97, 3.4, 1.68), (-1.73, 2.34, 0.56))
    room_asset = ASSETS / "articulation/kitchen/search_drawer_room/object.usda"
    base_jitter = (0.19, 0.095)
    robot_pose = (-1.979, 2.775, 0.015, 0.0, 0.0, 0.0, 1.0)
    table_bounds = TABLE_BOUNDS
    table_height = 0.79705

    def add_body_camera(self):
        """Body-mounted view of the drawer fronts."""
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg

        from roboevolve.scene.sensor import SensorCfg
        from roboevolve.scene.sensor.sensors.camera import (
            aperture_from_fov,
            look_at_offset,
        )

        aperture = aperture_from_fov(90.0)
        camera = CameraCfg(
            prim_path="footprint/body_camera",
            width=640,
            height=360,
            update_period=0.0,
            update_latest_camera_pose=True,
            data_types=["rgb"],
            spawn=PinholeCameraCfg(
                focal_length=24.0,
                horizontal_aperture=aperture,
                vertical_aperture=aperture * 360 / 640,
                clipping_range=(0.02, 20.0),
            ),
            offset=look_at_offset((0.42, -0.20, 0.86), (0.83, -0.59, 0.58)),
        )
        self.create_sensor(
            SensorCfg(
                "body_camera",
                parent="robot",
                prim_path="footprint/body_camera",
                requires_render=True,
                native_cfg=camera,
            )
        )

    def object_hull(self, obs, name, row):
        pose = Pose(obs.read(f"actor/{name}/pose")[row : row + 1])
        size = pose.p.new_tensor(self.sizes[name])
        corners = (
            pose.p.new_tensor([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
            * size
        )
        return corners @ pose.R[0].T + pose.p[0]

    def contained(self, obs, obj, drawer, row):
        spec = self.drawers[drawer]
        pose = Pose(obs.read(f"actor/drawer_{drawer}/link/drawer/pose")[row : row + 1])
        local = (self.object_hull(obs, NAMES[obj], row) - pose.p[0]) @ pose.R[0]
        lo, hi = local.new_tensor(spec["bounds"])
        return (
            (local[:, :2] >= lo[:2] + 0.01).all()
            & (local[:, :2] <= hi[:2] - 0.01).all()
            & ((local[:, 2].min() - spec["floor"]).abs() < 0.012)
            & (local[:, 2].max() < spec["rim"])
        )


    def __init__(self, *, target=None, include_sensors=True, **options):
        super().__init__(include_sensors=include_sensors, **options)
        self.cfg.observation_keys += ("actor/pepper/bbox", "actor/trash_roll/bbox", "actor/spice_packet/bbox")
        self.target = "spice_packet" if target == "spice_bag" else target
        if self.target is not None and self.target not in NAMES:
            raise ValueError(f"target must be one of {NAMES}")
        self.drawers = drawer_geometry()
        self.sizes, self.centers = drawer_item_geometry(ASSETS / "rigid/kitchen", NAMES)
        self.stability = {}
        self.cfg.observation_keys += [
            "actor/*/qpos",
            "actor/*/qvel",
            "actor/*/qlimits",
            "actor/*/link/*/pose",
        ]
        if include_sensors:
            self.cfg.observation_keys += ["sensor/body_camera/rgb"]

    def sample(self, env, episode):
        return self.episode_at(env, episode)

    def resample_episode(self, rng, layout):
        self.sample_base(rng, layout)
        layout = self.sampler(rng)
        slots = rng.sample(range(9), len(NAMES))
        target = self.target or rng.choice(NAMES)
        for name, slot in zip(NAMES, slots, strict=True):
            drawer, lane = divmod(slot, 3)
            add_drawer_item(rng, layout, self.drawers[drawer], lane, name, self.sizes[name])
        poses = layout.randomize().poses
        return target, slots, {name: pose[0].tolist() for name, pose in poses.items()}

    def assignment(self, env):
        return self.sample(env, 0)

    def build_station(self):
        if self.include_sensors:
            self.add_body_camera()
        for index, spec in enumerate(self.drawers):
            self.create_actor(
                name=f"drawer_{index}",
                type="articulation",
                fix_root_link=True,
                res_path=str(ASSETS / f"articulation/kitchen/island_drawer_{index}/object.usda"),
                pose=[*spec["origin"], 0, 0, 0, 1],
                joint_positions={".*": 0.0},
                joint_drives={
                    "slide": {
                        "joint_names_expr": ["slide"],
                        "stiffness": 0.0,
                        "damping": 2.0,
                        "effort_limit_sim": 100.0,
                        "friction": 1.0,
                        "dynamic_friction": 0.8,
                    }
                },
            )
        layouts = [self.assignment(env)[2] for env in range(self.cfg.scene.num_envs)]
        for name in NAMES:
            self.create_actor(
                name=name,
                type="rigid",
                pose=[row[name] for row in layouts],
                res_path=str(ASSETS / f"rigid/kitchen/{name}/object.usda"),
                collision_exclusions=("drawer_0", "drawer_1", "drawer_2"),
                configure_prim=configure_body,
            )
            self.track_finger_contacts(name)

    def clear_history(self, session):
        for env in session.env_ids:
            self.stability.pop((session.world_id, env), None)

    def place_station(self, session, rows):
        self.place_rows(session, (row[-1] for row in rows.values()))

    def instruction(self, env_id):
        name, _, _ = self.assignment(env_id)
        return (
            f"Find the {LABELS[name]} in one of the kitchen island drawers. "
            f"Take it out, place it {RESTING_ORIENTATION[name]} on the island countertop, "
            "and leave it steady with the grippers clear. "
            "Close all the kitchen island drawers before finishing."
        )

    def condition(self, obs, phase):
        if phase == "placed":
            names = [self.assignment(env)[0] for env in obs.env_ids]
            poses, valid = countertop_placement(self, obs, names)
            valid &= drawers_shut(obs, range(3))
            return stable_countertop_placement(obs, poses, valid, self.stability)
        rows = []
        for row, env in enumerate(obs.env_ids):
            name, slots, _ = self.assignment(env)
            obj = NAMES.index(name)
            drawer = slots[obj] // 3
            spec = self.drawers[drawer]
            bottom = obs.read(f"actor/{name}/bbox")[row, 0, 2]
            floor = spec["origin"][2] + spec["floor"]
            outside = bottom > spec["origin"][2] + spec["rim"] + 0.004
            q = torch.stack([obs.read(f"actor/drawer_{d}/qpos")[row, 0] for d in range(3)])
            if phase == "lost":
                passed = bottom < floor - 0.08
            elif phase == "ready":
                passed = (q.abs() < 0.012).all() and all(
                    self.contained(obs, i, slot // 3, row) for i, slot in enumerate(slots)
                )
            elif phase == "found":
                passed = q[drawer] > 0.18 and self.contained(obs, obj, drawer, row)
            elif phase == "held":
                passed = q[drawer] > 0.18 and bottom > floor + 0.025
            elif phase == "outside":
                passed = outside
            else:
                raise ValueError(phase)
            rows.append(bool(passed))
        if phase == "outside" and not all(rows):
            names = [self.assignment(env)[0] for env in obs.env_ids]
            _, on_counter = countertop_placement(self, obs, names)
            return [clear or placed for clear, placed in zip(rows, on_counter.tolist())]
        return rows

    @cached_property
    def check(self):
        states = ("ready", "found", "held", "outside", "placed")
        process_nodes = []
        for i, (state, progress) in enumerate(zip(states, (0.0, 0.0, 0.4, 0.6, 0.8), strict=True)):
            # A first observation may already show extraction above the rim.
            # Only the stable placement evaluator can grant completion.
            edges = {FINISH: partial(self.condition, phase="placed")} if state == "placed" else {
                states[j + 1]: partial(self.condition, phase=states[j]) for j in range(len(states) - 2, i - 1, -1)
            }
            process_nodes.append(CheckNode(name=state, progress=progress, transitions=edges))
        process_nodes.append(CheckNode(name=FINISH, progress=1.0, success=True))
        return KitchenCheck(
            task=self,
            name=self.task_name,
            initial_state=states[0],
            dropped=partial(self.condition, phase="lost"),
            process_nodes=tuple(process_nodes),
        )
