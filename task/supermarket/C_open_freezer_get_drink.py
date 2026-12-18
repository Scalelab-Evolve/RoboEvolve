"""Open the original south freezer with the mobile ALOHA and extract a named drink."""
from functools import cached_property
from math import cos, pi, sin

import torch

from plugin.check import FINISH, Check
from task.registry import task

from .common import (
    BOLT_FROG, BREWSKI, BaseSupermarketTask, DRINKS, FreezerEpisode, FreezerObservations,
    LEVEL_Z, PAD_PATHS, add_bottles, configure_freezer, declare_bottle_contacts,
    freezer_door_options, milestone, mixed_drink_layout, mixed_drink_stock,
)


@task("kitchen.C_open_freezer_get_drink", category="mobile")
class C_OpenFreezerGetDrink(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    working_freezer_levels = (0, 1, 2)
    actor_options = {"freezer_south": freezer_door_options(open_door=False)}
    report_contacts = ("freezer_south",)
    level_heights = LEVEL_Z
    shelves = (0, 1, 2)
    requested_drinks = (*DRINKS[:2], BREWSKI, BOLT_FROG)
    contact_actors = tuple(drink.sku for drink in requested_drinks)

    hinge_xy = (1.124851, -13.089739)
    edge_xy = (1.980351, -13.018739)
    original_grip_xy = (1.96464793, -12.981185195)
    original_grip_z = (1.15686072, 1.38459548)
    base_jitter = (.14, .65)
    robot_pose = (1.62, -11.55, .025, 0., 0., -sin(pi/4), cos(pi/4))

    def __init__(self, *, include_sensors=False):
        super().__init__(include_sensors=include_sensors)
        self.cfg.observation_keys.append("scene/env_origin/world")

    def configure_world(self, cfg):
        super().configure_world(cfg)
        configure_freezer(self, cfg)
        stock = mixed_drink_stock(self.shelves, self.requested_drinks)
        self.bottles = {name: drink for name, (drink, _) in stock.items()}
        self.bottle_layout = mixed_drink_layout(stock, self.shelves, self.contact_actors)

    def architecture(self):
        super().architecture()
        declare_bottle_contacts(self)
        self.declare_door_contacts()

    def resample_episode(self, rng, layout):
        poses, target, source = self.bottle_layout.resolve(rng)
        return add_bottles(self, layout, FreezerEpisode(poses, target, source), rng)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.settle_anchors.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    @cached_property
    def freezer(self):
        return FreezerObservations(self)

    def protected_bottles_upright(self, obs):
        return self.freezer.protected_bottles_upright(obs)

    def declare_door_contacts(self):
        from isaaclab.sensors import ContactSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        fields = ("contact_pos_w", "force_matrix_w")
        self.create_sensor(SensorCfg(
            name="door_fingers", prim_path="freezer_south/Door",
            native_cfg=ContactSensorCfg(
                prim_path="freezer_south/Door", track_contact_points=True,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/" + finger for finger in PAD_PATHS],
                max_contact_data_count_per_prim=1024,
            ),
            metadata={"observation_fields": fields},
        ))
        self.cfg.observation_keys += tuple(f"sensor/door_fingers/{field}" for field in fields)

    def instruction(self, env_id):
        label = self.bottles[self.episodes[env_id].target].label
        return (
            "You are in the supermarket's drinks section, near a freezer with a closed door and "
            "several shelves of drinks. Look along the door's edge for its built-in grip. "
            f"Use the grip to pull the door open, then look for {label} among the drinks. "
            "Take it out and hold it clear of the cabinet. Keep the other drinks upright and on their shelves."
        )

    @classmethod
    def contact_coordinates(cls, angle, points, origins):
        if origins is not None:
            points = points - origins[:, None, None]
        along = torch.stack((angle.cos(), angle.sin()), dim=-1)
        outward = torch.stack((-angle.sin(), angle.cos()), dim=-1)
        hinge = points.new_tensor(cls.hinge_xy)
        center_depth = cls.edge_xy[1] - cls.hinge_xy[1]
        delta = points[..., :2] - hinge
        radial = (delta * along[:, None, None]).sum(-1)
        depth = (delta * outward[:, None, None]).sum(-1) - center_depth
        return radial, depth, points[..., 2], outward

    @classmethod
    def handle_region(cls, radial, depth, z):
        rail_depth = depth + cls.edge_xy[1] - cls.original_grip_xy[1]
        rail_radius = cls.original_grip_xy[0] - cls.hinge_xy[0]
        rail = ((radial - rail_radius).abs() < 0.022) & (rail_depth > -0.018) & (rail_depth < 0.014)
        return rail & (z > cls.original_grip_z[0]) & (z < cls.original_grip_z[1]), rail_depth

    def touched_handle(self, obs):
        angle = obs.read("actor/freezer_south/qpos")[:, 0]
        points = obs.read("sensor/door_fingers/contact_pos_w")
        origins = obs.read("scene/env_origin/world")
        radial, depth, height, _ = self.contact_coordinates(angle, points, origins)
        in_handle, _ = self.handle_region(radial, depth, height)
        return in_handle.flatten(1).any(-1)


    def extract_route(self, obs):
        pose = self.freezer.target_pose(obs)
        return [FINISH if grip and clear else "extract" if grip else "grasp"
                for grip, clear in zip(self.freezer.target_held(obs, pose), self.freezer.target_clear(obs, pose))]


    @cached_property
    def check(self):
        return Check(
            name=self.task_name, process_check_score=80, initial_state="open",
            final_check_score=20, final_check=self.protected_bottles_upright,
            process_nodes=(
                milestone("open", 0, "Make contact with the built-in door grip.",
                          transitions={"door_contact": self.touched_handle}),
                milestone("door_contact", 8, "Open the freezer door past 72 degrees.",
                          transitions={"grasp": self.freezer.door_open}),
                milestone("grasp", 28, "Locate and grasp the requested drink.",
                          transitions={"extract": lambda obs: self.freezer.target_held(obs, self.freezer.target_pose(obs))}),
                milestone("extract", 52, "Keep the requested drink held until fully outside.",
                          transition=self.extract_route, targets=("grasp", "extract", FINISH)),
            ),
        )
