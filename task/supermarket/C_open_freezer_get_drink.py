"""Open the original south freezer with the mobile ALOHA and extract a named drink."""
from functools import cached_property
from math import cos, pi, radians, sin


from plugin.check import FINISH, Check
from task.registry import task

from .common import (
    BOLT_FROG, BREWSKI, mixed_drink_layout, mixed_drink_stock,
    DRINKS, LEVEL_Z, BaseSupermarketTask, FreezerEpisode,
    FreezerObservations, configure_freezer, declare_bottle_contacts, freezer_door_options, add_bottles,
    PAD_PATHS, milestone,
)


@task("supermarket.C_open_freezer_get_drink", category="mobile")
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
    pickup_actors = contact_actors = tuple(drink.bottle_name for drink in requested_drinks)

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
            f"Fully open the freezer door by its grip, then take out the {label} and hold it steady, "
            "fully clear of the cabinet. Keep the other drinks upright and on their shelves."
        )


    def extract_route(self, obs):
        pose = self.freezer.target_pose(obs)
        return [FINISH if grip and clear else "extract" if grip else "grasp"
                for grip, clear in zip(self.freezer.carried(obs, pose), self.freezer.target_clear(obs, pose))]


    @cached_property
    def check(self):
        return Check(
            name=self.task_name, process_check_score=80, initial_state="open",
            final_check_score=20, final_check=self.protected_bottles_upright,
            process_nodes=(
                milestone("open", 0, "Start opening the freezer door.",
                          transitions={"grasp": self.freezer.door_open,
                                       "opening": lambda obs: obs.read("actor/freezer_south/qpos")[:, 0] > radians(5)}),
                milestone("opening", 8, "Open the freezer door past 72 degrees.",
                          transitions={"grasp": self.freezer.door_open}),
                milestone("grasp", 28, "Locate and grasp the requested drink.",
                          transitions={FINISH: self.freezer.taken, "extract": self.freezer.lifted}),
                milestone("extract", 52, "Keep the requested drink held until fully outside.",
                          transition=self.extract_route, targets=("grasp", "extract", FINISH)),
            ),
        )
