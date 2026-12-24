"""Find one named drink among mixed packages in the open freezer."""
from dataclasses import replace
from functools import cached_property

from plugin.check import FINISH, Check
from task.registry import task

from .common import (
    BOLT_FROG, BREWSKI, mixed_drink_layout, mixed_drink_stock,
    DRINKS, FREEZER_BASE_JITTER, FREEZER_ROBOT_POSE, LEVEL_Z,
    BaseSupermarketTask, FreezerEpisode, FreezerObservations, configure_freezer, declare_bottle_contacts, freezer_door_options,
    milestone, add_bottles, freezer_station, settled_states,
)


@task("supermarket.B_get_drink", category="tabletop")
class B_GetDrink(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    robot_pose = FREEZER_ROBOT_POSE
    base_jitter = FREEZER_BASE_JITTER
    working_freezer_levels = (0, 1, 2)
    actor_options = {"freezer_south": freezer_door_options(open_door=True)}
    level_heights = LEVEL_Z
    shelves = (0, 1, 2)
    requested_drinks = (*DRINKS[:2], BREWSKI, BOLT_FROG)
    pickup_actors = contact_actors = tuple(drink.bottle_name for drink in requested_drinks)

    def configure_world(self, cfg):
        super().configure_world(cfg)
        configure_freezer(self, cfg)
        stock = mixed_drink_stock(self.shelves, self.requested_drinks)
        self.bottles = {name: drink for name, (drink, _) in stock.items()}
        self.bottle_layout = mixed_drink_layout(stock, self.shelves, self.contact_actors)

    def instruction(self, env_id):
        target = self.episodes[env_id].target
        return (
            f"Take the {self.bottles[target].label} out of the freezer and hold it steady, fully clear "
            "of the cabinet. Keep the other drinks upright and on their shelves."
        )

    def architecture(self):
        super().architecture()
        declare_bottle_contacts(self)

    def resample_episode(self, rng, layout):
        source = rng.choice(self.shelves)
        lane, base, shift = freezer_station(self, rng, source)
        slots = replace(self.bottle_layout, target_slots={source: ((source, lane, 0),)})
        poses, target, source = slots.resolve(rng)
        episode = FreezerEpisode(poses, target, source)
        return add_bottles(self, layout, episode, rng, base=base, shift=shift)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.settle_anchors.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    @cached_property
    def freezer(self):
        return FreezerObservations(self)

    def grasp_route(self, obs):
        pose = self.freezer.target_pose(obs)
        outside = self.freezer.taken(obs) & self.freezer.door_open(obs)
        states = settled_states(obs, outside, pose[:, None], self.settle_anchors, "grasp", waiting="hold")
        return [state if clear else "extract" if up else "grasp"
                for state, clear, up in zip(states, outside, self.freezer.lifted_at_source(obs))]

    def extract_route(self, obs):
        pose = self.freezer.target_pose(obs)
        held = self.freezer.carried(obs, pose) & self.freezer.door_open(obs)
        clear = self.freezer.target_clear(obs, pose)
        states = settled_states(obs, held & clear, pose[:, None], self.settle_anchors, "extract", waiting="hold")
        return [state if grip else "grasp" for state, grip in zip(states, held)]

    @cached_property
    def check(self):
        return Check(
            name=self.task_name, process_check_score=80, initial_state="grasp",
            final_check_score=20, final_check=self.protected_bottles_upright,
            process_nodes=(
                milestone("grasp", 0, "Find and grasp the requested drink on its shelf.",
                          transition=self.grasp_route, targets=("grasp", "extract", "hold", FINISH)),
                milestone("extract", 40, "Withdraw the requested drink while holding it.",
                          transition=self.extract_route, targets=("grasp", "extract", "hold", FINISH)),
                milestone("hold", 60, "Hold the extracted drink steady for 20 control steps.",
                          transition=self.extract_route, targets=("grasp", "extract", "hold", FINISH)),
            ),
        )

    def protected_bottles_upright(self, obs):
        return self.freezer.protected_bottles_upright(obs)
