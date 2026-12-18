"""Pick the requested drink from the middle freezer shelf."""
from dataclasses import replace
from functools import cached_property

from plugin.check import FINISH, Check
from plugin.randomizer import RandomSlots
from plugin.tool.check import GraspTracker, measure_grasp, tipped_over
from task.registry import task

from .common import (
    AMBER, BaseSupermarketTask, DRINKS, Drink, FREEZER_BASE_JITTER, FREEZER_HANDS,
    FREEZER_LANES, FREEZER_ROBOT_POSE, FreezerEpisode, FreezerObservations,
    HAND_EXPLORATION_HINT, PICK_LANES, WINE, add_bottles, bottle_pose, configure_freezer,
    declare_bottle_contacts, freezer_door_options, freezer_station, milestone,
)

@task("kitchen.A_get_drink", category="tabletop")
class A_GetDrink(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    robot_pose = FREEZER_ROBOT_POSE
    base_jitter = FREEZER_BASE_JITTER
    working_freezer_levels = (1,)
    actor_options = {"freezer_south": freezer_door_options(open_door=True)}
    shelf = 1
    tip_angle_deg = 60.
    requested_drinks = DRINKS[:2]
    contact_actors = tuple(drink.sku for drink in requested_drinks)

    def configure_world(self, cfg):
        super().configure_world(cfg)
        lanes = range(len(FREEZER_LANES))
        front = tuple((lane, row) for lane in lanes for row in (0, 1))
        slots = front + tuple((lane, 2) for lane in lanes)
        poses = {(lane, row): bottle_pose(FREEZER_LANES[lane], self.shelf, row) for lane, row in slots}
        self.bottle_layout = RandomSlots(
            actors=tuple(self.bottles),
            candidates=self.contact_actors,
            layouts={self.shelf: poses},
            target_slots=tuple((lane, 0) for lane in PICK_LANES),
            candidate_slots=front,
        )
        configure_freezer(self, cfg)

    def instruction(self, env_id: int) -> str:
        episode = self.episodes[env_id]
        drink = self.bottles[episode.target]
        return (
            "You are in the supermarket's drinks section, facing an open freezer with rows of drinks. "
            "The middle shelf is a good place to start looking for the brand label. "
            f"{HAND_EXPLORATION_HINT} "
            f"Find a bottle of {drink.label}, take it out, and hold it clear of the cabinet. "
            "You may recover a fallen bottle and finish the task, but tipping the target bottle "
            "costs the protection bonus. Keep the other drinks upright and on their shelves."
        )

    def architecture(self):
        super().architecture()
        declare_bottle_contacts(self)

    def resample_episode(self, rng, layout):
        source = self.shelf
        lane, base, shift = freezer_station(self, rng, source)
        slots = replace(self.bottle_layout, target_slots=((lane, 0),))
        poses, target, source = slots.resolve(rng)
        episode = FreezerEpisode(poses, target, source)
        return add_bottles(self, layout, episode, rng, base=base, shift=shift)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for tracker in self.grasp_trackers:
            tracker.reset(session.env_ids)
        for env in session.env_ids:
            self.settle_anchors.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    @cached_property
    def freezer(self):
        return FreezerObservations(self)

    @cached_property
    def bottles(self) -> dict[str, Drink]:
        """The two branded bottles share the first two rows with amber and water."""
        lanes = len(FREEZER_LANES)
        return {
            **{drink.sku: drink for drink in self.requested_drinks},
            **{f"amber_{i}": AMBER for i in range(lanes - 1)},
            **{f"water_{i}": DRINKS[2] for i in range(lanes - 1)},
            **{f"wine_{i}": WINE for i in range(lanes)},
        }

    @cached_property
    def grasp_trackers(self):
        return tuple(GraspTracker(grace_steps=3, max_slip=.010, max_angle_deg=12, max_spread=.005)
                     for _ in FREEZER_HANDS)

    def _grasps(self, obs, pose, *, establish=False):
        actor = self.freezer.grasp_actor(obs, pose)
        return [
            tracker.update(obs, measure_grasp(obs, actor, hand, max_distance=.070), establish=establish)
            for hand, tracker in zip(FREEZER_HANDS, self.grasp_trackers, strict=True)
        ]

    def grasp_route(self, obs):
        pose = self.freezer.target_pose(obs)
        left, right = self._grasps(obs, pose, establish=True)
        return ["extract" if grasped else "grasp" for grasped in (left.confirmed | right.confirmed)]

    def extract_route(self, obs):
        pose = self.freezer.target_pose(obs)
        left, right = self._grasps(obs, pose)
        held = left.maintained | right.maintained
        extracted = (left.confirmed | right.confirmed) & self.freezer.target_clear(obs, pose) & (pose[:, 2] > .45)
        return [FINISH if grip and clear else "extract" if grip else "grasp"
                for grip, clear in zip(held, extracted)]

    def target_upright(self, obs):
        return ~tipped_over(self.freezer.target_pose(obs), angle_deg=self.tip_angle_deg)

    @cached_property
    def check(self):
        return Check(
            name=self.task_name, initial_state="grasp",
            process_check_score=80,
            step_check_score=10, step_check=self.target_upright,
            final_check_score=10, final_check=self.freezer.protected_bottles_upright,
            process_nodes=(
                milestone("grasp", 0, "Find and grasp the requested bottle.",
                        transition=self.grasp_route, targets=("grasp", "extract")),
                milestone("extract", 40, "Requested bottle grasped. Hold it clear of the cabinet.",
                        transition=self.extract_route, targets=("grasp", "extract", FINISH)),
            )
        )
