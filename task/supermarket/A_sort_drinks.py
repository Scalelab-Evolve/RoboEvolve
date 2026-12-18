"""Clear an occupied freezer facing and sort one misplaced bottle into it."""
from functools import cached_property


from plugin.check import FINISH, Check
from roboevolve.utils.pose import Pose
from task.registry import task

from .common import (
    BaseSupermarketTask, DEPTH_PITCH, DRINKS, FREEZER_BASE_JITTER, FREEZER_LANES, FREEZER_ROBOT_POSE, FreezerEpisode,
    FreezerObservations, LEVEL_Z, add_bottles, bottle_pose,
    configure_freezer, declare_bottle_contacts, freezer_door_options, freezer_station, milestone, settled_states,
)


@task("kitchen.A_sort_drinks", category="tabletop")
class A_SortDrinks(BaseSupermarketTask):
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
    # Actors 0 and 1 are reserved for the transferable bottle and front blocker.
    level_heights = LEVEL_Z
    rows = 7
    bottles = {f"{drink.sku}_{index}": drink for drink in DRINKS for index in range(63)}
    contact_actors = tuple(f"{drink.sku}_{index}" for drink in DRINKS for index in (0, 1))

    def configure_world(self, cfg):
        super().configure_world(cfg)
        configure_freezer(self, cfg)

    def architecture(self):
        super().architecture()
        declare_bottle_contacts(self)

    def resample_episode(self, rng, layout):
        drinks = list(DRINKS)
        rng.shuffle(drinks)
        destination, source = rng.sample(range(3), 2)
        lane, base, shift = freezer_station(self, rng, source, destination)
        x = FREEZER_LANES[lane]
        target = f"{drinks[destination].sku}_0"
        blocker = f"{drinks[destination].sku}_1"
        poses = {}
        for level, drink in enumerate(drinks):
            positions = list(FREEZER_LANES)
            if level == destination == 2:
                # The upper wrist reaches deepest here. Spread the two immediate
                # neighbors by 8 mm while keeping every lane stocked and straight.
                if lane > 0:
                    positions[lane - 1] -= .008
                if lane + 1 < len(positions):
                    positions[lane + 1] += .008
            cells = [self.cell(position, level, row) for row in range(self.rows) for position in positions]
            if level == destination:
                # The opening for the push is behind an occupied facing.
                cells.remove(self.cell(x, level, 1))
                cells.remove(self.cell(x, level))
                cells = [self.cell(x, source), self.cell(x, level), *cells]
            if level == source:
                cells[cells.index(self.cell(x, level))] = self.cell(x, level, self.rows)
            poses.update({f"{drink.sku}_{index}": position for index, position in enumerate(cells)})
        episode = FreezerEpisode(poses, target, source, destination, blocker)
        return add_bottles(self, layout, episode, rng, base=base, shift=shift)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.settle_anchors.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    @cached_property
    def freezer(self):
        return FreezerObservations(self)

    @classmethod
    def cell(cls, x, level, row=0):
        return bottle_pose(x, level, row, heights=cls.level_heights)

    def instruction(self, env_id):
        return (
            "You are in the supermarket's drinks section, facing an open freezer with three shelves. "
            "The drinks on each shelf are usually of the same kind. One drink is out of place "
            "and could be on any shelf. "
            "You can move either arm a little to see how its wrist-camera view changes. "
            "You can also try opening and closing either gripper in free space to see how it responds. "
            "Find the misplaced drink and return it to the shelf with matching drinks. "
            "If the front row is full, look for space behind a front bottle that you could push back "
            "to make room. Keep the other drinks upright and on their shelves."
        )

    def correct_shelf(self, obs, pose):
        levels = [self.episodes[env].destination for env in obs.env_ids]
        front = pose.new_tensor([self.cell(0., level)[1] for level in levels])
        rear = pose.new_tensor([self.cell(0., level, self.rows - 1)[1] for level in levels])
        height = pose.new_tensor([self.level_heights[level] for level in levels])
        half_lane = (FREEZER_LANES[1] - FREEZER_LANES[0]) / 2
        return (
            (pose[:, 0] >= FREEZER_LANES[0] - half_lane)
            & (pose[:, 0] <= FREEZER_LANES[-1] + half_lane)
            & (pose[:, 1] >= rear - DEPTH_PITCH / 2)
            & (pose[:, 1] <= front + DEPTH_PITCH / 2)
            & ((pose[:, 2] - height).abs() < .025)
            & (Pose(pose).R[:, 2, 2] > .985)
        )

    def neighbors_upright(self, obs):
        return self.freezer.protected_bottles_upright(obs, min_up=.92, drop=.035)

    def grasp_route(self, obs):
        return ["relocate" if held else "grasp" for held in self.freezer.target_held(obs, self.freezer.target_pose(obs))]

    def relocate_route(self, obs):
        return ["settle" if placed else "relocate"
                for placed in self.correct_shelf(obs, self.freezer.target_pose(obs))]

    def settle_route(self, obs):
        pose = self.freezer.target_pose(obs)
        placed = self.correct_shelf(obs, pose)
        released = ~self.freezer.target_contacts(obs).any(dim=(1, 2))
        states = settled_states(obs, placed & released, pose[:, None], self.settle_anchors, "settle")
        return [state if in_shelf else "relocate" for state, in_shelf in zip(states, placed)]

    @cached_property
    def check(self):
        return Check(
            name=self.task_name, process_check_score=80, initial_state="grasp",
            final_check_score=20, final_check=self.neighbors_upright,
            process_nodes=(
                milestone("grasp", 0, "Grasp the misplaced bottle.",
                          transition=self.grasp_route, targets=("grasp", "relocate")),
                milestone("relocate", 30, "The misplaced bottle has been grasped.",
                          transition=self.relocate_route, targets=("relocate", "settle")),
                milestone("settle", 60, "Release the bottle on the shelf for matching drinks.",
                          transition=self.settle_route, targets=("relocate", "settle", FINISH)),
            ),
        )
