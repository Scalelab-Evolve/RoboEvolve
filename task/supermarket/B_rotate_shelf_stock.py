"""Sort four adjacent dated rice bags into front and rear rows."""

from functools import cached_property
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from plugin.check import FINISH, Check
from task.registry import task

from .common import (
    DEPTHS, TRAIN_HEIGHTS, SHELF_SPAWN_GAP,
    reachable, SHELF_POSTURE,
    LANES,
    ShelfEpisode,
    BaseSupermarketTask, SHELF_ROBOT_POSE, ShelfObservations,
    configure_shelf, declare_shelf_contacts, add_shelf_stock,
    grid_cells,
    milestone,
    rice,
    sample_dates,
    settled_states,
    stock_grid,
    upright_goods,
)

DATED_BAGS = ("batch_0", "batch_1", "batch_2", "batch_3")
EARLY_BAGS = DATED_BAGS[:2]
LATE_BAGS = DATED_BAGS[2:]
# Leave room for a second bag behind the price rail during temporary placement.
SHELF_SETBACK = .070
ROTATION_DEPTHS = tuple(depth - SHELF_SETBACK for depth in DEPTHS)
ROW_BOUNDARY = sum(ROTATION_DEPTHS) / 2
GRIP = Rotation.from_euler("ZY", (pi, .32))
GRIP_OFFSET = np.array([.008, 0., .111])
RAIL_LIFT = .092
AISLE_X = .665


@task("supermarket.B_rotate_shelf_stock", category="tabletop")
class B_RotateShelfStock(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    home_tolerance = {}
    grasp_names = contact_actors = DATED_BAGS
    protection_up = .98
    working_shelves = ((2, 1),)
    robot_pose = (SHELF_ROBOT_POSE[0] - SHELF_SETBACK, *SHELF_ROBOT_POSE[1:])
    heights = TRAIN_HEIGHTS
    base_jitter = (.04, .25)
    # A 91.5 mm pack needs clearance for the open fingers on both rows.
    lane_centers = tuple(-4.98 + .123 * (i - (len(LANES) - 1) / 2) for i in range(len(LANES)))
    products = {
        **{name: rice() for name in DATED_BAGS},
        **{f"stock_{i}": rice() for i in range(len(grid_cells()) - len(DATED_BAGS))},
    }

    @cached_property
    def shelf(self):
        return ShelfObservations(self)

    def instruction(self, env_id):
        return (
            "Arrange the four date-labeled rice bags in their two adjacent columns on the middle shelf. "
            "Place the two bags with the earliest production dates in the front slots and the other two "
            "in the rear slots. Either left-to-right order is fine within each row. "
            "Leave the four bags stable and all bags upright on their shelves."
        )

    def configure_world(self, cfg):
        super().configure_world(cfg)
        configure_shelf(self, cfg)

    def architecture(self):
        super().architecture()
        declare_shelf_contacts(self)

    def resample_episode(self, rng, layout):
        first = rng.randrange(len(self.lane_centers) - 1)
        lanes = (first, first + 1)
        swapped_lanes = rng.choice(((lanes[0],), (lanes[1],), lanes))
        early = rng.sample(EARLY_BAGS, len(EARLY_BAGS))
        late = rng.sample(LATE_BAGS, len(LATE_BAGS))
        cells = [cell for cell in grid_cells() if cell[1] not in lanes]
        assignments = {cell: f"stock_{i}" for i, cell in enumerate(cells)}
        for lane, older, newer in zip(lanes, early, late):
            front, rear = (newer, older) if lane in swapped_lanes else (older, newer)
            assignments[0, lane], assignments[1, lane] = front, rear
        poses = stock_grid(rng, self, assignments, lanes=self.lane_centers, depths=ROTATION_DEPTHS)
        # Draw after placement to preserve the lane layout for existing episode IDs.
        days = sorted(sample_dates(rng, len(DATED_BAGS)))
        products = self.products.copy()
        for name, day in zip(DATED_BAGS, days, strict=True):
            products[name] = rice(day)
        add_shelf_stock(layout, poses, products)
        episode = ShelfEpisode(poses, products, assignments[1, swapped_lanes[0]], None)

        def can_exchange(base):
            for lane in swapped_lanes:
                front, rear = assignments[0, lane], assignments[1, lane]
                arm = "fl" if poses[rear][1] < base[1] else "fr"
                grasp = np.asarray(poses[rear][:3]) + GRIP_OFFSET
                if not all(reachable(base, arm, point, GRIP, SHELF_POSTURE) for point in (
                    grasp, grasp + [0., 0., RAIL_LIFT], [AISLE_X, grasp[1], grasp[2] + RAIL_LIFT],
                )):
                    return False
                if exchange_sites(episode, front, base, arm) is None:
                    return False
            return True

        self.complete_layout(rng, layout, accept_base=can_exchange)
        return episode

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.settling.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    @staticmethod
    def in_goal_slot(poses, goals):
        return (poses[..., :3] - goals[..., :3]).norm(dim=-1) <= .020 + 1e-6

    def all_bags_upright(self, obs):
        poses, homes = self.shelf.product_poses(obs, tuple(self.products))
        return upright_goods(poses, homes[..., 2] - SHELF_SPAWN_GAP, min_up=self.protection_up, drop=.008).all(-1)

    def arrangement(self, poses, homes):
        front_slots = homes[..., 0] > ROW_BOUNDARY
        matches = self.in_goal_slot(poses[:, :, None], homes[:, None])
        front = (matches[:, :2].any(dim=1) & front_slots).sum(dim=1)
        rear = (matches[:, 2:].any(dim=1) & ~front_slots).sum(dim=1)
        # Each exchange fills a front slot with an older bag and a rear slot with a newer bag.
        initial_pairs = front_slots[:, :2].sum(dim=1)
        pairs = torch.minimum(front, rear)
        seated = ((poses[..., 2] - homes[..., 2] + SHELF_SPAWN_GAP).abs() <= .010 + 1e-7).all(-1)
        return pairs, initial_pairs, (pairs == 2) & seated

    def fingers_clear(self, obs):
        pads = torch.stack([self.shelf.contacts(obs, name)[0] for name in DATED_BAGS], dim=1)
        return ~pads.flatten(1).any(1)

    def rotate(self, obs):
        poses, homes = self.shelf.product_poses(obs, DATED_BAGS)
        pairs, initial_pairs, arranged = self.arrangement(poses, homes)
        states = settled_states(obs, arranged & self.fingers_clear(obs), poses, self.settling, "arrange")
        return ["settle" if state == "arrange" and placed == 2 else
                "one_exchange" if state == "arrange" and placed > initial else state
                for state, placed, initial in zip(states, pairs, initial_pairs)]

    def stable_and_protected(self, obs):
        poses, homes = self.shelf.product_poses(obs, DATED_BAGS)
        _, _, arranged = self.arrangement(poses, homes)
        return arranged & self.fingers_clear(obs) & self.all_bags_upright(obs)

    @cached_property
    def check(self):
        stages = {
            "arrange": (0, "Arrange the dated bags by row."),
            "one_exchange": (40, "One of the two required exchanges is complete."),
            "settle": (80, "All four bags are in the correct rows."),
        }
        return Check(
            name=self.task_name, process_check_score=80, initial_state="arrange",
            final_check_score=20, final_check=self.stable_and_protected,
            process_nodes=(
                milestone(state, score, description, transition=self.rotate, targets=(*stages, FINISH))
                for state, (score, description) in stages.items()
            ),
        )


def staging_sites(poses, front, arm, product):
    """Pack into the strip behind the price rail, leaving the exchange lane clear."""
    width, depth, _ = product.dimensions
    x, y, z = poses[front][:3]
    # Inside faces of the original middle shelf's two guards and front rail.
    for direction in ((-1, 1) if arm == "fl" else (1, -1)):
        for distance in (.170, .325, .220, .375, .155, .305):
            lane = y + direction * distance
            if not -5.6265 + .078 < lane < -4.287 - .078:
                continue
            edge = max((p[0] + depth / 2 for p in poses.values()
                        if abs(p[1] - lane) < width + .010), default=x - depth / 2)
            if .5885 - edge > depth + .005:
                yield np.array([(.5885 + edge) / 2, lane, z])


def exchange_sites(episode, front, base, arm):
    """Reserve two nonoverlapping parking spots outside the working column."""
    product = episode.products[front]
    shoulder = base[1] + (-.297 if arm == "fl" else .3063)
    candidates = sorted(staging_sites(episode.poses, front, arm, product),
                        key=lambda site: abs(site[1] - shoulder))
    available = []
    for site in candidates:
        if not all(reachable(base, arm, point, GRIP, SHELF_POSTURE) for point in (
            site + GRIP_OFFSET, site + GRIP_OFFSET + [0., 0., RAIL_LIFT],
            [AISLE_X, site[1], site[2] + GRIP_OFFSET[2] + RAIL_LIFT],
        )):
            continue
        for other in available:
            if abs(site[1] - other[1]) > product.dimensions[0] + .045:
                return other, site
        available.append(site)
    return None
