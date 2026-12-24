"""Reface the one empty lane in the original grain bay."""

from functools import cached_property

import torch

from plugin.check import FINISH, Check
from plugin.tool.check import contact_mask, stable_pose_window
from task.registry import task
from .common import (
    TRAIN_HEIGHTS, DEPTHS,
    LANES,
    ShelfEpisode,
    BaseSupermarketTask, SHELF_ROBOT_POSE, ShelfObservations, shelf_reachable,
    configure_shelf, declare_shelf_contacts, add_shelf_stock,
    grid_cells, milestone,
    rice,
    stock_grid, upright_goods,
)


@task("supermarket.A_restock_shelf", category="tabletop")
class A_RestockShelf(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    working_shelves = ((2, 1),)
    robot_pose = SHELF_ROBOT_POSE
    base_jitter = (.045, .25)
    heights = TRAIN_HEIGHTS
    home_tolerance = {"vertical": .009}
    pickup_actors = contact_actors = ("back_rice",)
    products = {
        name: rice()
        for name in ("back_rice", *(f"stock_{i}" for i in range(18)))
    }

    @cached_property
    def shelf(self):
        return ShelfObservations(self)

    def instruction(self, env_id):
        return (
            "Grasp the rice bag directly behind the gap in the front row and move it into that gap. "
            "Release it and leave it standing steadily with its front facing the aisle. "
            "Keep the other bags upright and on their shelves."
        )

    def configure_world(self, cfg):
        super().configure_world(cfg)
        configure_shelf(self, cfg)

    def architecture(self):
        super().architecture()
        declare_shelf_contacts(self)

    def resample_episode(self, rng, layout):
        lane = rng.randrange(len(LANES))
        # Leave clearance for the wrist housing behind both open pads.
        # Move each bank together so the other columns keep their spacing.
        lanes = [y + .035 * ((i > lane) - (i < lane)) for i, y in enumerate(LANES)]
        cells = [cell for cell in grid_cells() if cell[1] != lane]
        assignments = {cell: f"stock_{i}" for i, cell in enumerate(cells)}
        assignments[1, lane] = "back_rice"
        poses = stock_grid(rng, self, assignments, lanes=lanes, depths=DEPTHS)
        add_shelf_stock(layout, poses, self.products)
        rear = poses["back_rice"]
        destination = (rear[0] + DEPTHS[0] - DEPTHS[1], *rear[1:])
        self.complete_layout(rng, layout, accept_base=lambda base: shelf_reachable(base, rear))
        return ShelfEpisode(poses, self.products, "back_rice", destination)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.settling.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def destination_state(self, obs):
        pose = self.shelf.pose(obs, "back_rice")
        destination = pose.new_tensor([self.episodes[env].destination for env in obs.env_ids])
        placed = self.shelf.at_pose(pose, destination, vertical=.009, alignment=.995)
        touching = contact_mask(obs.read("sensor/back_rice_pads/contact_pos_w")).any(-1)
        return pose, placed & ~touching

    def delivered(self, obs):
        return self.destination_state(obs)[1]

    def final_check(self, obs):
        """Require 20 consecutive control observations during the final wait."""
        poses, released = self.destination_state(obs)

        stable = stable_pose_window(obs, poses, released, self.settling, by_world=False)
        if not any(stable):
            return torch.zeros_like(released, dtype=torch.long)
        neighbors = tuple(name for name in self.products if name != "back_rice")
        poses, homes = self.shelf.product_poses(obs, neighbors)
        protected = upright_goods(poses, homes[..., 2], min_up=.84, drop=.026).all(-1)
        return torch.as_tensor(stable, device=poses.device) * (12 + 20 * protected)

    @cached_property
    def check(self):
        return Check(
            name=self.task_name, process_check_score=68, initial_state="setup",
            final_check_score=32, final_check=self.final_check,
            process_nodes=(
                milestone("setup", 0, "Awaiting the seeded shelf arrangement.",
                          transitions={FINISH: self.delivered, "pick": self.shelf.start}),
                milestone("pick", 0, "Lift the requested product from its original cell.",
                          transitions={FINISH: self.delivered, "carry": self.shelf.lifted}),
                milestone("carry", 28, "Release the product in the target cell.",
                          transitions={FINISH: self.delivered}),
            ),
        )
