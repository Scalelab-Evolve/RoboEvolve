"""Reface the one empty lane in the original grain bay."""

from functools import cached_property

import torch

from plugin.check import FINISH, Check
from plugin.tool.check import contact_mask
from task.registry import task
from .common import (
    BaseSupermarketTask, DEPTHS, LANES, SHELF_ROBOT_POSE, ShelfEpisode, ShelfObservations,
    TRAIN_HEIGHTS, add_shelf_stock, configure_shelf, declare_shelf_contacts, grid_cells,
    milestone, rice, shelf_reachable, stock_grid, upright_goods,
)


@task("kitchen.A_restock_shelf", category="tabletop")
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
    home_tolerance = {}
    grasp_names = contact_actors = ("back_rice",)
    products = {
        name: rice()
        for name in ("back_rice", *(f"stock_{i}" for i in range(18)))
    }

    @cached_property
    def shelf(self):
        return ShelfObservations(self)

    def instruction(self, env_id):
        return (
            "You are in the supermarket's grain section, facing shelves with rice bags lined up in rows. "
            "There is a gap in the front row. The middle shelf is a good place to start looking. "
            "You can move either arm a little to see how its wrist-camera view changes. "
            "You can also try opening and closing either gripper in free space to see how it responds. "
            "Grasp the bag directly behind the gap and bring it forward to fill the front row. "
            "Leave its front facing the aisle. "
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

    def final_check(self, obs):
        """Count consecutive physical samples only during the final wait."""
        poses, released = self.destination_state(obs)
        step = obs.metadata["physics_step"]
        stable = []
        for env, pose, valid in zip(obs.env_ids, poses, released):
            if not valid:
                self.settling.pop(env, None)
                stable.append(False)
                continue
            start, previous, anchor = self.settling.get(env, (step, step, None))
            if (anchor is None or not previous <= step <= previous + 1
                    or not self.shelf.at_pose(pose, anchor, planar=.003, vertical=.003, alignment=.999)):
                start, anchor = step, pose.clone()
            self.settling[env] = start, step, anchor
            stable.append(step - start + 1 >= 20)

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
                          transitions={"pick": self.shelf.start}),
                milestone("pick", 0, "Grasp the requested product in its original cell.",
                          transition=self.shelf.pick_transition, targets=("pick", "carry")),
                milestone("carry", 28, "Release the product in the target cell.",
                          transitions={FINISH: lambda obs: self.destination_state(obs)[1]}),
            ),
        )
