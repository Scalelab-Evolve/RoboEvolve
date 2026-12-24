"""Read three different shelf barcodes with a mobile ALOHA carrying the original gun."""

from dataclasses import dataclass
from functools import cached_property, partial
from itertools import product

import numpy as np
import torch

from plugin.check import FINISH, Check
from plugin.randomizer import jitter_xy
from roboevolve.scene.actor import configure_body
from task.registry import task
from .common import (
    ROOM, EXPIRY_ASSETS, EXPIRY_CODES, EXPIRY_PRODUCTS, PAD_PATHS,
    AISLE_JITTER, AISLE_POSE,
    TASK_ASSETS, TRAIN_HEIGHTS,
    BaseSupermarketTask, barcode_center, hands_near_box, milestone,
    reads_item, add_scanner,
    settled_states, slot, upright_goods,
)


SKUS = {name: EXPIRY_CODES[name] for name in ("rice_early", "rice_late", "flour")}
SKU_ASSETS = {name: EXPIRY_ASSETS[name] for name in SKUS}


# The two standard bays meet at a vertical guard. Even the widest flour
# package needs 67 mm of clearance plus 45 mm for the lateral jitter.
BAYS = (-6.3758, -4.9568)
BAY_COLUMNS = 8
LANE_Y = tuple(center + .158 * (i - 3.5) for center in BAYS for i in range(BAY_COLUMNS))
GUN_GAPS = tuple(i for i in range(len(LANE_Y)) if i % BAY_COLUMNS <= BAY_COLUMNS - 4)
STOCK = ("rice", "flour", "beans", "coffee")


@dataclass(frozen=True)
class Inventory:
    poses: dict
    labels: dict


@task("supermarket.B_scan_inventory", category="mobile")
class B_ScanInventory(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
        "sensor/scanner",
    )
    pickup_actors = ("scanner",)
    base_jitter = AISLE_JITTER
    working_shelves = ((2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2))
    robot_pose = AISLE_POSE
    actor_poses = {"scanner": (0.469, -4.98, 0.859, 0.0, 0.0, 1.0, 0.0)}

    def configure_world(self, cfg):
        super().configure_world(cfg)
        if cfg.scene.num_envs > 1:
            cfg.scene.replicate_physics = False  # Each environment has its own stock geometry.
        self.scans = {}
        self.settle_anchors = {}
        viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
        viewer.eye, viewer.lookat = (3.24, -4.25, 2.02), (0.49, -5.67, 0.95)

    def architecture(self):
        super().architecture()
        self.contact_sensor("gun_pads", "scanner/RigidBody", PAD_PATHS)
        self.optical = add_scanner(self, name="scanner")

    def instruction(self, env_id):
        codes = ", ".join(SKUS.values())
        return (
            f"Use the handheld scanner to scan barcodes {codes} in any order. "
            "Leave the products upright in their shelf positions and keep holding the scanner steady."
        )

    def resample_episode(self, rng, layout):
        marked = list(SKUS)
        rng.shuffle(marked)
        # Keep a four-column opening in the middle tier for the scanner.
        # Every marked package gets a front facing on a different tier.
        gap = rng.choice(GUN_GAPS)
        slots = [(level, lane) for level, lane in product(range(3), range(len(LANE_Y)))
                 if level != 1 or lane not in range(gap, gap + 4)]
        labels = {(level, rng.choice([i for tier, i in slots if tier == level])): name
                  for level, name in enumerate(marked)}
        gun_y = (LANE_Y[gap] + LANE_Y[gap + 3]) / 2
        # The ordinary front rail starts at x=.5885. Keep even the
        # forward-most scanner (.0811 half-length) behind it during lift.
        scanner = jitter_xy(rng, (self.actor_poses["scanner"][0], gun_y, *self.actor_poses["scanner"][2:]),
                            x=.035, y=.08)
        layout.actor("scanner", "rigid", ROOM / self.store["scanner"]["file"], scanner,
                     configure_prim=configure_body)
        poses = {}
        stock = 0
        previous = None
        drift = 0.
        for level, lane in slots:
            # A reflected random walk preserves each column's uniform ±45 mm
            # marginal while keeping at least 138 mm between adjacent centres.
            if lane % BAY_COLUMNS and previous == (level, lane - 1):
                x, drift = jitter_xy(rng, (.498, drift), x=.035, y=.020)
                if abs(drift) > .045:
                    drift = float(np.copysign(.090 - abs(drift), drift))
            else:
                x, drift = jitter_xy(rng, (.498, 0.), x=.035, y=.045)
            previous = (level, lane)
            y = LANE_Y[lane] + drift
            for row in range(2):
                name = labels.get((level, lane)) if row == 0 else None
                if name is None:
                    name = f"stock_{stock}"
                    stock += 1
                poses[name] = slot(x - row * .128, y, TRAIN_HEIGHTS[level])
        # Fixed declaration order keeps asset assignment independent of the batch.
        for name in (*SKUS, *(f"stock_{i}" for i in range(stock))):
            asset = SKU_ASSETS.get(name) or TASK_ASSETS / rng.choice(STOCK) / "0/object.usda"
            layout.actor(name, "rigid", asset, poses[name], configure_prim=configure_body)
        # Choose a pre-fitted patch for the sampled height. The reader
        # and the scorer must use the center of the actual reference.
        # Variants 1, 0 and 2 correspond to the low, central and high prints.
        variants = {name: rng.choice((1, 0, 2)) for name in SKUS}
        self.complete_layout(rng, layout, barcode_variants=variants)
        return Inventory(poses, {name: barcode_center(EXPIRY_PRODUCTS[name][0], variant)
                                 for name, variant in variants.items()})

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.scans.pop(env, None)
            self.settle_anchors.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def neighbors_upright(self, obs):
        names = tuple(self.episodes[0].poses)
        poses = torch.stack([obs.read(f"actor/{n}/pose") for n in names], 1)
        home_z = poses.new_tensor([[self.episodes[env].poses[name][2] for name in names] for env in obs.env_ids])
        return upright_goods(poses, home_z, min_up=2 * .983**2 - 1, drop=.015).all(-1)

    def scan(self, obs, *, picking=False):
        box = obs.read("actor/scanner/bbox")
        # Once lifted, the reader may descend to scan lower shelves.
        held = hands_near_box(obs, box).any(1) & (box[:, 0, 2] > .10)
        pickup = held & (box[:, 0, 2] >= TRAIN_HEIGHTS[1] + .010 - 1e-7) if picking else held
        counts = []
        for row, env in enumerate(obs.env_ids):
            history = self.scans.setdefault(env, set())
            if held[row]:
                labels = self.episodes[env].labels
                for name, code in SKUS.items():
                    if code not in history and reads_item(obs, row, name, labels[name], self.optical, code):
                        history.add(code)
                        break
            counts.append(len(history))
        valid = [count == len(SKUS) and grip for count, grip in zip(counts, held)]
        settled = settled_states(obs, valid, obs.read("actor/scanner/pose")[:, None], self.settle_anchors, "settle")
        return [("scan" if grip else "pick", "one", "two", state)[count]
                for count, grip, state in zip(counts, pickup, settled)]

    @cached_property
    def check(self):
        scores = {"pick": 0, "scan": 12, "one": 28, "two": 52, "settle": 68}
        return Check(
            name=self.task_name, process_check_score=80,
            initial_state="pick",
            final_check_score=20, final_check=self.neighbors_upright,
            process_nodes=[
                milestone(
                    state,
                    score,
                    state,
                    transition=partial(self.scan, picking=state == "pick"),
                    targets=(*scores, FINISH),
                )
                for state, score in scores.items()
            ],
        )
