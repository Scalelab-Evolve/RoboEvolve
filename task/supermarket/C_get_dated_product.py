"""Retrieve a dated product from the randomized, two-deep C1 shelves."""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property, lru_cache
import json
from pathlib import Path
from math import cos, radians

import torch

from plugin.check import FINISH, Check
from plugin.randomizer import jitter_xy
from plugin.tool.check import height_tolerance
from roboevolve.scene.actor import configure_body
from task.registry import task
from .common import (
    SHELF_FRONT, hands_near_box,
    AISLE_JITTER, AISLE_POSE, DECK_NAMES, RACK_Y, ASSET_ROOT, TASK_ASSETS, Product, ShelfEpisode, slot, date_label, sample_dates,
    PAD_PATHS, BaseSupermarketTask, ShelfObservations,
    milestone, settled_states,
)


C1_ASSET_PATH = TASK_ASSETS.relative_to(ASSET_ROOT)
HEIGHT_RANGES = (
    (.467, .473, .479, .485),
    (.859, .865, .873, .881),
    (1.257, 1.266, 1.275, 1.284),
)
PAIR_GAP = .036
# The ALOHA palm reaches 87 mm to either side of the TCP axis. The narrowest
# stock is about 40 mm wide, leaving a 67 mm overhang and 5 mm for pose error.
MIN_LATERAL_GAP = .072
EDGE_MARGIN = .085
BLOCKS_PER_LEVEL = 6
COLUMNS_PER_LEVEL = 18


@lru_cache(maxsize=4)
def catalog(assets_root=ASSET_ROOT):
    path = Path(assets_root) / C1_ASSET_PATH / "catalog.json"
    return {row["id"]: row for row in json.loads(path.read_text())}


@dataclass(frozen=True)
class StockBlock:
    sku: str
    level: int
    pairs: tuple[tuple[str, str], ...]
    y_bounds: tuple[float, float]


@dataclass(frozen=True)
class DatedShelfEpisode(ShelfEpisode):
    heights: tuple[float, ...]
    blocks: tuple[StockBlock, ...]
    front_obstruction: str | None


def _stock_blocks(rng, source):
    selected = rng.sample(tuple(source), rng.randint(8, len(source)))
    # Cover the complete selected assortment and keep adjacent blocks distinct.
    while True:
        skus = selected + rng.choices(selected, k=3 * BLOCKS_PER_LEVEL - len(selected))
        rng.shuffle(skus)
        layers = []
        for start in range(0, len(skus), BLOCKS_PER_LEVEL):
            kinds = skus[start:start + BLOCKS_PER_LEVEL]
            if any(a == b for a, b in zip(kinds, kinds[1:])):
                break
            counts = [3] * BLOCKS_PER_LEVEL
            span = sum(n * source[sku]["dimensions_m"][1] for sku, n in zip(kinds, counts))
            free = RACK_Y[1] - RACK_Y[0] - 2 * EDGE_MARGIN
            gap = (free - span) / (COLUMNS_PER_LEVEL - 1)
            if gap < MIN_LATERAL_GAP:
                break
            layers.append((tuple(zip(kinds, counts)), gap))
        if len(layers) == 3:
            return layers


def sample_stock(rng, assets_root=ASSET_ROOT):
    source = catalog(assets_root)
    heights = tuple(rng.choice(options) for options in HEIGHT_RANGES)
    layers = _stock_blocks(rng, source)
    occurrences = Counter()
    for blocks, _ in layers:
        for sku, count in blocks:
            occurrences[sku] += count
    dates = {
        sku: iter(sample_dates(rng, 2 * count))
        for sku, count in occurrences.items()
    }
    poses, products = {}, {}
    regions = []
    front_by_rear = {}
    for level, (height, (blocks, gap)) in enumerate(zip(heights, layers)):
        left = RACK_Y[0] + EDGE_MARGIN
        lane = 0
        for sku, count in blocks:
            model = source[sku]
            depth, width, product_height = model["dimensions_m"]
            dimensions = depth, width, product_height
            block_width = count * width + (count - 1) * gap
            pairs = []
            for column in range(count):
                y = left + width / 2 + column * (width + gap)
                # Keep the 36 mm gap and common center line within each pair.
                front_x, y = jitter_xy(rng, (.616 - depth / 2, y), x=.010, y=0.)
                rear_x = front_x - depth - PAIR_GAP
                front, rear = (f"s{level}_{lane:02d}_{rank}" for rank in ("front", "rear"))
                lane += 1
                days = sorted((next(dates[sku]), next(dates[sku])))
                for name, x, day in zip((front, rear), (front_x, rear_x), days):
                    products[name] = Product(sku, model["name"], day, model["source"],
                                             dimensions, model["grasp_m"])
                    poses[name] = slot(x, y, height, quarter_turn=False)
                pairs.append((front, rear))
                front_by_rear[rear] = front
            regions.append(StockBlock(sku, level, tuple(pairs), (left, left + block_width)))
            left += block_width + gap
    target = rng.choice(tuple(products))
    if target.startswith("s0_"):
        target = rng.choice(tuple(name for name in products if not name.startswith("s0_")))
    return DatedShelfEpisode(poses, products, target, None, heights, tuple(regions),
                             front_by_rear.get(target))


@task("supermarket.C_get_dated_product", category="mobile")
class C_GetDatedProduct(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    home_tolerance = {"planar": .027, "alignment": .985}
    base_jitter = AISLE_JITTER
    robot_pose = AISLE_POSE
    assets_root = ASSET_ROOT

    @cached_property
    def shelf(self):
        return ShelfObservations(self)

    def instruction(self, env_id):
        episode = self.episodes[env_id]
        wanted = episode.products[episode.target]
        return (
            f"Take the {wanted.label} with production date {wanted.date} off the shelf and hold it "
            "entirely past the shelf front. For a rear target, hold the front item with one arm while "
            "retrieving the target with the other. Return the front item upright to its original slot "
            "and release it while still holding the target. Leave all other goods in their original poses."
        )

    def configure_world(self, cfg):
        super().configure_world(cfg)
        # Each slot can have different rigid geometry in different envs.
        # Sharing env 0 physics can give other products the wrong contacts.
        if cfg.scene.num_envs > 1:
            cfg.scene.replicate_physics = False
        self.settling = {}
        viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
        viewer.eye = (2.65, -4.01, 1.75)
        viewer.lookat = (.49, -5.64, .90)

    def architecture(self):
        if self.assets_root != self.asset_resources.assets_root:
            self.assets_root = self.asset_resources.assets_root
        super().architecture()
        for name in self.product_names:
            self.contact_sensor(f"{name}_pads", f"{name}/RigidBody", PAD_PATHS)

    @property
    def stock_library(self):
        return self.assets_root / C1_ASSET_PATH

    @property
    def room_file(self):
        return self.assets_root / "scene/supermarket/00004/c1.usda"

    pickup_actors = product_names = tuple(f"s{level}_{lane:02d}_{rank}" for level in range(len(HEIGHT_RANGES))
                          for lane in range(COLUMNS_PER_LEVEL) for rank in ("front", "rear"))

    def resample_episode(self, rng, layout):
        episode = sample_stock(rng, self.assets_root)
        for name, height in zip(DECK_NAMES, episode.heights, strict=True):
            pose = (0., 0., height, 0., 0., 0., 1.)
            layout.actor(name, "rigid", self.stock_library / "deck/0/object.usda", pose)
        models = catalog(self.assets_root)
        for name in self.product_names:
            item = episode.products[name]
            asset = self.stock_library / models[item.asset]["usd"]
            layout.actor(name, "rigid", asset, episode.poses[name], configure_prim=configure_body,
                         visual=date_label(item, assets_root=self.assets_root))
        self.complete_layout(rng, layout)
        return episode

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.settling.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def neighbors_in_place(self, obs):
        episodes = [self.episodes[env] for env in obs.env_ids]
        names = tuple(episodes[0].products)
        poses, homes = self.shelf.product_poses(obs, names)
        exempt = torch.tensor([[name == ep.target for name in names] for ep in episodes], device=poses.device)
        heights = poses.new_tensor([[ep.products[name].dimensions[2] for name in names] for ep in episodes])
        return (self.stock_at_home(poses, homes, heights) | exempt).all(-1)

    @staticmethod
    def stock_at_home(poses, homes, heights):
        return ShelfObservations.at_pose(poses, homes, planar=.012, vertical=height_tolerance(heights / 2, .008),
                                         alignment=cos(radians(8) / 2))


    def front_returned(self, obs, episodes):
        # Front-target rows need no return. Use the target's available sensors
        # as the placeholder for those rows in a mixed batch.
        names = [episode.front_obstruction or episode.target for episode in episodes]
        distinct = tuple(dict.fromkeys(names))
        poses, homes = self.shelf.product_poses(obs, distinct)
        rows = torch.arange(len(episodes), device=poses.device)
        slots = poses.new_tensor([distinct.index(name) for name in names], dtype=torch.long)
        pads = torch.stack([self.shelf.contacts(obs, name)[0] for name in distinct], dim=1)
        untouched = ~pads.flatten(2).any(-1)[rows, slots]
        heights = poses.new_tensor([ep.products[name].dimensions[2] for ep, name in zip(episodes, names)])
        home = self.stock_at_home(poses[rows, slots], homes[rows, slots], heights)
        required = torch.tensor([episode.front_obstruction is not None for episode in episodes], device=poses.device)
        return required, home & untouched, poses[rows, slots]

    def extraction_conditions(self, obs):
        episodes, poses, homes, boxes = self.shelf.target_state(obs)
        clear = boxes[:, 0, 0] > SHELF_FRONT
        held = hands_near_box(obs, boxes).any(1) & (boxes[:, 0, 2] > .10)
        held &= clear | self.shelf.above_shelf(homes, boxes, .005)
        required, returned, front_poses = self.front_returned(obs, episodes)
        return held, clear, required, returned, front_poses

    def pick_transition(self, obs):
        _, _, homes, boxes = self.shelf.target_state(obs)
        clear = (boxes[:, 0, 0] > SHELF_FRONT) & (boxes[:, 0, 2] > .10)
        taken = clear & hands_near_box(obs, boxes).any(1)
        lifted = self.shelf.above_shelf(homes, boxes, .010)
        return ["carry" if extracted or up else "pick" for extracted, up in zip(taken, lifted)]

    def extraction_transition(self, obs):
        held, clear, required, returned, front_poses = self.extraction_conditions(obs)
        restoration = [FINISH] * len(held)
        if bool(required.any()):
            restoration = settled_states(obs, required & returned & held & clear, front_poses[:, None],
                                         self.settling, "restore", waiting="restore")
        return ["pick" if not grip else "carry" if not outside else state if needs_return else FINISH
                for grip, outside, needs_return, state in zip(held, clear, required, restoration)]

    @cached_property
    def check(self):
        return Check(
            name=self.task_name, process_check_score=80, initial_state="setup",
            final_check_score=20, final_check=self.neighbors_in_place,
            process_nodes=(
                milestone("setup", 0, "Awaiting the seeded shelf arrangement.",
                          transitions={"pick": self.shelf.start}),
                milestone("pick", 0, "Grasp the requested product in its original cell.",
                          transition=self.pick_transition, targets=("pick", "carry")),
                milestone("carry", 44, "Withdraw the whole product past the shelf front.",
                          transition=self.extraction_transition, targets=("pick", "carry", "restore", FINISH)),
                milestone("restore", 64, "Return and release the front item in its original cell.",
                          transition=self.extraction_transition, targets=("pick", "carry", "restore", FINISH)),
            ),
        )
