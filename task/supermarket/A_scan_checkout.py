"""Scan a selected product with opposite hands and pack it after parking the reader."""

from functools import cached_property

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from plugin.check import FINISH, Check
from plugin.randomizer import jitter_xy
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose
from task.registry import task
from .common import (
    EXPIRY_CODES, PAD_PATHS, TASK_ASSETS, BaseSupermarketTask, barcode_center, barcode_label, contact, hands_near_box, milestone, reads_item, add_scanner, settled_states, reachable, SHELF_POSTURE, gun_grasp_pose,
)


# Name, Code 39 payload, fitted label SKU and physical package half extents.
ITEMS = {
    "rice_early": (
        "bag of rice",
        EXPIRY_CODES["rice_early"],
        "rice",
        (0.046, 0.0384, 0.07483),
    ),
    "bread": ("boxed bread", "4001", "boxed_bread", (0.045, 0.045, 0.023)),
}
BOX_XY = (7.42, -0.94)
GUN_XY = (7.51, -1.13)
GUN_ROTATION = (0., 0., -.95226269, .30527983)
BEFORE_SCAN = ("scan", "left_held", "right_held", "read")


@task("supermarket.A_scan_checkout", category="tabletop")
class A_ScanCheckout(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
        "sensor/scanner",
    )
    pickup_actors = ("scanner", *ITEMS)
    actor_options = {"scanner": {"collision_exclusions": ("scanner_stand",)}}
    base_jitter = (.075, .10)
    robot_pose = (8.135, -1.45, 0.025, 0.0, 0.0, 1.0, 0.0)
    # The scanner's placement exclusion applies to the already declared stand.
    fixtures = (*BaseSupermarketTask.fixtures, "scanner_stand", "scanner")
    report_contacts = ("scanner", "scanner_stand")
    item_poses = {
        "rice_early": (7.47, -1.635, 0.876, 0.0, 0.0, 1.0, 0.0),
        "bread": (7.47, -1.885, 0.920, -(2**-0.5), 0.0, 0.0, 2**-0.5),
    }
    actor_poses = {
        "scanner": (*GUN_XY, 0.918, *GUN_ROTATION),
        "scanner_stand": (*GUN_XY, 0.883, *GUN_ROTATION),
    }

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.packed = {}
        viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
        viewer.eye, viewer.lookat = (8.82, -2.63, 2.22), (7.59, -1.62, 0.97)

    def architecture(self):
        super().architecture()
        folds = {"joint_names_expr": ["Fold.*"], "stiffness": 0., "damping": .0004}
        self.create_actor(name="packed", type="articulation", res_path=str(TASK_ASSETS / "parcel/1/object.usda"),
                          pose=(*BOX_XY, .886, 0., 0., 2**-.5, 2**-.5), joint_drives={"folds": folds})
        self.contact_sensor("gun_pads", "scanner/RigidBody", PAD_PATHS)
        for name in ITEMS:
            self.contact_sensor(name + "_pads", name, PAD_PATHS)
        self.optical = add_scanner(self, name="scanner")

    def instruction(self, env_id):
        product = ITEMS[self.episodes[env_id]][0]
        return (
            f"Hold the {product} in your left hand and scan its barcode with the scanner in your right hand. "
            "Return the scanner to its stand, then take the product with your right hand and release it "
            "in the orange carton. Leave the product and scanner stable."
        )

    def resample_episode(self, rng, layout):
        target = rng.choice(tuple(ITEMS))
        assets = {"rice_early": self.actor_assets["rice_early"], "bread": TASK_ASSETS / "boxed_bread/0/object.usda"}
        for name, path in assets.items():
            pose = jitter_xy(rng, self.item_poses[name], x=.095, y=.065)
            layout.actor(name, "rigid", path, pose, configure_prim=configure_body)
        scanner = self.actor_poses["scanner"]
        gun = gun_grasp_pose(np.array(scanner[:3]), Rotation.from_quat(scanner[3:]))
        item = layout.actors[target].pose
        pickup = product_grasp(target, np.array(item[:3]), Rotation.from_quat(item[3:]))

        def can_pick(base):
            return (reachable(base, "fr", *gun, SHELF_POSTURE)
                    and reachable(base, "fl", *pickup, SHELF_POSTURE))

        self.complete_layout(rng, layout, accept_base=can_pick)
        layout.visuals["bread"] = barcode_label("boxed_bread", ITEMS["bread"][1])
        return target

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.packed.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def observe_stage(self, obs, stage):
        targets = [self.episodes[env] for env in obs.env_ids]
        if stage in BEFORE_SCAN or stage == "handoff":
            hands = {}
            for name in dict.fromkeys(targets):
                box = obs.read(f"actor/{name}/bbox")
                # The bread starts on its side. Both products rest on the same checkout.
                moved = box[:, 0, 2] > .875 + .010
                if stage == "handoff":
                    # A low transfer to the carton still needs a right-hand witness after parking.
                    center = box.mean(dim=1)
                    over_carton = (center[:, :2] - center.new_tensor(BOX_XY)).norm(dim=1) < .09
                    moved |= over_carton & (box[:, 0, 2] >= .875 - .010)
                hands[name] = hands_near_box(obs, box) & moved[:, None]
        if stage in BEFORE_SCAN:
            reader = obs.read("actor/scanner/bbox")
            gun = hands_near_box(obs, reader)[:, 1] & (reader[:, 0, 2] > self.actor_poses["scanner"][2] + .010)
            states = []
            for row, name in enumerate(targets):
                _, code, sku, _ = ITEMS[name]
                if reads_item(obs, row, name, barcode_center(sku), self.optical, code):
                    states.append("park")
                    continue
                left = stage in ("left_held", "read") or hands[name][row, 0]
                right = stage in ("right_held", "read") or gun[row]
                states.append("read" if left and right else "left_held" if left else "right_held" if right else "scan")
            return states
        if stage == "handoff":
            return ["pack" if hands[name][row, 1] else "handoff" for row, name in enumerate(targets)]

        gp = obs.read("actor/scanner/pose")
        stand = obs.read("actor/scanner_stand/pose")
        supported = ~contact(obs, "gun_pads")
        supported &= ((gp[:, 2] - stand[:, 2] - .035).abs() <= .010) & (Pose(gp).R[:, 2, 2] > .97)
        supported &= (stand[:, :2] - stand.new_tensor(GUN_XY)).norm(dim=1) < 0.028
        supported &= (gp[:, :2] - stand[:, :2]).norm(dim=1) < 0.038
        supported &= ((stand[:, 2] - 0.882).abs() < 0.012) & (
            Pose(stand).R[:, 2, 2] > 0.97
        )
        if stage == "park":
            return ["handoff" if parked else "park" for parked in supported]

        box_raw = obs.read("actor/packed/pose")
        box = Pose(box_raw)
        stable_box = (
            ((box.p[:, :2] - box.p.new_tensor(BOX_XY)).norm(dim=1) < 0.034)
            & (box.R[:, 2, 2] > 0.97)
            & ((box.p[:, 2] - 0.882).abs() < 0.015)
        )
        snapshots, released = [], []
        for row, name in enumerate(targets):
            half = ITEMS[name][3]
            raw = obs.read(f"actor/{name}/pose")[row : row + 1]
            obj = Pose(raw)
            local = obj.rebase(to_coord=Pose(box_raw[row : row + 1]))
            half = raw.new_tensor(half)
            center = local.p[0] + local.R[0, :, 2] * half[2]
            extent = local.R[0].abs() @ half
            in_box = (
                stable_box[row]
                and ((center[:2].abs() + extent[:2]) < raw.new_tensor([0.057, 0.090])).all()
                and (center[2] - extent[2] - 0.003).abs() <= 0.010
                and center[2] + extent[2] < 0.172
            )
            released.append(supported[row] and in_box and not contact(obs, name + "_pads")[row])
            snapshots.append(torch.stack((raw[0], box_raw[row], gp[row])))
        return settled_states(obs, released, torch.stack(snapshots), self.packed, "pack")

    @cached_property
    def check(self):
        stages = {
            "scan": (0, "Find the target product and scanner.", (*BEFORE_SCAN, "park")),
            "left_held": (10, "The left hand has lifted the product.", ("left_held", "read", "park")),
            "right_held": (10, "The right hand has lifted the scanner.", ("right_held", "read", "park")),
            "read": (20, "Both pickup milestones have been reached.", ("read", "park")),
            "park": (45, "The correct barcode has been read.", ("park", "handoff")),
            "handoff": (60, "The scanner has been returned to its stand.", ("handoff", "pack")),
            "pack": (85, "The right hand has taken the product.", ("pack", "settle")),
            "settle": (95, "The released product is in the carton and the scanner is parked.", ("pack", "settle", FINISH)),
        }
        return Check(
            name=self.task_name, process_check_score=100,
            initial_state="scan",
            process_nodes=[
                milestone(
                    state,
                    score,
                    description,
                    transition=lambda obs, s=state: self.observe_stage(obs, s),
                    targets=targets,
                )
                for state, (score, description, targets) in stages.items()
            ],
        )


def product_grasp(name, center, r):
    local = [0.0, 0.0, 0.110] if name == "rice_early" else [0.0, 0.017, 0.023]
    return center + r.apply(local), Rotation.from_euler("ZY", (np.pi, 0.40))
