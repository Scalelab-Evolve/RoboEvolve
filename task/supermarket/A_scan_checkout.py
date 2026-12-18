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
    BaseSupermarketTask, EXPIRY_CODES, PAD_PATHS, SCANNER_POLICY_KEYS, SHELF_POSTURE,
    TASK_ASSETS, add_scanner, barcode_center, barcode_label, contact, grasp, gun_grasp,
    gun_grasp_pose, milestone, reachable, reads_item, settled_states,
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


@task("kitchen.A_scan_checkout", category="tabletop")
class A_ScanCheckout(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
        "sensor/scanner",
    )
    default_policy_keys = SCANNER_POLICY_KEYS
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
        self.contact_sensor(
            "gun_stand", "scanner/RigidBody", ["scanner_stand/RigidBody"]
        )
        for name in ITEMS:
            self.contact_sensor(name + "_pads", name, PAD_PATHS)
            self.declare_box_contact(name)
        self.optical = add_scanner(self, name="scanner")

    def declare_box_contact(self, item):
        from isaaclab.sensors import ContactSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        name = item + "_box"
        fields = ("contact_pos_w", "normal_force_matrix_w")
        self.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
        self.create_sensor(SensorCfg(
            name=name, prim_path=item,
            native_cfg=ContactSensorCfg(
                prim_path=item, track_contact_points=True,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/packed/Base"],
                max_contact_data_count_per_prim=1024,
            ),
            metadata={"observation_fields": fields},
        ))

    def instruction(self, env_id):
        product = ITEMS[self.episodes[env_id]][0]
        return (
            "You are at checkout B in the supermarket. Look around the counter for a bag of rice, "
            "boxed bread, a handheld scanner on a stand, and an open orange carton. "
            "You can move either arm to get wrist-camera images while you explore. "
            f"Pick up the {product} with your left hand and scan its barcode with the scanner in your right hand. "
            "Return the scanner to its stand, then take the product with your right hand and place it in the orange carton."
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
        hands = {name: grasp(obs, name, (0.0, 0.0, ITEMS[name][3][2])) for name in dict.fromkeys(targets)}
        if stage in BEFORE_SCAN:
            gun = gun_grasp(obs)[:, 1]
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
        supported = contact(obs, "gun_stand") & ~contact(obs, "gun_pads")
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
            base_contacts = obs.read(f"sensor/{name}_box/contact_pos_w")[row].reshape(
                -1, 3
            )
            reaction = obs.read(f"sensor/{name}_box/normal_force_matrix_w")[row].reshape(-1, 3).sum(0)
            normal_load = torch.dot(reaction, box.R[row, :, 2])
            # Floor and walls form one rigid native actor. Unloaded proximity
            # points enter its reported contact centroid. A level footprint and an
            # upward normal load distinguish the floor from all four vertical walls.
            in_box = (
                stable_box[row]
                and torch.isfinite(base_contacts).all(-1).any()
                and normal_load > 0.12
                and ((center[:2].abs() + extent[:2]) < raw.new_tensor([0.057, 0.090])).all()
                and (center[2] - extent[2] - 0.003).abs() < 0.003
                and center[2] + extent[2] < 0.172
            )
            released.append(supported[row] and in_box and not contact(obs, name + "_pads")[row])
            snapshots.append(torch.stack((raw[0], box_raw[row], gp[row])))
        return settled_states(obs, released, torch.stack(snapshots), self.packed, "pack")

    @cached_property
    def check(self):
        stages = {
            "scan": (0, "Find the target product and scanner.", (*BEFORE_SCAN, "park")),
            "left_held": (10, "The left hand has grasped the product.", ("left_held", "read", "park")),
            "right_held": (10, "The right hand has grasped the scanner.", ("right_held", "read", "park")),
            "read": (20, "Both pickup milestones have been reached.", ("read", "park")),
            "park": (45, "The correct barcode has been read.", ("park", "handoff")),
            "handoff": (60, "The scanner has been returned to its stand.", ("handoff", "pack")),
            "pack": (85, "The right hand has grasped the product.", ("pack", "settle")),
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
