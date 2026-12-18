"""Carry the original crate between the two 00004 checkouts."""
from functools import cached_property
from math import atan2, cos, sin, sqrt

import torch
from plugin.check import FINISH, Check
from plugin.randomizer import jitter_xy
from plugin.tool.check import grasp_aperture_fits, pad_contacts
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose

from task.registry import task

from .common import (
    BaseSupermarketTask, PAD_PATHS, TASK_ASSETS, milestone, settled_states,
)

COUNTER_A = (1.86, -2.38, .882)
COUNTER_B = (7.35, -1.93, .874)


@task("kitchen.A_transfer_crate", category="mobile")
class A_TransferCrate(BaseSupermarketTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    start_radius = 1.
    base_jitter = (start_radius, start_radius)
    robot_pose = (1.86, -3.04, .025, 0., 0., sqrt(.5), sqrt(.5))

    def instruction(self, env_id):
        return (
            "You are in the supermarket checkout area, near the shorter counter, checkout A. "
            "The other counter is several meters away. From your starting orientation, look roughly "
            "ahead and to the right for checkout B, the longer counter near the glass doors. The produce display "
            "can help you orient yourself. "
            "You can move either arm to get wrist-camera images while you explore. "
            "Use both grippers to lift the crate from checkout A, carry it to checkout B, "
            "and set it down securely anywhere on its countertop."
        )

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.settling = {}
        viewer = cfg.sim.default_visualizer_cfg or cfg.viewer
        viewer.eye, viewer.lookat = (4.6, -8.05, 4.45), (4.60, -2.36, .78)

    def architecture(self):
        super().architecture()
        robot_cfg, = self.robot_cfgs
        robot_cfg.metadata["mobile_base"]["control"].update(
            max_linear=2.0, max_angular=1.0,
            linear_acceleration=2.5, angular_acceleration=3.2,
            linear_gain=6.0, angular_gain=7.0,
        )
        self.contact_sensor("crate_fingers", "crate", PAD_PATHS)
        self.declare_counter_contacts()

    # Clear rectangles for an unloaded chassis, clipped further by the 1 m disk.
    # The west rack ends at X=.64. A starts at (1.51, -2.68), and the produce
    # display at X=2.27 ends at Y=-3.72. Leave turning clearance on both sides.
    start_areas = (
        (1.06, -4.04, 1.86, -3.04),
        (1.86, -3.22, 2.86, -3.04),
        (1.06, -3.04, 1.10, -2.04),
    )

    @classmethod
    def valid_start(cls, pose):
        x, y = pose[:2]
        cx, cy = cls.robot_pose[:2]
        return ((x - cx)**2 + (y - cy)**2 <= cls.start_radius**2
                and any(a <= x <= c and b <= y <= d for a, b, c, d in cls.start_areas))

    def resample_episode(self, rng, layout):
        pose = (*COUNTER_A[:2], COUNTER_A[2] + .002, 0., 0., 0., 1.)
        crate = jitter_xy(rng, pose, x=.04, y=.04)
        layout.actor("crate", "rigid", TASK_ASSETS / "crate/0/object.usda", crate, configure_prim=configure_body)
        base = jitter_xy(rng, self.robot_pose, x=self.start_radius, y=self.start_radius, accept=self.valid_start)
        half_yaw = atan2(crate[1] - base[1], crate[0] - base[0]) / 2
        self.complete_layout(rng, layout, base=(*base[:3], 0., 0., sin(half_yaw), cos(half_yaw)))
        return {"crate": crate}

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.settling.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    counter_meshes = (
        "room/CheckoutA/Parts/SideB/sm_checkoutcounter_1B",
        "room/CheckoutB/Parts/Main/sm_checkoutcounter_1",
        "room/CheckoutB/Parts/SideB/sm_checkoutcounter_1B",
        "room/CheckoutB/Parts/SideC/sm_checkoutcounter_1C",
    )

    def declare_counter_contacts(self):
        from isaaclab.sensors import ContactSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        fields = ("contact_pos_w", "normal_force_matrix_w")
        self.cfg.observation_keys += tuple(f"sensor/crate_counters/{field}" for field in fields)
        self.create_sensor(SensorCfg(
            name="crate_counters", prim_path="crate",
            native_cfg=ContactSensorCfg(
                prim_path="crate", track_contact_points=True,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/" + path for path in self.counter_meshes],
                max_contact_data_count_per_prim=1024,
            ),
            metadata={"observation_fields": fields},
        ))

    def at_counter(self, obs, station):
        if station == COUNTER_B:
            height = obs.read("actor/crate/pose")[:, 2]
            forces = obs.read("sensor/crate_counters/normal_force_matrix_w")
            # An upward load on a B mesh distinguishes placement from side contact.
            supported = forces[:, :, 1:, 2].sum(dim=(1, 2)) > .12
            return supported & (height > COUNTER_B[2] - .05)
        points = obs.read("sensor/crate_counters/contact_pos_w")
        supported = torch.isfinite(points[:, :, 0]).all(-1).any(1)
        crate = Pose(obs.read("actor/crate/pose"))
        centered = (crate.p[:, :2] - crate.p.new_tensor(station[:2])).norm(dim=-1) < .105
        return supported & centered & ((crate.p[:, 2] - station[2]).abs() < .009) & (crate.R[:, 2, 2] > .99)

    def both_sides(self, obs):
        crate = Pose(obs.read("actor/crate/pose"))
        pads, spans = pad_contacts(obs.read("sensor/crate_fingers/contact_pos_w"))
        # With one supporting pad, use the 32 mm rim width in place of a measured span.
        widths = torch.where(pads.all(-1), spans, .032)
        hands = pads.any(-1)
        offsets = []
        for i, (arm, link) in enumerate((("left", "fl"), ("right", "fr"))):
            hands[:, i] &= grasp_aperture_fits(obs, arm, widths[:, i])
            wrist = Pose(obs.read(f"robot/robot/link/{link}_link6/pose"))
            tcp = wrist.p + .146 * wrist.R[:, :, 0]
            offsets.append(((tcp - crate.p) * crate.R[:, :, 0]).sum(-1))
        return hands.all(1) & (offsets[0] * offsets[1] < -.025)

    def grasp_crate(self, obs):
        crate_xy = obs.read("actor/crate/pose")[:, :2]
        near_source = (crate_xy-crate_xy.new_tensor(COUNTER_A[:2])).norm(dim=1) < .20
        return self.both_sides(obs) & near_source

    def carry(self, obs):
        crate_xy = obs.read("actor/crate/pose")[:, :2]
        # Bounds of the three checkout B meshes, including edge clearance.
        lower, upper = crate_xy.new_tensor(((6.75, -2.90), (8.67, .20)))
        near_b = ((crate_xy >= lower) & (crate_xy <= upper)).all(-1)
        arrived = self.at_counter(obs, COUNTER_B) | (near_b & self.both_sides(obs))
        return ["lower_crate" if reached else "carry" for reached in arrived]

    def released_on_b(self, obs):
        pads, _ = pad_contacts(obs.read("sensor/crate_fingers/contact_pos_w"))
        return self.at_counter(obs, COUNTER_B) & ~pads.flatten(1).any(1)

    def lower(self, obs):
        arrived = self.carry(obs)
        return ["release" if valid else state
                for valid, state in zip(self.released_on_b(obs), arrived)]

    def release(self, obs):
        released = self.released_on_b(obs)
        return settled_states(obs, released, obs.read("actor/crate/pose")[:, None], self.settling,
                              "carry", waiting="release", steps=15, distance=.007)

    @cached_property
    def check(self):
        return Check(
            name=self.task_name, process_check_score=100, initial_state="source",
            process_nodes=(
                milestone("source", 0, "Confirm the crate is supported at checkout A.",
                          transitions={"grasp": lambda obs: self.at_counter(obs, COUNTER_A)}),
                milestone("grasp", 10, "Grasp the crate from opposite sides at checkout A.",
                          transitions={"carry": self.grasp_crate}),
                milestone("carry", 50, "Carry the crate to checkout B.",
                          transition=self.carry, targets=("carry", "lower_crate")),
                milestone("lower_crate", 75, "Set the crate onto the destination counter and release both grippers.",
                          transition=self.lower, targets=("carry", "lower_crate", "release")),
                milestone("release", 90, "The destination counter is supporting the released crate.",
                          transition=self.release, targets=("carry", "release", FINISH)),
            ),
        )
