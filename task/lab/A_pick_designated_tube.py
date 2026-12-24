"""Pick a designated tube from a standard rack of two capacities and hold it steady."""

from datetime import date, timedelta
from functools import cached_property

import torch

from plugin.check import FINISH, Check, CheckNode
from roboevolve.scene.actor import configure_body
from roboevolve.scene.sensor import TubeGraspSensorCfg
from task.registry import task

from .base_lab_task import LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    BASE_XY,
    BENCH_HEIGHT,
    CAP_RADIUS,
    CAP_TOP,
    FIXED_RACK,
    RACK_FLOOR,
    RACK_HALF_X,
    RACK_HALF_Y,
    RACK_RIM,
    RACK_YAW_DEG,
    SEAT_LAYOUTS,
    TUBE_ML,
    PickEpisode,
    RackTubeState,
    SettlingWindow,
    _yaw_quat,
    row_at,
    sample_ink,
    sample_rack_center,
    tube_label,
    ur5e_pad_paths,
)

HOLD_SECONDS = 0.5
PAD_KEY = "sensor/pick_grasp/pad_contacts"
ROBOT_CONTACT_KEY = "sensor/pick_grasp/robot_contacts"
SUPPORT_KEY = "sensor/pick_grasp/external_contacts"
VELOCITY_KEY = "sensor/pick_grasp/tube_velocities"
PICK_STATES = {0: "select", 20: "grasp", 40: "lift", 60: "out"}


@task("lab.A_pick_designated_tube", category="laboratory")
class A_PickDesignatedTube(BaseLabTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/wrist_camera",
    )
    default_robot_pose = (*BASE_XY, BENCH_HEIGHT, 0.0, 0.0, -1.0, 0.0)
    # Keep both outer rack edges in the fixed head view for all layouts.
    head_camera_view = {"eye": (0.0, -1.46, 0.626), "target": (0.0, -0.26, 0.285)}
    # Stable physical identities across resets. Printed IDs and seats vary independently.
    names = tuple(f"tube_{i}" for i in range(1, len(TUBE_ML) + 1))
    capacities = TUBE_ML

    def __init__(self, **options):
        options.setdefault("observation_keys", LAB_OBSERVATION_KEYS)
        super().__init__(**options)
        self.cfg.observation_keys.extend(f"actor/{name}/bbox" for name in self.names)
        self.window = SettlingWindow(self.cfg, HOLD_SECONDS)

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.cfg.observation_keys.extend((PAD_KEY, SUPPORT_KEY, ROBOT_CONTACT_KEY, VELOCITY_KEY))

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        self.window.clear(session.env_ids)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        self.add_lab_table()
        self.add_arm("robot", self.default_robot_pose)
        if self.cameras_enabled:
            if self.robot_name.startswith("autobio-"):
                self.add_camera(
                    "head_camera",
                    parent="table",
                    **self.head_camera_view,
                    fovy=45.0,
                    width=640,
                    height=480,
                    data_types=("rgb",),
                )
            self.cfg.observation_keys.append("sensor/*/rgb")
        finger_paths = ur5e_pad_paths(self.asset_resources)
        self.create_sensor(TubeGraspSensorCfg(self.names, finger_paths).sensor("pick_grasp"))
        if self.cameras_enabled:
            self.add_camera(
                "pick_row_camera",
                eye=(0.0, -0.285, 0.142),
                target=(0.0, 0.0, 0.062),
                fovy=38,
                parent="pick_rack",
                width=640,
                height=480,
                data_types=("rgb",),
            )

    def resample_episode(self, rng, layout):
        center = sample_rack_center(rng)
        wells = rng.choice(SEAT_LAYOUTS)
        labels = tuple(rng.sample(range(1, 5), 4))
        target = rng.randrange(4)
        seats = tuple((x / 1000, y / 1000, RACK_FLOOR) for x, y in wells)

        # Every tube shows the requested field. Values are unique, and optional
        # fields are sampled independently of which tube will be picked.
        cue = rng.choice(("number", "experiment", "date"))
        days = rng.sample(range(365), 4)
        codes = rng.sample(range(100, 1000), 4)
        dates = tuple(
            (date(2025, 1, 1) + timedelta(days=day)).isoformat()
            if cue == "date" or rng.random() < 0.7
            else None
            for day in days
        )
        experiments = tuple(
            f"E{code}" if cue == "experiment" or rng.random() < 0.7 else None for code in codes
        )
        yaw = rng.uniform(-RACK_YAW_DEG, RACK_YAW_DEG)
        episode = PickEpisode(center, seats, labels, dates, target, experiments, cue, yaw)
        layout.actor(
            "pick_rack", "rigid", "autobio_tube_rack/0", (*center, *_yaw_quat(yaw)), configure_prim=FIXED_RACK
        )
        tubes = self.asset_resources.assets_root / "objects/rigid/tube"
        # Face printed labels toward the front of the rack.
        tube_quat = _yaw_quat(yaw - 90)
        for i, name in enumerate(self.names):
            ml = self.capacities[i]
            layout.actor(
                name,
                "rigid",
                tubes / f"{ml}ml/object.usd",
                (*episode.world_xy(seats[i]), center[2] + seats[i][2] + 0.0005, *tube_quat),
                configure_prim=configure_body,
                visual=tube_label(tubes, ml, labels[i], dates[i], experiments[i], sample_ink(rng)),
            )
        return episode

    def instruction(self, env_id: int) -> str:
        episode = self.episodes[env_id]
        i = episode.target_index
        description = {
            "number": f"numbered {episode.labels[i]}",
            "experiment": f"with experiment ID {episode.experiments[i]}",
            "date": f"dated {episode.dates[i]}",
        }[episode.cue]
        return (
            f"Find the tube {description} among the four tubes. Grasp it and lift it "
            "completely clear of the rack, then hold it steady. Keep the other tubes upright "
            "in their original slots throughout the task and leave them stable."
        )


    def _tube_state(self, obs):
        state = RackTubeState.read(obs, self.names, "pick_rack", VELOCITY_KEY)
        indices = [self.episodes[env].target_index for env in obs.env_ids]
        return state.roots, state.up, state.still, torch.tensor(indices, device=state.roots.device)

    def neighbors_in_place(self, obs):
        roots, up, still, target = self._tube_state(obs)
        seats = roots.new_tensor([self.episodes[env].seats for env in obs.env_ids])
        slot_error = (roots - seats).abs()
        upright_in_rack = (
            (up[..., 2] > 0.866)
            & (slot_error[..., 0] < 0.018)
            & (slot_error[..., 1] < 0.018)
            & (roots[..., 2] > RACK_FLOOR - 0.010)
            & (roots[..., 2] < RACK_RIM)
        )
        selected = torch.arange(len(self.names), device=roots.device) == target[:, None]
        return ((upright_in_rack & still) | selected).all(dim=1)

    def _score_state(self, obs):
        roots, up, still, target = self._tube_state(obs)
        # Bound the tube between its bottom and cap, accounting for tilt.
        heights = roots.new_tensor([CAP_TOP[ml] for ml in self.capacities])[target]
        radii = roots.new_tensor([CAP_RADIUS[ml] for ml in self.capacities])[target]
        bottom = row_at(roots, target)
        axis = row_at(up, target)
        top = bottom + heights[:, None] * axis
        radius = radii[:, None] * (1 - axis.square()).clamp_min(0).sqrt()
        low, high = (
            torch.minimum(bottom, top) - radius,
            torch.maximum(bottom, top) + radius,
        )
        clear = (
            (low[:, 2] > RACK_RIM)
            | (low[:, 0] > RACK_HALF_X)
            | (high[:, 0] < -RACK_HALF_X)
            | (low[:, 1] > RACK_HALF_Y)
            | (high[:, 1] < -RACK_HALF_Y)
        )
        external = row_at(obs.read(SUPPORT_KEY).to(roots), target)
        boxes = torch.stack([obs.read(f"actor/{name}/bbox") for name in self.names], dim=1)
        rack_z = obs.read("actor/pick_rack/pose")[:, 2]
        rise = row_at(boxes[:, :, 0], target)[:, 2] - rack_z - RACK_FLOOR
        picked = rise > .005
        lifted = rise > .020
        # Rack origin is 30 mm above the bench. Use its local frame even for a lowered side exit.
        outside = clear & (low[:, 2] > -.030) & (external == 0)
        held = self.window.observe(obs, outside & row_at(still, target))
        states = []
        for stable, out, lift, grasp in zip(
            held, outside.tolist(), lifted.tolist(), picked.tolist(), strict=True
        ):
            if stable:
                states.append(FINISH)
            elif out:
                states.append("out")
            elif lift:
                states.append("lift")
            elif grasp:
                states.append("grasp")
            else:
                states.append("select")
        return states

    @cached_property
    def check(self):
        targets = (*PICK_STATES.values(), FINISH)
        stages = tuple(
            CheckNode(state, score=score, progress=score / 100, targets=targets, transition=self._score_state)
            for score, state in PICK_STATES.items()
        )
        return Check(
            name=self.task_name,
            initial_state=PICK_STATES[0],
            process_nodes=stages,
            process_check_score=80,
            final_check=self.neighbors_in_place,
            final_check_score=20,
        )
