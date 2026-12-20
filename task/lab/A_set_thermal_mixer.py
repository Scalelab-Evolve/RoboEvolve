"""Set the original thermal mixer's parameters in the shared lab room."""

import json
from functools import cached_property, partial
from tempfile import TemporaryDirectory

import torch

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import BaseLabTask, LAB_OBSERVATION_KEYS, INSTRUMENT_ARM_POSE
from .common import SettlingWindow, sample_instrument

PANEL_FIELDS = ("round_speed", "temperature", "duration")
PANEL_GUIDE = "thermal-mixer-controls.png"


class _PanelReadouts:
    def __init__(self, panel_output):
        self.panel_output = panel_output

    def __call__(self, extensions, owner, env_mask, *, device):
        values = self.panel_output(extensions, owner, env_mask, device=device)
        values.update(zip(PANEL_FIELDS, values["panel"].split(1, dim=-1), strict=True))
        return values


@task("lab.A_set_thermal_mixer", category="laboratory")
class A_SetThermalMixer(BaseLabTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/wrist_camera",
    )
    camera_lookat = (0.0, 0.05, 0.95)
    default_robot_pose = INSTRUMENT_ARM_POSE
    settle_seconds = 0.5

    def __init__(self, **options):
        options.setdefault("observation_keys", LAB_OBSERVATION_KEYS)
        super().__init__(**options)

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.window = SettlingWindow(self.cfg, self.settle_seconds)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        self.window.clear(session.env_ids)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        self.add_lab_table()
        self.add_arm("robot", self.default_robot_pose)
        self.add_instrument_camera()

    def resample_episode(self, rng, layout):
        pose = sample_instrument(rng, cycler=False)
        targets = tuple(
            start + step * rng.choice((*range(-limit, 0), *range(1, limit + 1)))
            for start, step, limit in ((900, 50, 12), (25, 1, 15), (60, 5, 10))
        )
        return pose, targets

    def build_station(self):
        from roboevolve.scene.sensor import SensorCfg
        from plugin.instrument.thermal_mixer import ThermalMixerOutput
        from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg

        self.targets = torch.tensor([target for _, target in self.episodes])
        pose = torch.tensor([self.episodes[0][0]])
        self.assets["instrument"] = info = self.asset_resources.describe_actor(
            "rigid", "autobio_thermal_mixer/0"
        )
        metadata = json.loads((info.path / "metadata.json").read_text())
        model = json.loads((info.path / "model_data.json").read_text())
        self.button_indices = {
            name: entry["functional_point"] for name, entry in model["autobio"]["sites"].items()
        }
        self.instrument = self.create_actor(
            "instrument",
            actor_type="rigid",
            ref_or_path=info.path / "object.usd",
            pose=Pose(pose),
            frame="env",
            points=metadata["points"],
            source_prim_path=metadata["source_prim_path"],
            configure_prim=partial(configure_asset, fixed=True, mechanisms=metadata["mechanisms"]),
        )
        self.display_dir = TemporaryDirectory(prefix="lab-mixer-display-")
        sensor = MechanismSensorCfg(
            prim_path="{ENV_REGEX_NS}/instrument",
            owner="instrument",
            output_callback=_PanelReadouts(ThermalMixerOutput(str(info.path), self.display_dir.name)),
            output_fields=("panel", "button_events", "button_force", *PANEL_FIELDS),
        )
        self.create_sensor(SensorCfg(name="panel", native_cfg=sensor, wrapper=sensor))
        self.cfg.observation_keys += (
            "sensor/panel/panel",
            "sensor/panel/button_events",
            "sensor/panel/button_force",
            "sensor/panel/round_speed",
            "sensor/panel/temperature",
            "sensor/panel/duration",
        )

    def resource(self, env_id):
        return [PANEL_GUIDE]

    def instruction(self, env_id: int) -> str:
        rpm, temperature, seconds = self.targets[env_id].tolist()
        return (
            f"Set the thermal mixer to {rpm} rpm, {temperature} °C and {seconds} seconds. "
            f"Release the buttons and leave the settings stable. The panel guide is at resources/{PANEL_GUIDE}."
        )


    def _matches(self, observation):
        values = observation.read("sensor/panel/panel")
        return values == self.targets[list(observation.env_ids)].to(values)

    def _settings_score(self, observation):
        return (25 * self._matches(observation).sum(dim=-1)).tolist()

    def _released_and_stable(self, observation):
        force = observation.read("sensor/panel/button_force")
        # Use the same unloaded force band as the other instrument panels.
        released = (force.abs() < 0.1).all(dim=-1)
        return self.window.observe(observation, self._matches(observation).all(dim=-1) & released)

    @cached_property
    def check(self):
        return Check(
            name=self.task_name,
            initial_state="settings",
            process_check_score=25,
            step_check_score=75,
            step_check=lambda obs: StepCheckResult(points=self._settings_score(obs)),
            process_nodes=(
                CheckNode("settings", score=0, transitions={FINISH: self._released_and_stable}),
                CheckNode(FINISH, score=25, progress=0.25, success=True),
            ),
        )
