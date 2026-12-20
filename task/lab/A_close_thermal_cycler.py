"""Close and lock the original thermal cycler in the shared lab room."""

import json
from functools import cached_property, partial
from math import pi

from plugin.check import FINISH, Check, CheckNode
import torch

from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import BaseLabTask, LAB_OBSERVATION_KEYS, INSTRUMENT_ARM_POSE
from .common import SettlingWindow, sample_instrument

LATCH_KEY = "sensor/instrument_latch/locks"
HANDLE_KEY = "sensor/cycler_handle/contact"


class _HandleContact:
    def __init__(self, link):
        self.link = link
        self.extensions = None

    def __call__(self, extensions, owner, mask, *, device):
        import torch
        import warp as wp
        from isaaclab.sim import SimulationContext

        if self.extensions is not extensions:
            model = SimulationContext.instance().physics_manager._solver.mj_model
            names = [model.geom(index).name for index in range(model.ngeom)]
            handle = [f"/{self.link}/" in name and "/instrument/" in name for name in names]
            if not any(handle):
                raise ValueError(f"No collision geometry found for cycler handle {self.link!r}")
            self.handle = torch.tensor(handle, device=device)
            self.robot = torch.tensor(["/robot/" in name for name in names], device=device)
            self.rows = torch.arange(extensions.contact_capacity, device=device)
            self.extensions = extensions
        contact = extensions.contact
        geom = wp.to_torch(contact.geom).long()
        a, b = geom.clamp(0, len(self.handle) - 1).unbind(-1)
        paired = (self.handle[a] & self.robot[b]) | (self.robot[a] & self.handle[b])
        world_ids = wp.to_torch(contact.worldid).long()
        world = world_ids.clamp(0, extensions.nworld - 1)
        count = wp.to_torch(extensions.contact_count)[0]
        torch._assert_async(count <= extensions.contact_capacity, "Contact capacity overflow")
        valid = (
            (self.rows < count)
            & (world_ids == world)
            & wp.to_torch(extensions.contact_valid)[world]
            & ((geom >= 0) & (geom < len(self.handle))).all(-1)
            & (wp.to_torch(contact.efc_address)[:, 0] >= 0)
            & (wp.to_torch(contact.dist) <= 0.001)
        )
        counts = torch.zeros(extensions.nworld, device=device)
        counts.scatter_add_(0, world, (valid & paired).to(counts))
        return {"contact": counts[:, None]}


@task("lab.A_close_thermal_cycler", category="laboratory")
class A_CloseThermalCycler(BaseLabTask):
    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/wrist_camera",
    )
    camera_lookat = (0.0, 0.05, 1.0)
    default_robot_pose = INSTRUMENT_ARM_POSE
    knob_target = pi / 2
    knob_tolerance = pi / 12
    pre_latch_knob_tolerance = pi / 36
    settle_speed = 0.05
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
        return sample_instrument(rng, cycler=True)

    def build_station(self):
        from isaaclab.assets import ArticulationCfg
        from isaaclab.sim import UsdFileCfg
        from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        pose = torch.tensor([self.episodes[0]])
        self.assets["instrument"] = info = self.asset_resources.describe_actor(
            "articulation", "autobio_thermal_cycler/0"
        )
        metadata = json.loads((info.path / "metadata.json").read_text())
        lever = next(d for d in metadata["mechanisms"]["detents"] if d["joint"] == "j01_lid_lever")
        self.lid_lock_index, lock = next(
            (index, item)
            for index, item in enumerate(metadata["mechanisms"]["locks"])
            if item["joint"] == "j00_lid_hinge"
        )
        # The lid closes on its lock and the lever latches at its lower detent, within the lock tolerance.
        self.lid_closed, self.lever_latched, self.tolerance = (
            lock["closed_position"],
            lever["lower"],
            lock["tolerance"],
        )
        self.lid_open, self.lever_open = info.joint("lid_hinge")["limits"][1], lever["upper"]
        native = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/instrument",
            actuators={},
            spawn=UsdFileCfg(usd_path=str(info.path / "object.usd"), fix_root_link=True),
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=metadata["articulation"]["default_qpos"]),
        )
        self.instrument = self.create_actor(
            "instrument",
            actor_type="articulation",
            ref_or_path=native,
            asset_path=info.path / "object.usd",
            pose=Pose(pose),
            frame="env",
            source_prim_path=info.metadata["source_prim_path"],
            fix_root_link=True,
            points=metadata["points"],
            initial_qpos=native.init_state.joint_pos,
            configure_prim=partial(
                configure_asset,
                mechanisms=metadata["mechanisms"],
                initial_qpos=native.init_state.joint_pos,
            ),
        )
        self.knob_initial = metadata["articulation"]["default_qpos"]["j02_pressure_knob"]
        latch = MechanismSensorCfg(
            prim_path="{ENV_REGEX_NS}/instrument", owner="instrument", output_fields=("locks",)
        )
        self.create_sensor(SensorCfg(name="instrument_latch", native_cfg=latch, wrapper=latch))
        self.cfg.observation_keys += (LATCH_KEY,)
        link = next(
            point["base"] for point in metadata["points"]["functional"] if point["name"] == "lid-lever"
        )
        handle = MechanismSensorCfg(
            prim_path="{ENV_REGEX_NS}/instrument",
            output_callback=_HandleContact(link),
            output_fields=("contact",),
        )
        self.create_sensor(SensorCfg(name="cycler_handle", native_cfg=handle, wrapper=handle))
        self.cfg.observation_keys += (HANDLE_KEY,)

    def instruction(self, env_id: int) -> str:
        return (
            "Close the thermal cycler lid using its handle and engage the latch. "
            "Once locked, tighten the pressure knob by about a quarter turn. "
            "Leave the lid locked and the knob steady."
        )


    def _locked(self, observation):
        locked = observation.read(LATCH_KEY)[:, self.lid_lock_index] == 1
        names = observation.metadata["actors"]["instrument"]["joint_names"]
        joints = observation.read("actor/instrument/qpos")
        lid = joints[:, names.index("j00_lid_hinge")]
        lever = joints[:, names.index("j01_lid_lever")]
        return (
            locked
            & ((lid - self.lid_closed).abs() < self.tolerance)
            & ((lever - self.lever_latched).abs() < self.tolerance)
        )

    def _knob_rotation(self, observation):
        names = observation.metadata["actors"]["instrument"]["joint_names"]
        return (
            observation.read("actor/instrument/qpos")[:, names.index("j02_pressure_knob")] - self.knob_initial
        )

    def _latch(self, observation, *, initial=False):
        released = self._knob_rotation(observation).abs() <= self.pre_latch_knob_tolerance
        locked = self._locked(observation) & released
        if not initial:
            return ["locked" if ready else None for ready in locked.tolist()]
        touched = (observation.read(HANDLE_KEY)[:, 0] > 0) & released
        return [
            "locked" if ready else "handle" if touch else None
            for ready, touch in zip(locked.tolist(), touched.tolist(), strict=True)
        ]

    def _turn(self, observation):
        locked = self._locked(observation)
        angle = (self._knob_rotation(observation) - self.knob_target).abs() <= self.knob_tolerance
        still = observation.read("actor/instrument/qvel").abs().amax(dim=-1) < self.settle_speed
        ready = self.window.observe(observation, locked & angle & still)
        states = []
        for lock, stable in zip(locked.tolist(), ready, strict=True):
            if not lock:
                states.append("latch")
            else:
                states.append(FINISH if stable else None)
        return states

    @cached_property
    def check(self):
        return Check(
            name=self.task_name,
            initial_state="latch",
            process_nodes=(
                CheckNode(
                    "latch",
                    score=0,
                    targets=("handle", "locked"),
                    transition=partial(self._latch, initial=True),
                ),
                CheckNode("handle", score=5, targets=("locked",), transition=self._latch),
                CheckNode(
                    "locked",
                    score=50,
                    progress=0.5,
                    targets=(FINISH, "latch"),
                    transition=self._turn,
                ),
                CheckNode(FINISH, score=100, progress=1.0, success=True),
            ),
        )
