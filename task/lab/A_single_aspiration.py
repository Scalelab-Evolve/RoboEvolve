"""Lift the designated open tube and perform one measured native aspiration."""

import math
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property, partial
from itertools import combinations
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from plugin.randomizer import jitter_xy
from roboevolve.engine.physics.meshplane import TubeLiquids, load_meshplane
from roboevolve.engine.renderer._isaaclab.tube_liquid import (
    AspirationVisuals,
    configure_pipette,
    configure_transmission,
    declare_sample_fill,
    liquid_fill_geometry,
)
from roboevolve.scene.actor import configure_body
from roboevolve.scene.actor.actors.meshplane_fluid import attach_tube_liquids
from roboevolve.scene.sensor import PipetteSensorCfg, TubeContactSensorCfg
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    LAB_CONTROL_DT,
    BENCH_HEIGHT,
    CAP_RADIUS,
    CAP_TOP,
    RACK_HALF_X,
    RACK_HALF_Y,
    RACK_RIM,
    PIPETTE_WRIST_CAMERA,
    UPRIGHT_COSINE,
    WELLS_MM,
    OpenTube,
    OpenTubeState,
    configure_threaded_sample,
    declare_lab_workbench,
    make_pipette_wrist_camera,
    pipette_joints,
    spaced_wells,
    threaded_labels,
    ur5e_pad_paths,
)

PIPETTE_MOUNT = (
    -0.49,
    -0.32,
    0.824,
    0.0,
    0.0,
    math.sin(math.radians(-145) / 2),
    math.cos(math.radians(-145) / 2),
)
TUBE_IDS = ("T01", "T02", "T03")
SURFACE_DAMPING = 0.03

# Position and orientation of the calibrated interior mesh in the native tube frame.
GEOM_POSITION = np.array((-0.00002146976, 0.00002440122, 0.05587497749))
GEOM_ROTATION = np.array(
    (
        (0.6770592596, -0.7359275360, -0.0011919066),
        (0.7359283959, 0.6770574080, 0.0016317111),
        (-0.0003938319, -0.0019819230, 0.9999979584),
    )
)


@dataclass(frozen=True)
class _Layout:
    target: str
    origins: dict
    slots: dict
    center: tuple
    yaw_deg: float
    capacities: dict
    dates: dict
    experiments: dict
    volumes: dict


RACK_CENTER = (0.100, -0.180, 0.854)
RACK_JITTER = (0.290, 0.135)
MAX_YAW_DEG = 30
SEAT_LAYOUTS = {
    n: [
        [(15, *p) for p in small] + [(50, *p) for p in large]
        for small in combinations(WELLS_MM[15], n)
        for large in combinations(WELLS_MM[50], 3 - n)
        if spaced_wells(small + large)
    ]
    for n in (1, 2)
}


def _layout(rng, source_position=None):
    target = rng.choice(TUBE_IDS)
    center = jitter_xy(rng, RACK_CENTER, x=RACK_JITTER[0], y=RACK_JITTER[1])
    x, y, z = center if source_position is None else source_position
    yaw = rng.uniform(-MAX_YAW_DEG, MAX_YAW_DEG)
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    n = rng.choice((1, 2))
    seats = rng.sample(rng.choice(SEAT_LAYOUTS[n]), 3)
    origins, slots, capacities, volumes = {}, {}, {}, {}
    # Same fill ranges as the mixed-capacity sampling bench.
    ranges = {15: (10.3, 10.8), 50: (34.0, 36.0)}
    for identity, (ml, u, v) in zip(TUBE_IDS, seats, strict=True):
        capacities[identity] = ml
        volumes[identity] = rng.uniform(*ranges[ml]) * 1e-6
        origins[identity] = (ml, u, v)
        slots[ml, u, v] = (x, y, z) + rotation.apply((u / 1000, v / 1000, -0.024))
    days = rng.sample(range(365), 3)
    dates = {k: str(date(2025, 1, 1) + timedelta(days=d)) for k, d in zip(TUBE_IDS, days, strict=True)}
    experiments = {k: f"E{i}" for k, i in zip(TUBE_IDS, rng.sample(range(100, 1000), 3), strict=True)}
    return _Layout(target, origins, slots, (x, y, z), yaw, capacities, dates, experiments, volumes)


def _pose(position, yaw):
    q = Rotation.from_euler("z", yaw, degrees=True).as_quat()
    return tuple(float(format(value, ".10g")) for value in (*position, *q))


def _configure_open_tube(prim, stage, *, mechanisms, mesh):
    configure_threaded_sample(prim, stage, mechanisms=mechanisms, contact_pairs=None, markers=())
    declare_sample_fill(prim.GetChild("RigidBody"), mesh)


def _declare_samples(task, layout, plan, liquid):
    root = task.asset_resources.assets_root
    fingers = {"handling_arm": ur5e_pad_paths(task.asset_resources, "handling_arm")}
    layout.actor(
        "source_rack",
        "rigid",
        "autobio_tube_rack/0",
        _pose(plan.center, plan.yaw_deg),
        configure_prim=partial(configure_body, fixed=True),
    )
    samples = {}
    for identity, ml in plan.capacities.items():
        name = f"tube_{identity}"
        asset = task.asset_resources.describe_actor("rigid", f"autobio_centrifuge_tube_{ml}ml_body/0")
        label, _ = threaded_labels(
            root / "objects/rigid/tube",
            ml,
            int(identity[1:]),
            plan.dates[identity],
            plan.experiments[identity],
        )
        # The tube origin is on its flat bottom and the slot is on the rack floor.
        position = plan.slots[plan.origins[identity]]
        layout.actor(
            name,
            "rigid",
            asset.path / "object.usd",
            _pose(position, plan.yaw_deg - 90),
            configure_prim=partial(
                _configure_open_tube,
                mechanisms=asset.metadata["mechanisms"],
                mesh=liquid.upright_mesh(identity),
            ),
            visual=label,
        )
        group = f"grasp_{identity}"
        cfg = TubeContactSensorCfg(identity, fingers, include_cap=False)
        task.create_sensor(cfg.sensor(group))
        keys = [f"sensor/{group}/{field}" for field in cfg.output_fields]
        samples[identity] = OpenTube(name, *keys, cfg.columns)
    return samples


def _make_pipette_robot(task, handling_cfg, *, include_cameras):
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim import UsdFileCfg

    from roboevolve.scene.robot import BaseRobotCfg, ControlGroupCfg

    class PipetteRobot(handling_cfg.robot_type):
        def reset(self, env_ids=None):
            measured = self.get_qpos(env_ids)
            home = measured.new_tensor(
                [PIPETTE_CALIBRATION["initial_joint_positions"][j] for j in PIPETTE_JOINTS]
            )
            at_home = torch.isclose(measured, home, atol=1e-5, rtol=0).all(dim=1, keepdim=True)
            targets = torch.where(at_home, measured.new_tensor(PIPETTE_CALIBRATION["initial_ctrl"]), measured)
            self.apply_group_target("joint", targets, env_ids=env_ids)

    path = task.asset_resources.assets_root / "embodiments/autobio-ur5e-dexhand-pipette/pipette_arm.usdc"
    cfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/pipette_arm",
        spawn=UsdFileCfg(usd_path=str(path)),
        actuators={},
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=PIPETTE_CALIBRATION["initial_joint_positions"]),
    )
    wrist_to_tip = torch.tensor(PIPETTE_CALIBRATION["wrist_to_tip"], dtype=torch.float64)
    tip_to_wrist = torch.linalg.inv(wrist_to_tip)
    return BaseRobotCfg(
        name="pipette_arm",
        joint_names=PIPETTE_JOINTS,
        native_cfg=cfg,
        asset_path=path,
        source_prim_path="/pipette_arm",
        pose=PIPETTE_MOUNT,
        robot_type=PipetteRobot,
        sensor_cfgs={PIPETTE_WRIST_CAMERA: make_pipette_wrist_camera(wrist_to_tip[:3, 3].tolist())}
        if include_cameras
        else {},
        control_groups=(ControlGroupCfg("left_arm", PIPETTE_JOINTS[:6], tool_frame="wrist_3_link"),),
        tcp2ee={"wrist_3_link": tip_to_wrist.tolist()},
        metadata={
            "manipulation": {"left": {"base_link": "base", "ee_link": "wrist_3_link"}},
            "native_actuator_names": ["drive_" + name for name in PIPETTE_CHANNELS],
            "native_control_scale": [1.0] * len(PIPETTE_CHANNELS),
            "configure_prim": partial(
                configure_pipette,
                configure=handling_cfg.metadata["configure_prim"].func,
            ),
            "layout_bbox": ((-0.15, -0.15, 0.0), (0.15, 0.15, 0.7)),
        },
    )


def _tip_pose(wrist):
    tip = wrist.new_tensor(PIPETTE_CALIBRATION["wrist_to_tip"])
    return Pose.from_matrix(Pose(wrist).to_transformation_matrix() @ tip).totensor()


class _LiquidEvidence:
    def __init__(self, assets_root, layout):
        self.keys = (
            "robot/pipette_arm/link/wrist_3_link/pose",
            "robot/pipette_arm/qpos",
            *("sensor/liquid/" + field for field in PipetteSensorCfg.output_fields),
        )
        self.meshplane = load_meshplane()
        self.geometry, self.cavity_planes = {}, {}
        for ml in set(layout.capacities.values()):
            asset = assets_root / f"scene/laboratory/liquid_interior_{ml}ml.npz"
            with np.load(asset, allow_pickle=False) as source:
                vertices, faces, boundary = (source[k] for k in ("vertices", "faces", "boundary"))
            # Only the legacy 50 mL cavity is stored in calibrated mesh coordinates.
            if ml == 15:
                vertices = np.ascontiguousarray((vertices - GEOM_POSITION) @ GEOM_ROTATION)
            planes = ConvexHull(vertices).equations
            for identity, capacity in layout.capacities.items():
                if ml == capacity:
                    self.cavity_planes[identity] = planes
                    self.geometry[identity] = (
                        self.meshplane.Mesh(vertices, faces, boundary),
                        layout.volumes[identity],
                    )
        self.clearance = 0.1205 if layout.capacities[layout.target] == 15 else 0.117
        self.identities = tuple(sorted(self.geometry))
        meshes, volumes = zip(*(self.geometry[key] for key in self.identities), strict=True)
        self.fluid = TubeLiquids(self.meshplane, meshes, volumes, identities=self.identities,
                                 damping=SURFACE_DAMPING)

    def upright_mesh(self, identity):
        cavity, volume = self.geometry[identity]
        points, walls, surface = liquid_fill_geometry(self.meshplane, cavity, volume, normal=GEOM_ROTATION[2])
        return points @ GEOM_ROTATION.T + GEOM_POSITION, walls, surface

    def declare_sensor(self, task):
        cfg = PipetteSensorCfg(self.identities, tuple(GEOM_POSITION))
        task.create_sensor(cfg.sensor("liquid"))
        task.cfg.observation_keys.extend(
            ["sensor/liquid/" + field for field in PipetteSensorCfg.output_fields]
        )

    def reset(self):
        self.phase = "approach"
        self.failed = False
        self.entry_thumb = None

    def surface(self, evidence, identity):
        if self.fluid.failure is not None:
            key, error = self.fluid.failure
            self.reject(evidence, key, "liquid surface integration failed", error=error)
            return None
        part = evidence.tubes[identity]
        rotation = evidence.orientation(part.body)
        geom_offset = rotation @ GEOM_POSITION
        local_normal, distance = self.fluid.plane(identity)
        normal = rotation @ GEOM_ROTATION @ local_normal
        # Pipette.compute_liquid_height measures from the tube origin in the
        # mesh frame, then Pipette.check adds the world Z of that same tube.
        return float(evidence.position(part.body)[2] + distance + geom_offset @ normal)

    def tip_submerged(self, evidence, identity, tip):
        body = evidence.tubes[identity].body
        tube_tip = evidence.orientation(body).T @ (tip - evidence.position(body))
        local_tip = GEOM_ROTATION.T @ (tube_tip - GEOM_POSITION)
        normal, distance = self.fluid.plane(identity)
        return bool(
            local_tip @ normal < distance
            and np.all(
                self.cavity_planes[identity][:, :3] @ local_tip + self.cavity_planes[identity][:, 3] <= 0
            )
        )

    def observe(self, evidence):
        if self.failed:
            return
        target = evidence.plan.target
        part = evidence.tubes[target]
        wrist = torch.as_tensor(evidence.readback["robot/pipette_arm/link/wrist_3_link/pose"])[None]
        tip = _tip_pose(wrist)[0, :3].numpy()
        thumb = evidence.readback["robot/pipette_arm/qpos"][THUMB_INDEX]
        command = float(evidence.readback["sensor/liquid/thumb_ctrl"][0])
        self.tip_z = float(tip[2])
        liquid_heights, submerged = {}, {}
        for identity in evidence.tubes:
            liquid_z = self.surface(evidence, identity)
            if liquid_z is None:
                return
            liquid_heights[identity] = liquid_z
            submerged[identity] = self.tip_submerged(evidence, identity, tip)
        entered = [identity for identity, inside in submerged.items() if inside and command > 0.70]
        upright = evidence.orientation(part.body)[2, 2] > UPRIGHT_COSINE
        sample = {
            "tip_z": float(tip[2]),
            "liquid_z": liquid_heights[target],
            "tip_submerged": submerged[target],
            "tube_upright": bool(upright),
            "thumb_ctrl": float(command),
            "thumb_qpos": float(thumb),
        }
        if any(identity != target for identity in entered):
            self.reject(evidence, target, "liquid entry at wrong tube", entered=entered)
            return
        if self.phase == "complete" and entered:
            self.reject(evidence, target, "repeated liquid entry")
        elif self.phase == "approach" and entered:
            if not evidence.target_extracted or not upright or not evidence.stable(part.body) or thumb < 0.65:
                self.reject(evidence, target, "unsupported or unprepared entry", **sample)
            else:
                self.entry_thumb = thumb
                self.phase = "inserted"
                evidence.event("aspiration_below", target, **sample)
        elif self.phase == "inserted":
            if not submerged[target] or not upright:
                self.reject(
                    evidence,
                    target,
                    "tip left the liquid or tube tilted before aspiration",
                    **sample,
                )
            elif command < 0.45 and self.entry_thumb - thumb >= 0.15:
                # The actuator can lag its command. Wait for measured travel.
                self.phase = "drawn"
                evidence.event("aspiration_drawn", target, **sample)
        elif self.phase == "drawn":
            if tip[2] > evidence.position(part.body)[2] + self.clearance:
                self.phase = "complete"
                evidence.event("aspiration_complete", target, **sample)

    def reject(self, evidence, target, reason, **details):
        self.failed = True
        evidence.event("aspiration_check_failed", target, reason=reason, **details)

    def assess_terminal(self, evidence):
        if self.failed or self.phase != "complete":
            return False
        part = evidence.tubes[evidence.plan.target]
        return (
            evidence.stable(part.body)
            and evidence.orientation(part.body)[2, 2] > UPRIGHT_COSINE
            and self.tip_z > evidence.position(part.body)[2] + self.clearance
        )


class _AspirationEvidence(OpenTubeState):
    """Evaluate extraction, aspiration and final stability at the control cadence."""

    def __init__(self, layout, samples, base_links, liquid, cfg):
        self.plan = layout
        super().__init__(samples, layout.slots)
        self.base_links = base_links
        self.liquid = liquid
        self.visuals = None
        self.dt = getattr(cfg, "control_dt", LAB_CONTROL_DT)
        self.warmup_steps = math.ceil(0.35 / self.dt)
        self.hold_steps = math.ceil(0.5 / self.dt)
        self.keys = (
            *(f"actor/{actor}/pose" for actor in self.parts),
            *(key for s in samples.values() for key in (s.pads_key, s.velocities_key)),
            *base_links.values(),
            "robot/handling_arm/qpos",
            *liquid.keys,
        )
        self.reset()

    def reset(self):
        self.events = []
        self.target_extracted = False
        self.base_poses = {}
        self.phase = "settle"
        self.episode = None
        self.steps = 0
        self.settled_at = None
        self.previous_step = None
        self.layout = None
        self.invalid_state = False
        self.liquid.reset()
        if self.visuals is not None:
            self.visuals.reset()

    def event(self, kind, tube_id, **details):
        self.events.append(dict(kind=kind, tube_id=tube_id, step=self.steps, phase=self.phase, **details))

    @property
    def complete(self):
        return self.settled_at is not None and self.steps - self.settled_at >= self.hold_steps

    def should_sample(self, step, episode):
        if episode != self.episode or (self.previous_step is not None and step < self.previous_step):
            self.reset()
            self.episode = episode
        return not self.invalid_state and step != self.previous_step

    def outside_rack(self, target):
        """Test the complete tube against the rotated rack, including lateral withdrawal."""
        body = self.tubes[target].body
        ml = self.plan.capacities[target]
        local = Rotation.from_euler("z", -self.plan.yaw_deg, degrees=True)
        bottom = local.apply(self.position(body) - self.plan.center)
        axis = local.apply(self.orientation(body)[:, 2])
        # The capped envelope conservatively bounds the open sample.
        top = bottom + CAP_TOP[ml] * axis
        radius = CAP_RADIUS[ml] * np.sqrt(np.maximum(0, 1 - axis**2))
        low, high = np.minimum(bottom, top) - radius, np.maximum(bottom, top) + radius
        half = np.array([RACK_HALF_X, RACK_HALF_Y])
        side = np.any(low[:2] > half) or np.any(high[:2] < -half)
        return bool(low[2] > RACK_RIM or (side and low[2] + self.plan.center[2] >= BENCH_HEIGHT))

    def sample(self, step, readback):
        elapsed_steps = int(self.previous_step is not None)
        self.readback = readback
        self.invalid_state = not all(np.isfinite(value).all() for value in self.readback.values())
        if self.invalid_state:
            return False
        self.previous_step = step
        self.steps += elapsed_steps
        if not self.base_poses:
            self.base_poses = {name: self.readback[key].copy() for name, key in self.base_links.items()}
        if self.steps < self.warmup_steps:
            self.liquid.observe(self)
            return False
        if self.layout is None or not self.layout["accepted"]:
            original_slots = {label: self.seated(label, slot) for label, slot in self.plan.origins.items()}
            fixed = self.fixed_mounts()
            self.layout = {
                "original_slots": original_slots,
                "fixed_mounts": fixed,
                "accepted": all(original_slots.values()) and fixed,
            }
            self.phase = "operate"
        if not self.layout["accepted"]:
            return False
        target = self.plan.target
        if not self.target_extracted and self.outside_rack(target):
            self.target_extracted = True
            self.event("tube_lifted", target)
        self.liquid.observe(self)
        settled = self.target_extracted and self.liquid.assess_terminal(self)
        if not settled:
            self.settled_at = None
        elif self.settled_at is None:
            self.settled_at = self.steps
        return self.complete

    def fixed_mounts(self):
        return all(
            np.allclose(self.readback[key], self.base_poses[role], rtol=0, atol=1e-5)
            for role, key in self.base_links.items()
        )

    @property
    def drawn(self):
        return self.liquid.phase in {"drawn", "complete"} and not self.liquid.failed

    def aspiration_score(self):
        return (30 if self.target_extracted else 0) + (50 if self.drawn else 0)


@task("lab.A_single_aspiration", category="laboratory")
class A_SingleAspiration(BaseLabTask):
    allow_third_view = False
    policy_available_entity = (
        "robot/handling_arm",
        "robot/pipette_arm",
        "sensor/head_camera",
        "sensor/holding_wrist_camera",
        "sensor/pipette_wrist_camera",
    )

    def __init__(self, *, mode=None, solver_options=None, **options):
        options.setdefault("observation_keys", LAB_OBSERVATION_KEYS)
        super().__init__(**options)
        if mode not in (None, "default"):
            raise ValueError(f"Unsupported aspiration mode: {mode}")
        self.solver_options = {"jacobian": "sparse", "noslip_iterations": 0, **(solver_options or {})}

    def configure_world(self, cfg):
        super().configure_world(cfg)
        if self.cameras_enabled:
            configure_transmission(cfg)
        self.cfg.observation_keys.extend(("robot/*/target_qpos", "sensor/grasp_*/*"))

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.evidence_by_env[env].reset()
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.cache = TemporaryDirectory(prefix="lab-aspiration-")
        self.add_lab_room()

        declare_lab_workbench(self, self.cache.name, fixtures=False)
        include_cameras = self.cameras_enabled
        handling_cfg = self.arm_config(
            "handling_arm",
            (0.0, 0.37, 0.824, 0.0, 0.0, 1.0, 0.0),
            cache_dir=self.cache.name,
            wrist_camera="holding_wrist_camera",
        )
        self.create_robot(handling_cfg)
        self.create_robot(_make_pipette_robot(self, handling_cfg, include_cameras=include_cameras))
        if self.cameras_enabled:
            self.add_camera(
                "head_camera",
                eye=(0.0, -1.46, BENCH_HEIGHT + 0.626),
                target=(0.0, -0.26, BENCH_HEIGHT + 0.285),
                fovy=50.0,
                parent=None,
                width=640,
                height=480,
                data_types=("rgb",),
                far=15.0,
            )
            self.add_camera(
                "rack_view",
                eye=(0.0, -0.285, 0.142),
                target=(0.0, 0.0, 0.062),
                fovy=38.0,
                parent="source_rack",
                width=640,
                height=480,
                data_types=("rgb",),
                far=15.0,
            )
            self.cfg.observation_keys.append("sensor/*/rgb")

    def resample_episode(self, rng, layout):
        plan = _layout(rng)
        self.plan = plan
        self._declare_station(plan, layout)
        return plan

    def _declare_station(self, plan, layout):
        liquids = tuple(
            _LiquidEvidence(self.asset_resources.assets_root, plan)
            for _ in range(self.asset_num_envs)
        )
        samples = _declare_samples(self, layout, plan, liquids[0])
        base_links = {
            "handling_arm": "robot/handling_arm/link/base/pose",
            "pipette_arm": "robot/pipette_arm/link/base/pose",
        }
        self.evidence_by_env = tuple(
            _AspirationEvidence(plan, samples, base_links, liquid, self.cfg) for liquid in liquids
        )
        if self.cameras_enabled:
            for env_id, state in enumerate(self.evidence_by_env):
                state.visuals = AspirationVisuals(self.env_builder.world, env_id, samples)
        self.evidence_by_env[0].liquid.declare_sensor(self)

    def bind_observations(self, session, world):
        state = self.evidence_by_env[0]
        attach_tube_liquids(world, [state.tubes[key].body for key in state.liquid.identities],
                            [row.liquid.fluid for row in self.evidence_by_env],
                            offsets=GEOM_POSITION, rotation=GEOM_ROTATION)
        super().bind_observations(session, world)

    def instruction(self, env_id: int) -> str:
        return (
            f"Remove tube number {int(self.plan.target[1:])} from the rack. Use the pipette on the right arm "
            "to aspirate once from this tube. Finish with the tip clear of the tube opening."
        )


    def _step_aspiration(self, observation):
        step = observation.metadata["revision"]
        episodes = observation.metadata.get("episode_ids")
        evidence = [self.evidence_by_env[env_id] for env_id in observation.env_ids]
        pending = [
            row
            for row, (env_id, state) in enumerate(zip(observation.env_ids, evidence, strict=True))
            if state.should_sample(step, 0 if episodes is None else episodes[env_id])
        ]
        results = [state.complete and not state.invalid_state for state in evidence]
        if pending:
            values = observation.read(evidence[0].keys, target_device="cpu")
            for row in pending:
                state = evidence[row]
                results[row] = state.sample(step, {key: value[row].numpy() for key, value in values.items()})
                if state.visuals is not None:
                    state.visuals.update(state.liquid.fluid.surfaces, GEOM_ROTATION, GEOM_POSITION, state.drawn)
        return results

    def _check_stage(self, observation, *, next_stages):
        complete = self._step_aspiration(observation)
        result = []
        for env, done in zip(observation.env_ids, complete, strict=True):
            evidence = self.evidence_by_env[env]
            if done:
                result.append(FINISH)
                continue
            stage = (
                {"approach": "submerge", "inserted": "press", "drawn": "withdraw", "complete": "stabilize"}[
                    evidence.liquid.phase
                ]
                if evidence.target_extracted
                else None
            )
            result.append(stage if stage in next_stages else None)
        return result

    @cached_property
    def check(self):
        stages = ("lift", "submerge", "press", "withdraw", "stabilize")
        process_nodes = []
        for index, stage in enumerate(stages):
            next_stages = stages[index + 1 :]
            process_nodes.append(
                CheckNode(
                    stage,
                    score=0,
                    targets=(*next_stages, FINISH),
                    transition=partial(self._check_stage, next_stages=next_stages),
                )
            )
        return Check(
            name=self.task_name,
            initial_state="lift",
            process_check_score=20,
            step_check_score=80,
            step_check=lambda obs: StepCheckResult(
                points=[self.evidence_by_env[env].aspiration_score() for env in obs.env_ids]
            ),
            process_nodes=(*process_nodes, CheckNode(FINISH, score=20, progress=0.2, success=True)),
        )


# Original actuator names, preload, and measured tip transform for the installed pipette.
PIPETTE_CALIBRATION = {
    "source_sha256": "377556fa29c2cd6b33694dcf3ce38539b784a3877e82f79fba07f9fe298812d9",
    "actuators": [
        "1/ur:shoulder_pan",
        "1/ur:shoulder_lift",
        "1/ur:elbow",
        "1/ur:wrist_1",
        "1/ur:wrist_2",
        "1/ur:wrist_3",
        "1/ur:dh:rh_thj1",
        "1/ur:dh:rh_thj2",
        "1/ur:dh:rh_thj3",
        "1/ur:dh:rh_fft1",
        "1/ur:dh:rh_ffj2",
        "1/ur:dh:rh_fft3",
        "1/ur:dh:rh_mfj2",
        "1/ur:dh:rh_mft3",
        "1/ur:dh:rh_rfj2",
        "1/ur:dh:rh_rft3",
        "1/ur:dh:rh_lfj2",
        "1/ur:dh:rh_lft3",
    ],
    "initial_ctrl": [
        0.0,
        -1.5708,
        1.5708,
        0.0,
        1.5708,
        1.5708,
        0.0,
        0.0,
        0.0,
        0.0,
        1.3,
        1.00592188,
        1.3,
        1.07486328,
        1.3,
        1.00580566,
        1.3,
        1.0,
    ],
    "initial_joint_positions": {
        "shoulder_pan": 0.0,
        "shoulder_lift": -1.5708,
        "elbow": 1.5708,
        "wrist_1": 0.0,
        "wrist_2": 1.5708,
        "wrist_3": 1.5708,
        "rh_thj1": 0.0,
        "rh_thj2": 0.0,
        "rh_thj3": 0.0,
        "rh_thj4": 0.0,
        "rh_ffj1": 0.0,
        "rh_ffj2": 1.3,
        "rh_ffj3": 0.80592188,
        "rh_ffj4": 0.80592188,
        "rh_mfj2": 1.3,
        "rh_mfj3": 0.87486328,
        "rh_mfj4": 0.87486328,
        "rh_rfj1": 0.0,
        "rh_rfj2": 1.3,
        "rh_rfj3": 0.80580566,
        "rh_rfj4": 0.80580566,
        "rh_lfj1": 0.0,
        "rh_lfj2": 1.3,
        "rh_lfj3": 0.8,
        "rh_lfj4": 0.8,
        "tool_pipette_ejector": 0.0,
        "tool_pipette_button": 0.0,
        "tool_knob": 0.0,
    },
    "wrist_to_tip": [
        [-1.785117117423582e-17, -5.23438677294336e-17, 0.9999999999999983, -0.15299999999999972],
        [-7.681272682394068e-17, -0.9999999999999984, -5.2343848503407456e-17, 0.2599999999999996],
        [0.9999999999999983, -7.681299976561975e-17, 3.480039682685669e-17, 0.05022559999999995],
        [0.0, 0.0, 0.0, 1.0],
    ],
    "home_tip_mount_xyz": [-0.1842252069663763, 0.6519986233770713, 0.33500018448709534],
}

PIPETTE_ACTUATORS = tuple(PIPETTE_CALIBRATION["actuators"])
PIPETTE_CHANNELS = tuple(name.rsplit(":", 1)[-1] for name in PIPETTE_ACTUATORS)
PIPETTE_JOINTS = pipette_joints(PIPETTE_CHANNELS)
THUMB_INDEX = PIPETTE_CHANNELS.index("rh_thj3")


# fmt: on
