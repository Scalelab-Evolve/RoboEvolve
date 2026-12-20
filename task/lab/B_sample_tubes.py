"""Transfer one pipette dose between labeled tubes and return both sealed tubes."""

import os
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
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
from roboevolve.scene.actor.actors.meshplane_fluid import attach_tube_liquids
from roboevolve.scene.sensor import PipetteSensorCfg, TubeContactSensor
from task.registry import task

from .base_lab_task import LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    ARM_JOINTS,
    DEFAULT_UPSTREAM,
    LAB_WORKBENCH_RACKS,
    PIPETTE_REST,
    PIPETTE_WRIST_CAMERA,
    TIP_ROTATION,
    SettlingWindow,
    Tightening,
    _write_lab_workbench,
    configure_threaded_sample,
    make_pipette_wrist_camera,
    pipette_joints,
    sample_prints,
    ur5e_pad_paths,
    with_label,
)

LABELS = (1, 2, 3, 4)
IDENTITIES = tuple(f"T{label:02d}" for label in LABELS)
# The native centrifuge_10slot-15ml site defines a 3 x 6 grid at 36 mm pitch.
# The exported rack marks cover the separate 50 mL grid.
SMALL_SOURCE_WELLS = ((-0.018, 0.036, -0.024), (0.018, -0.036, -0.024))
HANDLING_MOUNT = (0.0, 0.37, 0.824, 0.0, 0.0, 1.0, 0.0)
CAP_MOUNT = (0.40, 0.0, 0.824, 0.0, 0.0, -(2**-0.5), 2**-0.5)
PIPETTE_MOUNT = (
    -0.49,
    -0.445,
    0.824,
    0.0,
    0.0,
    np.sin(np.deg2rad(-145.0) / 2),
    np.cos(np.deg2rad(-145.0) / 2),
)
PIPETTE_CHANNELS = (
    *ARM_JOINTS,
    "rh_thj1",
    "rh_thj2",
    "rh_thj3",
    "rh_fft1",
    "rh_ffj2",
    "rh_fft3",
    "rh_mfj2",
    "rh_mft3",
    "rh_rfj2",
    "rh_rft3",
    "rh_lfj2",
    "rh_lft3",
)
PIPETTE_JOINTS = pipette_joints(PIPETTE_CHANNELS)
# Keep the hand in the head camera, to the left of the pickup corridor.
PIPETTE_PARK = (-0.25, -2.02, 2.10, -0.08, 1.57, 1.57)
RACK_CENTER = (0.050, -0.270, 0.854)
RACK_JITTER = (0.200, 0.095)
MAX_YAW_DEG = 30.0
TIP_OFFSET = (-0.153, 0.260, 0.0502256)
LEGACY_LIQUID_OFFSET = np.array((-0.00002146976, 0.00002440122, 0.05587497749))
LEGACY_LIQUID_ROTATION = np.array(
    (
        (0.6770592596, -0.7359275360, -0.0011919066),
        (0.7359283959, 0.6770574080, 0.0016317111),
        (-0.0003938319, -0.0019819230, 0.9999979584),
    )
)
TIP_LINK = "robot/pipette_arm/link/wrist_3_link/pose"
MIN_DOSE_STROKE = 0.001
# A released tube can rest on the rack entrance above its nominal floor.
RETURN_SLOT_HEIGHT = (-0.01, 0.03)


@dataclass(frozen=True)
class _TubeModel:
    asset: str
    liquid_ml: tuple[float, float]
    barrel_grip_height: float
    cap_grip_height: float
    closed_radius: float
    closed_height: float


SMALL_TUBE = _TubeModel("15ml", (10.3, 10.8), 0.060, 0.1188, 0.012, 0.12260)
LARGE_TUBE = _TubeModel("50ml", (34.0, 36.0), 0.060, 0.11475, 0.01775, 0.11965)
TUBE_MODELS = (SMALL_TUBE, SMALL_TUBE, LARGE_TUBE, LARGE_TUBE)


def _transfer_order(rng, source_tube, destination_tube):
    if source_tube is None and destination_tube is None:
        return tuple(rng.sample(range(len(LABELS)), 2))
    fixed = source_tube if source_tube is not None else destination_tube
    if source_tube is None or destination_tube is None:
        other = int(rng.choice([label for label in LABELS if label != fixed]))
        source_tube, destination_tube = (other, fixed) if source_tube is None else (fixed, other)
    return LABELS.index(source_tube), LABELS.index(destination_tube)


def _body_name(identity):
    return f"tube_{identity}"


def _cap_name(identity):
    return f"cap_{identity}"


def _make_pipette(task, handling_cfg, *, include_cameras):
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim import UsdFileCfg

    from roboevolve.scene.robot import BaseRobotCfg, ControlGroupCfg

    controls = (*PIPETTE_PARK, *PIPETTE_REST)
    joint_positions = dict(zip(PIPETTE_JOINTS, controls, strict=True))
    for finger, value in (("ff", 0.80592188), ("mf", 0.87486328), ("rf", 0.80580566), ("lf", 0.8)):
        joint_positions.update({f"rh_{finger}j{j}": value for j in (3, 4)})
    joint_positions.update(rh_thj4=0.0, tool_pipette_ejector=0.0, tool_pipette_button=0.0, tool_knob=0.0)
    path = task.asset_resources.assets_root / "embodiments/autobio-ur5e-dexhand-pipette/pipette_arm.usdc"

    class PipetteArm(handling_cfg.robot_type):
        def reset(self, env_ids=None):
            qpos = self.get_qpos(env_ids)
            home = qpos.new_tensor([joint_positions[joint] for joint in PIPETTE_JOINTS])
            at_home = torch.isclose(qpos, home, atol=1e-5, rtol=0.0).all(dim=1, keepdim=True)
            target = torch.where(at_home, qpos.new_tensor(controls), qpos)
            self.apply_group_target("joint", target, env_ids=env_ids)

    tip = np.eye(4)
    tip[:3, :3], tip[:3, 3] = TIP_ROTATION, TIP_OFFSET
    return BaseRobotCfg(
        name="pipette_arm",
        joint_names=PIPETTE_JOINTS,
        asset_path=path,
        native_cfg=ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/pipette_arm",
            spawn=UsdFileCfg(usd_path=str(path)),
            actuators={},
            init_state=ArticulationCfg.InitialStateCfg(joint_pos=joint_positions),
        ),
        source_prim_path="/pipette_arm",
        pose=PIPETTE_MOUNT,
        robot_type=PipetteArm,
        sensor_cfgs={PIPETTE_WRIST_CAMERA: make_pipette_wrist_camera(TIP_OFFSET)} if include_cameras else {},
        control_groups=(ControlGroupCfg("left_arm", ARM_JOINTS, tool_frame="wrist_3_link"),),
        tcp2ee={"wrist_3_link": np.linalg.inv(tip).tolist()},
        metadata={
            "manipulation": {"left": {"base_link": "base", "ee_link": "wrist_3_link"}},
            "native_actuator_names": ["drive_" + channel for channel in PIPETTE_CHANNELS],
            "native_control_scale": [1.0] * len(PIPETTE_CHANNELS),
            "configure_prim": partial(
                configure_pipette, configure=handling_cfg.metadata["configure_prim"].func
            ),
            "layout_bbox": ((-0.15, -0.15, 0.0), (0.15, 0.15, 0.70)),
        },
    )


def _pair(a, b, sliding, dimension=3):
    return {
        "first": a,
        "second": b,
        "condim": dimension,
        "friction": [*sliding, 0.008, 0.0005, 0.0005],
        "solref": [0.002, 1.0],
        "solimp": [0.9, 0.95, 0.001, 0.5, 2.0],
    }


def _configure_body(prim, stage, *, geometry, **kwargs):
    configure_threaded_sample(prim, stage, **kwargs)
    if geometry is not None:
        declare_sample_fill(prim, geometry)


class _LiquidSurfaces:
    def __init__(self, upstream, assets_root, volumes):
        self.native = load_meshplane(upstream)
        self.meshes, self.volumes, self.offsets = [], [], []
        self.rims, self.radii, self.floors = [], [], []
        for tube, volume in zip(TUBE_MODELS, volumes, strict=True):
            path = assets_root / "scene/laboratory" / f"liquid_interior_{tube.asset}.npz"
            with np.load(path, allow_pickle=False) as data:
                vertices = data["vertices"]
                if tube.asset == "50ml":
                    vertices = vertices @ LEGACY_LIQUID_ROTATION.T + LEGACY_LIQUID_OFFSET
                boundary = data["boundary"]
                mesh = self.native.Mesh(vertices, data["faces"], boundary)
            rim = vertices[boundary]
            center = rim.mean(axis=0)
            self.rims.append(center)
            self.radii.append(np.linalg.norm(rim[:, :2] - center[:2], axis=1).min() - 0.001)
            self.floors.append(vertices[:, 2].min())
            self.offsets.append(
                LEGACY_LIQUID_OFFSET
                if tube.asset == "50ml"
                else (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
            )
            if not 0.0 < volume < 0.9 * mesh.volume:
                raise ValueError(f"Fill is outside the original {tube.asset} liquid cavity")
            self.meshes.append(mesh)
            self.volumes.append(volume)
        self.rims = np.asarray(self.rims)
        self.radii = np.asarray(self.radii)
        self.floors = np.asarray(self.floors)
        self.offsets = np.asarray(self.offsets)
        self.states = {}

    def plane(self, env, index):
        return self.states[env].plane(index)

    def submerged(self, index, point, plane):
        normal, distance = plane
        return self.inside(index, point) and distance - normal @ point > 0.003

    def inside(self, index, point):
        return (
            np.linalg.norm(point[:2] - self.rims[index, :2]) < self.radii[index]
            and self.floors[index] + 0.002 < point[2] < self.rims[index, 2]
        )


class _TubeReadback(TubeContactSensor):
    def bind(self, solver, extensions):
        super().bind(solver, extensions)
        names = [solver.mj_model.geom(i).name for i in range(solver.mj_model.ngeom)]
        self.source_rack = torch.tensor(
            ["/source_rack/" in name for name in names],
            device=self.parts.device,
        )
        if not self.source_rack.any():
            raise ValueError("Missing native source rack colliders")

    def __call__(self, extensions, owner, mask, *, device):
        import warp as wp

        result = super().__call__(extensions, owner, mask, device=device)
        c = extensions.contact
        ids = wp.to_torch(c.geom).long()
        a, b = ids.clamp(0, len(self.parts) - 1).unbind(-1)
        supported = ((self.parts[a] == 0) & self.source_rack[b]) | (
            (self.parts[b] == 0) & self.source_rack[a]
        )
        worlds = wp.to_torch(c.worldid).long()
        env = worlds.clamp(0, extensions.nworld - 1)
        valid = (
            (self.rows < wp.to_torch(extensions.contact_count)[0])
            & ((ids >= 0) & (ids < len(self.parts))).all(-1)
            & (env == worlds)
            & wp.to_torch(extensions.contact_valid)[env]
            & (wp.to_torch(c.efc_address)[:, 0] >= 0)
            & (wp.to_torch(c.dist) <= 0.001)
        )
        counts = torch.zeros(extensions.nworld, device=device)
        counts.scatter_add_(0, env, (supported & valid).to(counts.dtype))
        result["tube_support"] = counts[:, None]
        return result


@dataclass
class _History:
    episode: int
    step: int
    completed: int = 0
    sampled: bool = False
    dispensed: bool = False
    phase: str = "open"
    previous_open: tuple[bool, ...] | None = None
    entry_plunger: float = 0.0
    entry_step: int = 0
    released_plunger: float = 0.0
    dose_stroke: float = 0.0
    failed: bool = False
    seals: dict[int, Tightening] = field(default_factory=dict)

    def observe_seal(self, body, index):
        motion = self.seals.setdefault(index, Tightening())
        gap = body["gap"][index]
        if np.linalg.norm(gap) > 0.008 or body["alignment"][index] <= 0.99:
            motion.detach()
            return
        motion.observe(body["yaw"][index], gap[2], body["thread"][index])

    def sealed(self, body, index):
        return index in self.seals and self.seals[index].secured() and body["covered"][index]


def _geometry(tubes, caps, thread_centers, mouths, cap_centers, radii, cap_heights):
    rotations = Rotation.from_quat(tubes[:, 3:]).as_matrix()
    cap_rotations = Rotation.from_quat(caps[:, 3:]).as_matrix()
    inverse = rotations.transpose(0, 2, 1)
    relative = inverse @ cap_rotations
    bolt, nut = np.asarray(thread_centers).transpose(1, 0, 2)
    cap_origins = (inverse @ (caps[:, :3] - tubes[:, :3])[..., None])[..., 0]
    # The cap actor origin is near the barrel base. Measure at the actual
    # thread centers and subtract the native axial offset of a seated cap.
    gap = cap_origins + (relative @ nut[..., None])[..., 0] - bolt
    gap[:, 2] -= nut[:, 2] - bolt[:, 2]
    yaw = np.arctan2(relative[:, 1, 0] - relative[:, 0, 1], relative[:, 0, 0] + relative[:, 1, 1])
    alignment = relative[:, 2, 2]
    mouth_in_cap = (relative.transpose(0, 2, 1) @ (mouths - cap_origins)[..., None])[..., 0] - cap_centers
    mouth_radius, cap_radius = radii.T
    lip_height = mouth_radius * np.sqrt(np.maximum(0.0, 1.0 - alignment**2))
    covers_mouth = (
        (alignment > 0.0)
        & (np.linalg.norm(mouth_in_cap[:, :2], axis=1) + mouth_radius <= cap_radius)
        & (abs(mouth_in_cap[:, 2]) + lip_height <= cap_heights)
    )
    return rotations, alignment, gap, yaw, covers_mouth


@task("lab.B_sample_tubes", category="laboratory")
class B_SampleTubes(BaseLabTask):
    policy_available_entity = (
        "robot/holding_arm",
        "robot/cap_arm",
        "robot/pipette_arm",
        "sensor/head_camera",
        "sensor/holding_wrist_camera",
        "sensor/cap_wrist_camera",
        "sensor/pipette_wrist_camera",
    )
    contact_substeps = 3

    def __init__(
        self, *, upstream=None, source_tube=None, destination_tube=None, cap_grip_friction=2.0, **options
    ):
        options.setdefault("observation_keys", LAB_OBSERVATION_KEYS)
        super().__init__(**options)
        for label in (source_tube, destination_tube):
            if label is not None and (type(label) is not int or label not in LABELS):
                raise ValueError("B2 tube numbers must be integers from 1 to 4")
        if source_tube is not None and source_tube == destination_tube:
            raise ValueError("B2 source and destination must be different tubes")
        if not np.isfinite(cap_grip_friction) or cap_grip_friction <= 0.0:
            raise ValueError("B2 cap grip friction must be positive and finite")
        self.source_tube, self.destination_tube = source_tube, destination_tube
        self.cap_grip_friction = cap_grip_friction
        self.upstream = Path(upstream or os.environ.get("ROBOEVOLVE_LAB_UPSTREAM", DEFAULT_UPSTREAM))
        # Equal normal/tangential impedance avoids ill-conditioned friction
        # constraints when several threaded parts strike the floor together.
        self.solver_options = {
            "jacobian": "sparse",
            "noslip_iterations": 0,
            "impratio": 1.0,
            "nconmax": 8192,
            "njmax": 16384,
        }
        self.window = SettlingWindow(self.cfg)

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.history = {}
        if self.cameras_enabled:
            configure_transmission(cfg)

    def bind_observations(self, session, world):
        attach_tube_liquids(world, [_body_name(key) for key in IDENTITIES],
                            [self.liquid.states[i] for i in range(self.asset_num_envs)],
                            offsets=self.liquid.offsets)
        super().bind_observations(session, world)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        self.window.clear(session.env_ids)
        for env in session.env_ids:
            self.history.pop(env, None)
            if self.cameras_enabled:
                self.views[env].reset()
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        self.cache = TemporaryDirectory(prefix="lab-batch-sampling-")
        bench_path = Path(self.cache.name) / "fixtures.usdc"
        _write_lab_workbench(bench_path, named_supports=True, fixtures=False)
        self.create_actor("fixtures", actor_type="static", ref_or_path=bench_path, frame="env")

    def resample_episode(self, rng, layout):
        center = jitter_xy(rng, RACK_CENTER, x=RACK_JITTER[0], y=RACK_JITTER[1])
        yaw = rng.uniform(-MAX_YAW_DEG, MAX_YAW_DEG)
        source = (*center, *Rotation.from_euler("z", yaw, degrees=True).as_quat())
        order = _transfer_order(rng, self.source_tube, self.destination_tube)
        small, large = rng.sample(range(2), 2), rng.sample(range(2), 2)
        volumes = tuple(rng.uniform(*tube.liquid_ml) * 1e-6 for tube in TUBE_MODELS)
        labels = sample_prints(
            self,
            rng,
            [
                (_body_name(k), _cap_name(k), int(model.asset[:-2]), i)
                for i, (k, model) in enumerate(zip(IDENTITIES, TUBE_MODELS, strict=True), 1)
            ],
        )
        return source, order, small, large, volumes, labels

    def build_station(self):
        self.source, _, small, large, volumes, labels = self.episodes[0]
        self.prints, self.sample_visuals = labels
        self.orders = tuple(ep[1] for ep in self.episodes)
        seats = self.tube_rack("source_rack", self.source)
        small_wells = np.repeat(np.eye(4)[None], len(SMALL_SOURCE_WELLS), axis=0)
        small_wells[:, :3, 3] = SMALL_SOURCE_WELLS
        large_wells = np.asarray([seats[slot] for slot in (4, 5)])
        self.slot_frames = np.concatenate((small_wells[small], large_wells[large]))
        include_cameras = self.cameras_enabled
        handling = self.arm_config(
            "holding_arm", HANDLING_MOUNT, cache_dir=self.cache.name, wrist_camera="holding_wrist_camera"
        )
        cap_arm = self.arm_config(
            "cap_arm", CAP_MOUNT, cache_dir=self.cache.name, wrist_camera="cap_wrist_camera"
        )
        # Park outside the cap arm's approach corridor before the first grasp.
        handling.native_cfg.init_state.joint_pos["shoulder_pan"] = -np.pi / 3.0
        # The same home orientation with a positive winding leaves opening travel.
        cap_arm.native_cfg.init_state.joint_pos["wrist_3"] = 3.0 * np.pi / 2.0
        self.create_robot(handling)
        self.create_robot(cap_arm)
        self.create_robot(_make_pipette(self, handling, include_cameras=include_cameras))
        self.fingers = {
            role: ur5e_pad_paths(self.asset_resources.assets_root, role)
            for role in ("holding_arm", "cap_arm")
        }
        self.liquid = _LiquidSurfaces(self.upstream, self.asset_resources.assets_root, volumes)
        self._declare_samples()
        sensor = PipetteSensorCfg(IDENTITIES, tuple(map(tuple, self.liquid.offsets)), plunger=True)
        self.create_sensor(sensor.sensor("liquid"))
        self.cfg.observation_keys.extend(
            [
                "scene/env_origin/world",
                "actor/source_rack/pose/env",
                TIP_LINK,
                "robot/*/target_qpos",
                *(f"sensor/liquid/{field}" for field in (*sensor.output_fields, "plunger")),
            ]
        )
        self.views = {}
        for env in range(self.asset_num_envs):
            self.liquid.states[env] = TubeLiquids(self.liquid.native, self.liquid.meshes, self.liquid.volumes)
            if include_cameras:
                names = {i: _body_name(identity) for i, identity in enumerate(IDENTITIES)}
                self.views[env] = AspirationVisuals(self.env_builder.world, env, names)
        if include_cameras:
            self.add_camera(
                "head_camera",
                eye=(0.0, -1.58, 1.57),
                target=(-0.05, -0.12, 1.065),
                fovy=48.0,
                width=640,
                height=480,
                data_types=("rgb",),
            )
            self.add_camera(
                "rack_view",
                eye=(0.0, -0.35, 0.17),
                target=(0.0, 0.0, 0.063),
                parent="source_rack",
                fovy=40.0,
                width=640,
                height=480,
                data_types=("rgb",),
            )
            self.cfg.observation_keys.append("sensor/*/rgb")

    def _declare_samples(self):
        from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        self.sample_keys = []
        self.thread_pitches = []
        self.thread_centers = []
        mouths, cap_centers, radii, cap_heights = [], [], [], []
        for index, (identity, model) in enumerate(zip(IDENTITIES, TUBE_MODELS, strict=True)):
            tube = _body_name(identity)
            cap = _cap_name(identity)
            assets = {
                kind: self.asset_resources.describe_actor(
                    "rigid", f"autobio_centrifuge_tube_{model.asset}_{kind}/0"
                )
                for kind in ("body", "cap")
            }
            (bolt,) = assets["body"].metadata["mechanisms"]["threads"]
            (nut,) = assets["cap"].metadata["mechanisms"]["threads"]
            if bolt["pitch"] != nut["pitch"] or bolt["radius"] != nut["radius"]:
                raise ValueError(f"Mismatched original threads for {model.asset}")
            self.thread_pitches.append(bolt["pitch"])
            self.thread_centers.append((bolt["position"], nut["position"]))
            (barrel,) = (
                geom
                for geom in assets["body"].metadata["mechanisms"]["contact_geoms"]
                if geom["name"] == "body_cyl"
            )
            (lid,) = (
                geom
                for geom in assets["cap"].metadata["mechanisms"]["contact_geoms"]
                if geom["name"] == "cap_cyl"
            )
            x, y, z = barrel["position"]
            mouths.append((x, y, z + barrel["size"][1]))
            cap_centers.append(lid["position"])
            radii.append((barrel["size"][0], lid["size"][0]))
            cap_heights.append(lid["size"][1])
            pairs = [
                _pair({"actor": _cap_name(other), "geom": "nut"}, {"actor": tube, "geom": geom}, friction)
                for other in IDENTITIES
                for geom, friction in (("bolt", (0.13, 0.13)), ("body_cyl", (0.08, 1.0)))
            ]
            for role, target, geom in (("holding_arm", tube, "body_cyl"), ("cap_arm", cap, "cap_cyl")):
                friction = self.cap_grip_friction if role == "cap_arm" else 1.0
                pairs.extend(
                    _pair({"path": path}, {"actor": target, "geom": geom}, (friction, friction), 4)
                    for paths in self.fingers[role].values()
                    for path in paths
                )
            group = f"thread_{identity}"
            groups = {group: pairs}
            offset = self.slot_frames[index, :3, 3]
            rack_rotation = Rotation.from_quat(self.source[3:])
            position = self.source[:3] + rack_rotation.apply(offset)
            facing = rack_rotation * Rotation.from_euler("z", -90, degrees=True)
            liquid_mesh = liquid_fill_geometry(
                self.liquid.native, self.liquid.meshes[index], self.liquid.volumes[index]
            )
            for kind, name in (("body", tube), ("cap", cap)):
                info = assets[kind]
                configure = partial(
                    _configure_body,
                    contact_substeps=self.contact_substeps,
                    mechanisms=info.metadata["mechanisms"],
                    contact_pairs=groups if kind == "body" else None,
                    markers=(),
                    geometry=liquid_mesh if kind == "body" else None,
                )
                self.create_actor(
                    name,
                    actor_type="rigid",
                    ref_or_path=info.path / "object.usd",
                    pose=(*position, *facing.as_quat()),
                    frame="env",
                    source_prim_path=info.metadata["source_prim_path"],
                    configure_prim=with_label(self.sample_visuals[name], configure),
                )
            fields = ("contacts", "pad_contacts", "part_velocities", "tube_support")
            native = MechanismSensorCfg(
                prim_path="{ENV_REGEX_NS}/" + tube,
                contact_group=group,
                output_fields=fields,
                output_callback=_TubeReadback(identity, self.fingers),
            )
            self.create_sensor(SensorCfg(group, native_cfg=native, wrapper=native))
            keys = tuple(f"sensor/{group}/{field}" for field in fields)
            self.sample_keys.append(keys)
            self.cfg.observation_keys.extend([f"actor/{tube}/pose/env", f"actor/{cap}/pose/env", *keys])
        self.mouths = np.asarray(mouths)
        self.cap_centers = np.asarray(cap_centers)
        self.radii = np.asarray(radii)
        self.cap_heights = np.asarray(cap_heights)

    def instruction(self, env_id: int) -> str:
        source, destination = (LABELS[index] for index in self.orders[env_id])
        return (
            f"Open source tube {source} and take one sample with the installed pipette. "
            "Press the plunger above the rim before immersion and release it while the tip is submerged. "
            "Withdraw the tip, tighten the original cap and release the source upright in its original slot. "
            f"Then open tube {destination}. Dispense the entire sample only with the tip inside this tube. "
            "Withdraw the tip, tighten the original cap and release the tube upright in its original slot. "
            "Leave all four tubes steady in their original slots."
        )

    def _measure(self, observation, row):
        def read(key):
            return observation.read(key)[row].detach().cpu().numpy()

        tubes = np.stack([read(f"actor/{_body_name(identity)}/pose/env") for identity in IDENTITIES])
        caps = np.stack([read(f"actor/{_cap_name(identity)}/pose/env") for identity in IDENTITIES])
        rack = read("actor/source_rack/pose/env")
        wrist = read(TIP_LINK)
        poses = np.vstack((tubes, caps, rack, wrist))
        if not np.isfinite(poses).all() or (np.linalg.norm(poses[:, 3:], axis=1) < 1e-8).any():
            return None
        rotations, alignment, gap, yaw, covers_mouth = _geometry(
            tubes,
            caps,
            self.thread_centers,
            self.mouths,
            self.cap_centers,
            self.radii,
            self.cap_heights,
        )
        axes = rotations[:, :, 2]
        active, clear_rack, steady = [], [], []
        rack_rotation = Rotation.from_quat(rack[3:])
        local_slots = self.slot_frames[:, :3, 3]
        rack_tubes = rack_rotation.inv().apply(tubes[:, :3] - rack[:3])
        rack_axes = rack_rotation.inv().apply(axes)
        slot_offsets = rack_tubes - local_slots
        in_slot = (
            (np.linalg.norm(slot_offsets[:, :2], axis=1) <= 0.01)
            & (slot_offsets[:, 2] >= RETURN_SLOT_HEIGHT[0])
            & (slot_offsets[:, 2] <= RETURN_SLOT_HEIGHT[1])
            & (rack_axes[:, 2] > 0.985)
        )
        # Compiled source-rack enclosure at its shared workbench pose.
        rack_min = np.array((-0.3125, -0.338, 0.824)) - LAB_WORKBENCH_RACKS[0][1]
        rack_max = np.array((-0.1075, -0.242, 0.884)) - LAB_WORKBENCH_RACKS[0][1]
        for i, (contact, _, speeds, support) in enumerate(self.sample_keys):
            active.append(read(contact)[2 * i] > 0)
            source_contact = read(support)[0] > 0
            tube = TUBE_MODELS[i]
            ends = np.stack((rack_tubes[i], rack_tubes[i] + tube.closed_height * rack_axes[i]))
            section = tube.closed_radius * np.sqrt(np.maximum(0.0, 1.0 - rack_axes[i] ** 2))
            clear_rack.append(
                not source_contact
                and (
                    np.any(ends.min(axis=0) - section > rack_max)
                    or np.any(ends.max(axis=0) + section < rack_min)
                )
            )
            velocity = read(speeds).reshape(-1, 6)
            steady.append(
                np.linalg.norm(velocity[:, :3], axis=1).max() < 0.025
                and np.linalg.norm(velocity[:, 3:], axis=1).max() < 0.35
            )
        active = np.asarray(active)
        closed = active & (np.linalg.norm(gap[:, :2], axis=1) < 0.0016) & (abs(gap[:, 2]) < 0.002)
        closed &= alignment > 0.996
        opened = (~active) & (np.linalg.norm(gap, axis=1) > 0.024)
        tip = wrist[:3] + Rotation.from_quat(wrist[3:]).apply(TIP_OFFSET)
        local_tip = (rotations.transpose(0, 2, 1) @ (tip - tubes[:, :3])[..., None])[..., 0]
        return dict(
            tubes=tubes,
            closed=closed,
            opened=opened,
            yaw=yaw,
            retained=active & covers_mouth,
            in_slot=in_slot,
            clear_rack=np.asarray(clear_rack),
            steady=np.asarray(steady),
            gap=gap,
            alignment=alignment,
            covered=covers_mouth,
            thread=active,
            tip=local_tip,
            thumb=float(read("sensor/liquid/thumb_ctrl")[0]),
            plunger=float(read("sensor/liquid/plunger")[0]),
            velocity=read("sensor/liquid/geom_velocity").reshape(len(IDENTITIES), 3),
        )

    def _advance(self, history, body, env, epoch, step):
        source, destination = self.orders[env]
        index = self.orders[env][history.completed]
        was_open = history.previous_open is not None and history.previous_open[index]
        history.previous_open = tuple(body["opened"])
        opened = body["opened"][index]
        tips = body["tip"]
        above_rim = tips[index, 2] - self.liquid.rims[index, 2]
        stroke = abs(body["plunger"])
        pressed = body["thumb"] > 0.70
        # Hold the aliquot while closing and returning the source and opening
        # the receiver. A stroke in transit would expel it outside the receiver.
        if history.sampled and not history.dispensed and history.phase != "dispense":
            if pressed and stroke - history.released_plunger > MIN_DOSE_STROKE:
                history.failed = True
                return
            history.released_plunger = min(history.released_plunger, stroke)
        if history.phase == "open":
            if opened and not was_open:
                history.phase = "prepress" if index == source else "dispense"
            return
        if history.phase in ("close", "return"):
            history.observe_seal(body, index)
            if not history.sealed(body, index):
                history.phase = "close"
            elif body["in_slot"][index] and body["steady"][index]:
                history.completed += 1
                history.phase = "open"
            else:
                history.phase = "return"
            return
        if not opened:
            if history.phase in ("prepress", "insert", "dispense"):
                history.phase = "open"
                return
            history.failed = True
            return
        if history.phase in ("insert", "draw"):
            plane = self.liquid.plane(env, index)
            submerged = self.liquid.submerged(index, tips[index], plane)
        if history.phase == "prepress":
            if above_rim > 0.0 and pressed and stroke > 0.002:
                history.phase = "insert"
        elif history.phase == "insert":
            if submerged and pressed and stroke > 0.002:
                history.phase = "draw"
                history.entry_plunger = stroke
                history.entry_step = step
            elif body["thumb"] < 0.60:
                history.phase = "prepress"
        elif history.phase == "draw":
            if not submerged:
                history.failed = True
            elif (
                body["thumb"] < 0.50
                and history.entry_plunger - stroke > MIN_DOSE_STROKE
                and step - history.entry_step >= 40
            ):
                history.phase = "exit"
                history.released_plunger = stroke
            return
        elif history.phase == "exit":
            if not pressed:
                history.released_plunger = min(history.released_plunger, stroke)
            if above_rim <= 0.008:
                return
            if pressed:
                history.failed = True
                return
            history.sampled = True
            history.dose_stroke = history.entry_plunger - history.released_plunger
        elif history.phase == "dispense":
            if not pressed:
                history.released_plunger = min(history.released_plunger, stroke)
                return
            dose = stroke - history.released_plunger
            if dose >= MIN_DOSE_STROKE and not self.liquid.inside(destination, tips[destination]):
                history.failed = True
                return
            if dose < max(MIN_DOSE_STROKE, history.dose_stroke - MIN_DOSE_STROKE):
                return
            history.dispensed = True
            history.phase = "dispense_exit"
            return
        elif history.phase == "dispense_exit":
            if above_rim <= 0.008:
                return
        else:
            raise RuntimeError(f"Unexpected B2 transfer phase {history.phase!r}")
        if history.phase in ("exit", "dispense_exit"):
            history.phase = "close"

    def _settled(self, observation):
        step = observation.metadata["physics_step"]
        valid = []
        for row, env in enumerate(observation.env_ids):
            epoch = observation.metadata["episode_ids"][env]
            history = self.history.get(env)
            if history is None or history.episode != epoch:
                history = self.history[env] = _History(epoch, step)
            body = self._measure(observation, row)
            if body is None:
                valid.append(False)
                continue
            surfaces = self.liquid.states[env]
            if step > history.step:
                for index in self.orders[env][: history.completed]:
                    history.observe_seal(body, index)
                if not history.failed and history.completed < len(self.orders[env]):
                    self._advance(history, body, env, epoch, step)
                history.step = step
            if env in self.views:
                filled = (
                    (history.sampled or history.phase == "exit")
                    and not history.dispensed
                    and not history.failed
                )
                self.views[env].update(surfaces.surfaces, np.eye(3), np.zeros(3), filled)
            valid.append(
                not history.failed
                and history.sampled
                and history.dispensed
                and history.completed == len(self.orders[env])
                and body["in_slot"].all()
                and body["steady"].all()
                and all(history.sealed(body, index) for index in self.orders[env])
            )
        return self.window.observe(observation, torch.tensor(valid))

    def _score(self, observation):
        result = []
        for env in observation.env_ids:
            history = self.history.get(env)
            valid = history is not None and history.episode == observation.metadata["episode_ids"][env]
            result.append(
                25 * history.sampled + 25 * history.dispensed + 20 * history.completed if valid else 0.0
            )
        return result

    @cached_property
    def check(self):
        return Check(
            name=self.task_name,
            initial_state="sample",
            process_check_score=10,
            step_check_score=90,
            step_check=lambda obs: StepCheckResult(points=self._score(obs)),
            process_nodes=(
                CheckNode("sample", score=0, transitions={FINISH: self._settled}),
                CheckNode(FINISH, score=10, progress=0.1, success=True),
            ),
        )
