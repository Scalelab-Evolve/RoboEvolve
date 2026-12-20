"""Transfer one cycled sample to a receiver and balance the preloaded rotor."""

import os
from dataclasses import dataclass, field
from functools import cached_property, partial
from math import ceil, cos, pi, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from plugin.randomizer import sample_valid
from roboevolve.engine.physics.meshplane import TubeLiquids, load_meshplane
from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset
from roboevolve.engine.renderer._isaaclab.tube_liquid import (
    AspirationVisuals,
    configure_pipette,
    configure_transmission,
    declare_sample_fill,
    liquid_fill_geometry,
)
from roboevolve.scene.actor.actors.articulation import (
    ArticulationActor,
    ArticulationCfg,
)
from roboevolve.scene.actor.actors.meshplane_fluid import attach_tube_liquids
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    ARM_JOINTS,
    DEFAULT_UPSTREAM,
    LAB_PHYSICS_DT,
    PIPETTE_REST,
    PIPETTE_WRIST_CAMERA,
    TIP_ROTATION,
    Tightening,
    axial_twist,
    configure_threaded_sample,
    declare_lab_workbench,
    make_pipette_wrist_camera,
    pipette_joints,
    planar_pose,
    plate_seat,
    sample_plate_pose,
    sample_prints,
    thread_offset,
    ur5e_pad_paths,
    with_label,
)

CYCLER_GUIDE = "thermal-cycler-controls.png"
CENTRIFUGE_GUIDE = "centrifuge-5430-controls.png"
DT = LAB_PHYSICS_DT
CYCLER_OPEN_LIMIT = 15.0
CYCLER_OPEN_TARGET = 1.75
MOUTH_Z = 0.042595
SOURCE_SURFACE = 0.024
DOSE_STROKE = 0.0015
SETTLING_TIME = 0.5
HOLE_COUNT = 30
INSERTION = 0.020
START_FORCE = 0.5
SPIN_SPEED = 2.0
LID = "j00_lid_hinge"
PRESSURE_KNOB = "j02_pressure_knob"
ROTOR = "j01_rotor_spin"
IDENTITY = (0.0, 0.0, 0.0, 1.0)
TUBE_ASSET = "autobio_centrifuge_tube_1p5ml"
RECEIVER_NUMBERS = range(5, 9)
TUBE_NAMES = tuple(f"sample_{n}" for n in range(1, RECEIVER_NUMBERS.stop))
CAP_NAMES = tuple(f"cap_{n}" for n in RECEIVER_NUMBERS)
BENCH_WIDTH = 1.720
CYCLER_BASE = (-0.645, -0.125, 0.824, *IDENTITY)
ROTOR_BASE = (0.650, -0.190, 0.824, 0.0, 0.0, 1.0, 0.0)
RACK_CENTER = (0.055, -0.315, 0.835)
RACK_JITTER = (0.080, 0.105)
MAX_YAW_DEG = 30.0
CAP_SEATS = tuple((x, y, 0.78545) for y in (-0.322, -0.382) for x in (0.270, 0.330))
PIPETTE_MOUNT = (
    -0.49,
    -0.545,
    0.824,
    0.0,
    0.0,
    sin(-145 * pi / 360),
    cos(-145 * pi / 360),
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
# Park the pipette 60° counterclockwise around its base to clear the cycler arm.
PIPETTE_PARK = (3.20 + pi / 3, -1.75, 1.83, -0.05, 1.57, 1.57)
TIP_OFFSET = (-0.153, 0.260, 0.0502256)


def _draw_station(rng):
    rack = sample_plate_pose(rng, RACK_CENTER, RACK_JITTER, MAX_YAW_DEG)
    cycler = planar_pose(
        (rng.uniform(-0.300, -0.215), rng.uniform(0.125, 0.225), 0.824),
        rng.uniform(-15, 15),
    )
    rotor = planar_pose(
        (rng.uniform(0.235, 0.350), rng.uniform(0.125, 0.235), 0.824),
        rng.uniform(-45, -15),
    )
    return rack, cycler, rotor


def _clear_station(poses):
    # Use the native housing projections, including their off-centre origins.
    # Reserve the swept upper arm as well as the base (radius 68 mm).
    rack, cycler, rotor = poses
    # Clockwise yaw moves the raised lever away from the left arm. Bound
    # the rear edge using the full detent and lid stroke, not just pickup.
    yaw = np.degrees(2 * np.arctan2(cycler[5], cycler[6]))
    if cycler[1] > 0.211 + 0.0055 * yaw:
        return False
    rack_rotation = Rotation.from_quat(rack[3:]).as_matrix()[:2, :2]
    rack_extent = abs(rack_rotation) @ (0.0985, 0.036)
    edges = []
    for pose, base, offset, half in (
        (cycler, CYCLER_BASE, (0.0, -0.060), (0.1655, 0.279)),
        (rotor, ROTOR_BASE, (0.0, 0.023), (0.170, 0.242)),
    ):
        rotation = Rotation.from_quat(pose[3:]).as_matrix()[:2, :2]
        center = pose[:2] + rotation @ offset
        local = (base[:2] - center) @ rotation
        if np.linalg.norm(np.maximum(abs(local) - half, 0.0)) < 0.233:
            return False
        extent = abs(rotation) @ half
        if np.max(abs(center - rack[:2]) - extent - rack_extent) < 0.025:
            return False
        edges.append(abs(center[0]) - extent[0])
    return sum(edges) >= 0.060


def balanced_slots(slots):
    """Allow integral hole spacing and reject a residual load on one side."""
    ordered = np.sort(slots)
    if len(ordered) < 4 or ordered[0] < 0 or len(set(ordered)) != len(ordered):
        return False
    gaps = np.diff(np.r_[ordered, ordered[0] + HOLE_COUNT])
    resultant = np.exp(1j * tau * ordered / HOLE_COUNT).mean()
    return bool(gaps.max() - gaps.min() <= 1 and abs(resultant) <= 0.02)


def _preload_slots(count, seed):
    total = count + 1
    complete = [(seed + round(i * HOLE_COUNT / total)) % HOLE_COUNT for i in range(total)]
    return tuple(complete[:-1])


def _pair(first, second, coefficient, dimension=3):
    return dict(
        first=first,
        second=second,
        condim=dimension,
        friction=(coefficient, 1.0, 0.008, 0.0005, 0.0005),
        solref=(0.002, 1.0),
        solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
    )


@dataclass
class _Transfer:
    cycle_end: int | None = None
    lid_opened_at: int | None = None
    removed: bool = False
    invalid: bool = False
    entry_press: float = 0.0
    loaded: bool = False
    tip_clear: bool = False
    dispensed: bool = False
    reference_stroke: float = 0.0
    motion: Tightening = field(default_factory=Tightening)
    ever_sealed: bool = False
    supported_slots: dict = field(default_factory=dict)
    sealed: bool = False
    balanced_elapsed: float = 0.0
    spin_elapsed: float = 0.0
    running: bool = False
    armed: bool = False
    press_ready: bool = False
    release_elapsed: float = 0.0
    event_count: int = 0.0

    def cycle(self, step, complete_at, locked, seated, lid_angle, outside, knob_loosened):
        if self.cycle_end is None:
            if not locked or not seated:
                self.invalid = True
            elif step >= complete_at and not self.invalid:
                self.cycle_end = complete_at
            return
        if self.removed or self.invalid:
            return
        lid_open = lid_angle > 0.80
        if lid_open and not knob_loosened:
            self.invalid = True
            return
        if self.lid_opened_at is None:
            if step - self.cycle_end > round(CYCLER_OPEN_LIMIT / DT):
                self.invalid = True
                return
            if lid_angle >= CYCLER_OPEN_TARGET:
                self.lid_opened_at = step
        if self.lid_opened_at is not None and lid_open and outside:
            self.removed = True

    def pipette(self, index, receiver, local_tip, stroke, on_rack, surfaces=None):
        if not self.removed or self.invalid or self.dispensed:
            return
        radial = np.linalg.norm(local_tip[:, :2], axis=1)
        z = local_tip[:, 2]
        inside = (radial < 0.00425) & (z > 0.007) & (z < MOUTH_Z)
        if not self.loaded:
            below = (
                z[:4] < SOURCE_SURFACE
                if surfaces is None
                else np.array(
                    [
                        tip @ normal < distance
                        for tip, (normal, distance) in zip(local_tip[:4], surfaces, strict=True)
                    ]
                )
            )
            submerged = inside[:4] & below
            if submerged.any() and stroke >= 0.002 and self.entry_press == 0.0:
                self.entry_press = stroke
            if not submerged.any():
                self.entry_press = 0.0
            elif self.entry_press - stroke >= DOSE_STROKE:
                self.invalid |= not bool(submerged[index])
                self.loaded = not self.invalid
                self.reference_stroke = stroke
            return
        self.reference_stroke = min(self.reference_stroke, stroke)
        self.tip_clear |= z[index] >= MOUTH_Z + 0.004
        if not self.tip_clear:
            return
        if not inside[receiver] or not on_rack:
            if stroke - self.reference_stroke >= DOSE_STROKE:
                self.invalid = True
            return
        # An increasing native stroke while the tip is in the receiver
        # expels the held aliquot. Use the released plunger as its origin.
        if stroke - self.reference_stroke >= max(
            DOSE_STROKE, self.entry_press - self.reference_stroke - 0.001
        ):
            self.loaded = False
            self.dispensed = True

    def cap(self, body, cap, thread):
        if not self.dispensed:
            return
        rotation = body[:3, :3].T @ cap[:3, :3]
        offset = body[:3, :3].T @ (cap[:3, 3] - body[:3, 3])
        gap = thread_offset(offset, rotation, 0.03955)
        if np.linalg.norm(gap) > 0.008 or rotation[2, 2] <= 0.99:
            self.motion.detach()
            self.sealed = False
            return
        self.motion.observe(axial_twist(rotation), gap[2], thread)
        aligned = np.linalg.norm(gap[:2]) < 0.0016 and abs(gap[2]) < 0.002
        self.sealed = bool(
            aligned
            and self.motion.secured()
            and self.motion.turn + self.motion.pending >= 0.15
            and (thread or self.sealed)
        )
        self.ever_sealed |= self.sealed

    @property
    def seal_turn(self):
        return -self.motion.turn

    def supported_slot(self, tube, slot, supported):
        if slot < 0 or self.supported_slots.get(tube) != slot:
            self.supported_slots.pop(tube, None)
        if slot >= 0 and supported:
            self.supported_slots[tube] = slot
        return self.supported_slots.get(tube, -1)

    def centrifuge(self, dt, balanced, locked, force, events, velocity):
        self.balanced_elapsed = self.balanced_elapsed + dt if balanced else 0.0
        ready = self.balanced_elapsed + 1e-8 >= SETTLING_TIME and locked and not self.invalid
        previous = self.running
        if force < 0.1:
            self.release_elapsed += dt
            if self.release_elapsed + 1e-8 >= 0.1:
                self.press_ready, self.armed = True, False
        else:
            self.release_elapsed = 0.0
        if force > START_FORCE and self.press_ready:
            self.press_ready = False
            self.armed = ready and abs(velocity) < 0.12
        self.armed &= ready
        if not ready:
            self.running = False
        elif events > self.event_count and self.armed:
            self.running, self.armed = True, False
        self.event_count = events
        self.spin_elapsed = self.spin_elapsed + dt if self.running and velocity >= SPIN_SPEED * 0.45 else 0.0
        return self.running != previous


class _CyclerDisplay:
    """Render the cycle clock on the original front panel mesh."""

    def __init__(self, cache):
        self.cache = cache
        self.last = {}

    @staticmethod
    def bind(body, stage):
        from pxr import Sdf, UsdGeom, UsdShade

        panel = UsdGeom.Mesh(body.GetChild("tn__bodyvisual0_mGB"))
        if not panel:
            raise ValueError("The thermal cycler asset has no front display mesh")
        uv = UsdGeom.PrimvarsAPI(panel).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
        )
        uv.Set([(0.0, 1.0), (0.0, 0.0), (1.0, 1.0), (1.0, 0.0)])
        path = body.GetParent().GetParent().GetPath().AppendChild("CycleDisplay")
        material = UsdShade.Material.Define(stage, path)
        surface = UsdShade.Shader.Define(stage, path.AppendChild("Surface"))
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set((0.02, 0.035, 0.03))
        texture = UsdShade.Shader.Define(stage, path.AppendChild("Texture"))
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset)
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        reader = UsdShade.Shader.Define(stage, path.AppendChild("UV"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.ConnectableAPI(), "rgb"
        )
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(panel.GetPrim()).Bind(material)

    def update(self, path, *, total, remaining, completed):
        from isaaclab.sim import get_current_stage
        from PIL import Image, ImageDraw, ImageFont
        from pxr import Sdf, UsdShade

        shown = (round(total, 1), max(0, ceil(remaining * 10 - 1e-8)), completed)
        if self.last.get(path) == shown:
            return
        self.cache.mkdir(parents=True, exist_ok=True)
        file = self.cache / ("_".join(map(str, shown)) + ".png")
        if not file.exists():
            image = Image.new("RGB", (640, 376), "#102d25")
            draw = ImageDraw.Draw(image)
            small = ImageFont.truetype("DejaVuSans-Bold.ttf", 39)
            big = ImageFont.truetype("DejaVuSans-Bold.ttf", 84 if completed else 112)
            draw.text(
                (320, 63),
                "THERMAL CYCLER" if completed else "TIME REMAINING",
                fill="#afe0c8",
                font=small,
                anchor="mm",
            )
            label = "COMPLETE" if completed else f"{shown[1] / 10:.1f} s"
            draw.text((320, 184), label, fill="#ecfff3", font=big, anchor="mm")
            draw.text(
                (320, 300),
                f"TOTAL  {shown[0]:.1f} s",
                fill="#afe0c8",
                font=small,
                anchor="mm",
            )
            image.save(file)
        texture = UsdShade.Shader(get_current_stage().GetPrimAtPath(f"{path}/CycleDisplay/Texture"))
        texture.GetInput("file").Set(Sdf.AssetPath(str(file)))
        self.last[path] = shown


def _make_pipette(task, handling_cfg):
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim import UsdFileCfg

    from roboevolve.scene.robot import BaseRobotCfg, ControlGroupCfg

    controls = (*PIPETTE_PARK, *PIPETTE_REST)
    joint_positions = dict(zip(PIPETTE_JOINTS, controls, strict=True))
    for finger, value in (
        ("ff", 0.80592188),
        ("mf", 0.87486328),
        ("rf", 0.80580566),
        ("lf", 0.8),
    ):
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
        sensor_cfgs={PIPETTE_WRIST_CAMERA: make_pipette_wrist_camera(TIP_OFFSET)}
        if task.include_sensors
        else {},
        control_groups=(ControlGroupCfg("left_arm", ARM_JOINTS, tool_frame="wrist_3_link"),),
        tcp2ee={"wrist_3_link": np.linalg.inv(tip).tolist()},
        metadata={
            "manipulation": {"left": {"base_link": "base", "ee_link": "wrist_3_link"}},
            "native_actuator_names": ["drive_" + channel for channel in PIPETTE_CHANNELS],
            "native_control_scale": [1.0] * len(PIPETTE_CHANNELS),
            "configure_prim": partial(
                configure_pipette,
                configure=handling_cfg.metadata["configure_prim"].func,
            ),
            "layout_bbox": ((-0.15, -0.15, 0.0), (0.15, 0.15, 0.70)),
        },
    )


class _NativeReadback:
    """Read actual contacts and plunger movement from the current native world."""

    def __init__(self, task, solver):
        import mujoco
        import warp as wp

        self.wp = wp
        self.ext = solver.extensions
        model = solver.mj_model
        self.data = solver.mjw_data
        prefix = self.ext.specs["cycler"]["prim_path"].rsplit("/", 1)[0] + "/"
        names = [model.geom(i).name.removeprefix(prefix) for i in range(model.ngeom)]
        device = wp.to_torch(self.data.qpos).device
        self.parts = torch.tensor(
            [[name.startswith((tube + "/", tube + ":")) for name in names] for tube in task.tubes],
            device=device,
        )
        self.surfaces = torch.tensor(
            [
                [name.startswith("centrifuge/Geometry/body/rotor/") for name in names],
                [name.startswith("cycler/") for name in names],
            ],
            device=device,
        )
        self.screw = [
            (
                model.geom(prefix + tube + ":bolt").id,
                model.geom(prefix + cap + ":nut").id,
            )
            for tube, cap in zip(TUBE_NAMES[4:], CAP_NAMES, strict=True)
        ]
        (joint,) = [
            model.joint(i) for i in range(model.njnt) if model.joint(i).name.endswith("_tool_pipette_button")
        ]
        assert joint.type[0] == mujoco.mjtJoint.mjJNT_SLIDE
        self.plunger = int(joint.qposadr[0])

    def sample(self):
        ext = self.ext
        as_tensor = self.wp.to_torch
        count = int(as_tensor(ext.contact_count)[0])
        if count > ext.contact_capacity:
            raise RuntimeError("C2 native contact buffer overflow")
        geom = as_tensor(ext.contact.geom)[:count].long()
        env = as_tensor(ext.contact.worldid)[:count].long()
        mask = (
            (env >= 0)
            & (env < ext.nworld)
            & (geom >= 0).all(-1)
            & (geom < self.parts.shape[1]).all(-1)
            & (as_tensor(ext.contact.efc_address)[:count, 0] >= 0)
            & (as_tensor(ext.contact.dist)[:count] <= 0.001)
        )
        env = env[mask]
        selected = as_tensor(ext.contact_valid)[env]
        a, b = geom[mask][selected].unbind(-1)
        env = env[selected]
        pa, pb = self.parts[:, a], self.parts[:, b]
        sa, sb = self.surfaces[:, a], self.surfaces[:, b]
        contact = (pa[None] & sb[:, None]) | (pb[None] & sa[:, None])
        counts = torch.zeros(
            (len(self.surfaces), len(self.parts), ext.nworld),
            device=a.device,
            dtype=torch.int32,
        )
        counts.scatter_add_(2, env.expand(*counts.shape[:2], -1), contact.to(torch.int32))
        threads = torch.zeros((len(self.screw), ext.nworld), device=a.device, dtype=torch.int32)
        for row, (bolt, nut) in zip(threads, self.screw, strict=True):
            hit = ((a == bolt) & (b == nut)) | ((a == nut) & (b == bolt))
            row.scatter_add_(0, env, hit.to(torch.int32))
        return (
            (counts > 0).permute(2, 0, 1).cpu().numpy(),
            (threads > 0).T.cpu().numpy(),
            as_tensor(self.data.qpos)[:, self.plunger].abs().cpu().numpy(),
        )


class _Rotor(ArticulationActor):
    """Drive the original rotor after a valid native START/STOP button event."""

    def reset(self, env_ids=None):
        super().reset(env_ids)
        task = self.cfg.metadata["task"]()
        ids = self._ids(env_ids)
        for env in ids:
            task.transfers[env] = _Transfer()
            if task.views:
                task.views[env].reset()
            task.started_at[env] = None
        self.set_target_qvel(0.0, ids, joint_names=ROTOR)

    def update(self, dt=0.0):
        super().update(dt)
        if dt <= 0.0:
            return
        task = self.cfg.metadata["task"]()
        for env, enabled in task.observe(self, dt):
            self.set_target_qvel(SPIN_SPEED if enabled else 0.0, (env,), joint_names=ROTOR)


@task("lab.C_transfer_cycler_to_centrifuge", category="laboratory")
class C_TransferCyclerToCentrifuge(BaseLabTask):
    resource_workspace_directory = "resources"
    """One timed cycler opening, one rack-to-rotor receiver, and a preloaded 5430."""

    policy_available_entity = (
        "robot/robot",
        "robot/cycler_arm",
        "robot/pipette_arm",
        "sensor/head_camera",
        "sensor/centrifuge_wrist_camera",
        "sensor/cycler_wrist_camera",
        "sensor/pipette_wrist_camera",
    )
    contact_substeps = 6


    def __init__(
        self,
        *,
        source_tube=None,
        destination_tube=None,
        preload_count=None,
        process_seconds=None,
        include_sensors=True,
        spawn_cameras=True,
        solver_options=None,
    ):
        super().__init__(
            observation_keys=LAB_OBSERVATION_KEYS,
            include_sensors=include_sensors,
            spawn_cameras=spawn_cameras,
        )
        for value, valid in (
            (source_tube, range(1, 5)),
            (destination_tube, RECEIVER_NUMBERS),
            (preload_count, (3, 4, 5)),
        ):
            if value is not None and (type(value) is not int or value not in valid):
                raise ValueError(f"Invalid C2 configuration {value!r}; expected one of {tuple(valid)}")
        if process_seconds is not None and not 0.1 <= process_seconds <= 30.0:
            raise ValueError("Thermal cycler processing time must be between 0.1 and 30 seconds")
        self.source_option = source_tube
        self.receiver_option = destination_tube
        self.count_option = preload_count
        self.fixed_processing_steps = None if process_seconds is None else ceil(process_seconds / DT)
        self.include_sensors = include_sensors and spawn_cameras
        self.solver_options = {
            "jacobian": "sparse",
            "noslip_iterations": 0,
            "nconmax": 16384,
            **(solver_options or {}),
        }

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.native = None
        if self.cameras_enabled:
            configure_transmission(cfg)

    def bind_observations(self, session, world):
        attach_tube_liquids(world, TUBE_NAMES[:4], self.fluids)
        super().bind_observations(session, world)

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.started_at[env] = None
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        self.cache = TemporaryDirectory(prefix="lab-cycler-transfer-")
        self.display = _CyclerDisplay(Path(self.cache.name) / "display") if self.include_sensors else None
        declare_lab_workbench(self, self.cache.name, fixtures=False, width=BENCH_WIDTH)
        self._robots()

    def resample_episode(self, rng, layout):
        source = (self.source_option or rng.randint(1, 4)) - 1
        receiver = (self.receiver_option or rng.choice(RECEIVER_NUMBERS)) - 1
        count = self.count_option or rng.randint(3, 5)
        rack_pose, cycler, rotor = sample_valid(rng, _draw_station, _clear_station)
        preloads = _preload_slots(count, rng.randrange(HOLE_COUNT))
        # Keep column zero free for the source. Shuffle the labels independently of the target.
        wells = [(col, row) for row in (0, 4) for col in (3, 7)]
        rng.shuffle(wells)
        steps = self.fixed_processing_steps
        if steps is None:
            steps = round(rng.randint(20, 50) / (10 * DT))
        prints = sample_prints(
            self,
            rng,
            [(name, "" if i < 4 else CAP_NAMES[i - 4], 1.5, i + 1) for i, name in enumerate(TUBE_NAMES)],
        )
        return source, receiver, preloads, rack_pose, cycler, rotor, tuple(wells), steps, prints

    def build_station(self):
        (
            self.source,
            self.receiver,
            self.preloads,
            rack_pose,
            self.cycler_pose,
            self.centrifuge_pose,
            self.receiver_wells,
            _,
            prints,
        ) = self.episodes[0]
        self.prints, self.sample_visuals = prints
        self.tubes = (
            *TUBE_NAMES,
            *(f"loaded_{i + 1}" for i in range(len(self.preloads))),
        )
        self.transfers = [_Transfer() for _ in self.episodes]
        self.processing_steps = tuple(ep[7] for ep in self.episodes)
        self.started_at = [None] * len(self.episodes)
        self._cycler()
        self._rotor()
        self._samples(rack_pose)
        self.cfg.observation_keys.extend(
            (
                *(f"actor/{name}/pose/env" for name in (*self.tubes, *CAP_NAMES)),
                "actor/cycler/qpos",
                "actor/cycler/point/functional/env",
                "actor/centrifuge/qpos",
                "actor/centrifuge/point/functional/env",
                "robot/pipette_arm/link/wrist_3_link/pose",
            )
        )
        if self.include_sensors:
            self._camera()

    def _robots(self):
        mounts = {
            "robot": (ROTOR_BASE, "centrifuge_wrist_camera"),
            "cycler_arm": (CYCLER_BASE, "cycler_wrist_camera"),
        }
        for name, (pose, camera) in mounts.items():
            cfg = self.arm_config(name, pose, cache_dir=self.cache.name, wrist_camera=camera)
            self.create_robot(cfg)
        self.create_robot(_make_pipette(self, cfg))
        self.pads = [
            path
            for name in mounts
            for side in ur5e_pad_paths(self.asset_resources.assets_root, name).values()
            for path in side
        ]

    def _camera(self):
        self.add_camera(
            "head_camera",
            eye=(0.0, -1.86, 1.92),
            target=(0.0, -0.02, 1.03),
            fovy=48.0,
            width=640,
            height=480,
            data_types=("rgb",),
        )
        self.add_camera(
            "rack_view",
            eye=(0.0, -0.42, 0.21),
            target=(0.0, 0.0, 0.025),
            parent="rack",
            fovy=42.0,
            width=640,
            height=480,
            data_types=("rgb",),
        )
        self.cfg.observation_keys.append("sensor/*/rgb")

    def _cycler(self):
        from pxr import Usd, UsdGeom

        info = self.asset_resources.describe_actor("articulation", "autobio_thermal_cycler/1p5ml_4well")
        meta = info.metadata
        wells = meta["microtube_wells"]
        stage = Usd.Stage.Open(str(info.path / "object.usd"))
        frame = stage.GetPrimAtPath(meta["source_prim_path"] + "/" + wells["frame"])
        local = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(frame)).T
        local_seats = np.c_[wells["seat_positions"], np.ones(4)]
        self.cycler_rotation = Rotation.from_quat(self.cycler_pose[3:]).as_matrix()
        self.cycler_seats = (local_seats @ local.T)[:, :3] @ self.cycler_rotation.T + self.cycler_pose[:3]
        self.cycler_rim = float(self.cycler_seats[0, 2] + wells["depth"])
        (lock,) = meta["mechanisms"]["locks"]
        self.knob_loose = float(meta["articulation"]["default_qpos"][PRESSURE_KNOB])
        initial = {
            LID: lock["closed_position"],
            "j01_lid_lever": 0.00001,
            PRESSURE_KNOB: self.knob_loose + pi / 2,
        }
        self._instrument(
            "cycler",
            info,
            self.cycler_pose,
            meta["mechanisms"],
            initial,
            points=meta["points"],
        )

    def _rotor(self):
        info = self.asset_resources.describe_actor("articulation", "autobio_centrifuge_5430/0")
        meta = info.metadata
        points = meta["points"]["functional"]
        self.slot_frames = torch.tensor([point["matrix"] for point in points[1:]])
        native = Pose(self.centrifuge_pose, device="cpu").to_transformation_matrix()[0]
        rotor_frame = native.double() @ info.body_frames["rotor"]
        self.initial_slots = (rotor_frame @ self.slot_frames.double()).numpy()
        normal = torch.nn.functional.normalize(torch.tensor((0.00602, -0.88055, 0.47396)), dim=0)
        right = torch.nn.functional.normalize(
            torch.linalg.cross(torch.tensor((0.0, 0.0, 1.0)), normal), dim=0
        )
        start = torch.eye(4)
        start[:3, :3] = torch.stack((right, torch.linalg.cross(normal, right), normal), dim=1)
        # START/STOP projected onto the front panel in the body frame.
        start[:3, 3] = torch.tensor((0.096059, -0.198347, 0.177189))
        start = start.tolist()
        mechanisms = {
            **meta["mechanisms"],
            "buttons": [
                dict(
                    link="body",
                    name="START_STOP",
                    matrix=start,
                    radius=0.010,
                    threshold=START_FORCE,
                    repeat_s=0.20,
                )
            ],
        }
        initial = {LID: info.joint("lid_hinge")["limits"][1] - 0.00001, ROTOR: 0.0}
        functional = {"functional": [*points, dict(base="body", name="START_STOP", matrix=start)]}
        self._instrument(
            "centrifuge",
            info,
            self.centrifuge_pose,
            mechanisms,
            initial,
            points=functional,
            rotor=True,
        )

    def _instrument(self, name, info, pose, mechanisms, initial, *, points, rotor=False):
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg as NativeCfg
        from isaaclab.sim import UsdFileCfg
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        def configure(prim, stage):
            configure_asset(prim, stage, mechanisms=mechanisms, initial_qpos=initial)
            body = stage.GetPrimAtPath(prim.GetPath().AppendPath("Geometry/body"))
            if name == "cycler" and self.display is not None:
                self.display.bind(body, stage)
            mount = UsdPhysics.FixedJoint(body.GetChild("FixedJoint"))
            if not mount:
                raise ValueError(f"Expected a world mounting joint for {name}")
            # Newton's CPU warmup uses the world joint anchor before the
            # runtime writes moving-root poses. Mount both instruments there.
            transform = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            anchor = Gf.Transform(transform)
            rotation = anchor.GetRotation().GetQuat()
            mount.GetLocalPos0Attr().Set(Gf.Vec3f(*anchor.GetTranslation()))
            mount.GetLocalRot0Attr().Set(Gf.Quatf(rotation.GetReal(), Gf.Vec3f(*rotation.GetImaginary())))
            if rotor:
                joint = stage.GetPrimAtPath(prim.GetPath().AppendPath("Geometry/body/rotor/j01_rotor_spin"))
                drive = UsdPhysics.DriveAPI.Apply(joint, "angular")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(0.0)
                drive.CreateDampingAttr(0.15 * pi / 180)
                drive.CreateMaxForceAttr(0.6)
                drive.CreateTargetVelocityAttr(0.0)

        model = info.path / "object.usd"
        actuator = (
            {
                "rotor": ImplicitActuatorCfg(
                    joint_names_expr=[ROTOR],
                    stiffness=0.0,
                    damping=0.15,
                    effort_limit_sim=0.6,
                )
            }
            if rotor
            else {}
        )
        native = NativeCfg(
            prim_path="{ENV_REGEX_NS}/" + name,
            spawn=UsdFileCfg(usd_path=str(model), fix_root_link=True),
            init_state=NativeCfg.InitialStateCfg(joint_pos=initial),
            actuators=actuator,
        )
        metadata = {"source_prim_path": info.metadata["source_prim_path"]}
        if rotor:
            metadata["task"] = lambda: self
        kwargs = {"actor_type": _Rotor} if rotor else {}
        self.create_actor(
            ArticulationCfg(
                name=name,
                prim_path=native.prim_path,
                pose=Pose(pose, device="cpu"),
                frame="env",
                asset_path=model,
                native_cfg=native,
                points=points,
                fix_root_link=True,
                initial_qpos=initial,
                metadata=metadata,
                configure_prim=configure,
                **kwargs,
            )
        )

    def _samples(self, rack_pose):
        from pxr import UsdPhysics

        self.receiver_seats = np.array([plate_seat(rack_pose, col, row) for col, row in self.receiver_wells])
        self.sample_plate("rack", rack_pose)
        native = load_meshplane(os.environ.get("ROBOEVOLVE_LAB_UPSTREAM", DEFAULT_UPSTREAM))
        with np.load(self.asset_resources.assets_root / "scene/laboratory/liquid_interior_1p5ml.npz") as data:
            cavity = native.Mesh(data["vertices"], data["faces"], data["boundary"])
        plane = native.MeshPlane(cavity)
        plane.set_plane_normal(0.0, 0.0, 1.0)
        volume, _ = plane.calculate_volume(SOURCE_SURFACE)
        self.initial_fill = liquid_fill_geometry(native, cavity, volume)
        self.fluids = [TubeLiquids(native, [cavity] * 4, [volume] * 4) for _ in self.episodes]
        self.views = (
            [
                AspirationVisuals(self.env_builder.world, env, dict(enumerate(TUBE_NAMES[:4])))
                for env in range(len(self.episodes))
            ]
            if self.cameras_enabled
            else []
        )
        body = self.asset_resources.describe_actor("rigid", f"{TUBE_ASSET}_body/0")
        cap = self.asset_resources.describe_actor("rigid", f"{TUBE_ASSET}_cap/0")
        for i, (name, position) in enumerate(
            zip(TUBE_NAMES, (*self.cycler_seats, *self.receiver_seats), strict=True)
        ):
            pairs = {}
            if i >= 4:
                cap_name = CAP_NAMES[i - 4]
                pairs[name] = [
                    _pair(
                        {"actor": other, "geom": "nut"},
                        {"actor": name, "geom": geom},
                        coefficient,
                    )
                    for other in CAP_NAMES
                    for geom, coefficient in (("bolt", 1.0), ("body_cyl", 0.25))
                ]
                pairs[name].extend(
                    _pair({"path": pad}, {"actor": actor, "geom": geom}, 1.0, 4)
                    for pad in self.pads
                    for actor, geom in ((name, "body_cyl"), (cap_name, "cap_cyl"))
                )
            self._tube(body, name, (*position, *IDENTITY), pairs)
        for name, position in zip(CAP_NAMES, CAP_SEATS, strict=True):
            self._tube(cap, name, (*position, *IDENTITY), None)
        stock = self.asset_resources.describe_actor("rigid", f"{TUBE_ASSET}/0")

        def configure_preload(prim, stage):
            configure_asset(prim, stage, mechanisms={})
            mass = float(body.metadata["mass"]) + float(cap.metadata["mass"])
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)

        for name, slot in zip(self.tubes[len(TUBE_NAMES) :], self.preloads, strict=True):
            seat = self.initial_slots[slot].copy()
            seat[:3, 3] -= INSERTION * seat[:3, 2]
            self.create_actor(
                name,
                actor_type="rigid",
                ref_or_path=stock.path / "object.usd",
                source_prim_path=stock.metadata["source_prim_path"],
                pose=Pose.from_matrix(torch.tensor(seat, dtype=torch.float32)),
                frame="env",
                configure_prim=configure_preload,
            )

    def _tube(self, info, name, pose, pairs):
        def configure(prim, stage):
            configure_threaded_sample(
                prim,
                stage,
                mechanisms=info.metadata["mechanisms"],
                contact_substeps=self.contact_substeps,
                contact_pairs=pairs,
                markers=(),
            )
            if name in TUBE_NAMES[:4]:
                declare_sample_fill(prim, self.initial_fill)

        self.create_actor(
            name,
            actor_type="rigid",
            ref_or_path=info.path / "object.usd",
            source_prim_path=info.metadata["source_prim_path"],
            pose=pose,
            frame="env",
            configure_prim=with_label(self.sample_visuals[name], configure),
        )

    def observe(self, rotor, dt):
        world = self.env_builder.world
        solver = world.engine.physics.sim.physics_manager._solver
        if self.native is None or self.native.ext is not solver.extensions:
            self.native = _NativeReadback(self, solver)
        contacts, threads, strokes = self.native.sample()
        actors = world.actor_manager
        tubes = torch.stack(
            [actors.get(name).get_poses(frame="env").to_transformation_matrix() for name in self.tubes],
            dim=1,
        )
        caps = torch.stack(
            [actors.get(name).get_poses(frame="env").to_transformation_matrix() for name in CAP_NAMES],
            dim=1,
        )
        cycler = actors.get("cycler")
        wrist = Pose(world.robot_manager.read_observation("pipette_arm/link/wrist_3_link/pose"))
        tip = wrist.p + (wrist.R @ tubes.new_tensor(TIP_OFFSET)[..., None]).squeeze(-1)
        tips = (tubes[..., :3, :3].transpose(-1, -2) @ (tip[:, None] - tubes[..., :3, 3])[..., None]).squeeze(
            -1
        )

        frames = rotor.get_link_poses("rotor", frame="env").to_transformation_matrix()[
            :, None
        ] @ self.slot_frames.to(tubes)
        axes = frames[..., :3, 2]
        offset = tubes[..., :3, 3][:, :, None] - frames[:, None, :, :3, 3]
        depth = -(offset * axes[:, None]).sum(-1)
        radial = (offset + depth[..., None] * axes[:, None]).norm(dim=-1)
        up = tubes[..., :3, 2]
        alignment = (up[:, :, None] * axes[:, None]).sum(-1)
        fit = (radial < 0.0045) & (depth >= 0.017) & (depth <= 0.039) & (alignment > 0.93)
        hole = radial.masked_fill(~fit, torch.inf).argmin(-1)
        slots = torch.where(fit.any(-1), hole, -1).cpu().numpy()

        body = tubes.cpu().numpy()
        cap = caps.cpu().numpy()
        local_tips = tips.cpu().numpy()
        selected_position = body[:, self.source, :3, 3]
        selected_up = body[:, self.source, :3, 2]
        points = body[:, :4, :3, 3]
        seated = (
            (np.linalg.norm(points[:, :, :2] - self.cycler_seats[:, :2], axis=-1) < 0.004)
            & (abs(points[:, :, 2] - self.cycler_seats[:, 2]) < 0.003)
            & (body[:, :4, 2, 2] > 0.985)
        )
        bottom = selected_position[:, 2] + np.minimum(0.0, MOUTH_Z * selected_up[:, 2])
        bottom -= 0.00535 * np.sqrt(np.maximum(0.0, 1.0 - selected_up[:, 2] ** 2))
        relative = (selected_position - self.cycler_pose[:3]) @ self.cycler_rotation
        outside = (
            (bottom > self.cycler_rim + 0.021) | (abs(relative[:, 0]) > 0.183) | (abs(relative[:, 1]) > 0.223)
        ) & ~contacts[:, 1, self.source]

        q = rotor.get_qpos().cpu().numpy()
        v = rotor.get_qvel().cpu().numpy()
        hinge, spin = (rotor.joint_names.index(name) for name in (LID, ROTOR))
        cycler_joints = cycler.get_qpos().cpu().numpy()
        lid_angle = cycler_joints[:, cycler.joint_names.index(LID)]
        knob_angle = cycler_joints[:, cycler.joint_names.index(PRESSURE_KNOB)]
        loosened = abs(knob_angle - self.knob_loose) <= pi / 12
        locks = self.native.ext.tensors("cycler")["locks"][:, 0].bool().cpu().numpy()
        instrument = self.native.ext.tensors("centrifuge")
        rotor_lock = instrument["locks"][:, 0].bool().cpu().numpy() & (abs(q[:, hinge]) < 0.015)
        forces = instrument["button_force"][:, 0].cpu().numpy()
        events = instrument["button_events"][:, 0].cpu().numpy()
        step = world._physics_step_count
        for env, state in enumerate(self.transfers):
            fluid = self.fluids[env]
            if self.started_at[env] is None:
                if lid_angle[env] > 0.05:
                    state.invalid = True
                if locks[env] and seated[env].all():
                    self.started_at[env] = step
            begin = self.started_at[env]
            duration = self.processing_steps[env]
            if begin is not None:
                state.cycle(
                    step,
                    begin + duration,
                    locks[env] and abs(lid_angle[env]) < 0.02,
                    seated[env].all(),
                    lid_angle[env],
                    outside[env],
                    loosened[env],
                )
            if self.display is not None:
                path = self.native.ext.specs["cycler"]["world_paths"][env]
                elapsed = 0 if begin is None else step - begin
                self.display.update(
                    path,
                    total=duration * DT,
                    remaining=(duration - elapsed) * DT,
                    completed=state.cycle_end is not None,
                )
            receiver = self.receiver
            delta = body[env, receiver, :3, 3] - self.receiver_seats[receiver - 4]
            rack = (
                np.linalg.norm(delta[:2]) < 0.003
                and abs(delta[2]) < 0.003
                and body[env, receiver, 2, 2] > 0.98
            )
            if outside[env] or state.loaded:
                state.pipette(
                    self.source,
                    receiver,
                    local_tips[env],
                    float(strokes[env]),
                    rack,
                    [fluid.plane(i) for i in range(4)],
                )
            if self.views:
                self.views[env].update(
                    fluid.surfaces,
                    np.eye(3),
                    np.zeros(3),
                    state.loaded and not state.invalid,
                )
            state.cap(body[env, receiver], cap[env, receiver - 4], threads[env, receiver - 4])

            load = [
                state.supported_slot(i, int(slots[env, i]), contacts[env, 0, i])
                for i in (receiver, *range(len(TUBE_NAMES), slots.shape[1]))
            ]
            protected = seated[env, np.arange(4) != self.source].all()
            valid = state.sealed and protected and load[1:] == list(self.preloads) and balanced_slots(load)
            changed = state.centrifuge(
                dt,
                valid,
                rotor_lock[env],
                float(forces[env]),
                int(events[env]),
                float(v[env, spin]),
            )
            if changed:
                yield env, state.running

    def resource(self, env_id):
        return [CYCLER_GUIDE, CENTRIFUGE_GUIDE]

    def instruction(self, env_id: int) -> str:
        return (
            f"Wait for COMPLETE on the thermal cycler. Within {CYCLER_OPEN_LIMIT:g} seconds of completion, "
            "loosen the pressure knob by a quarter turn, release the lever and open the lid fully. "
            f"Remove tube {self.source + 1} completely, leaving the other three tubes in the cycler. "
            f"Use the installed pipette to take one sample from tube {self.source + 1}. "
            f"Dispense only into tube {self.receiver + 1} while it is in the bench rack. "
            f"Screw the cap labeled {self.receiver + 1} securely onto that receiver. "
            "Load only the sealed receiver into a vacant centrifuge hole that balances the tubes evenly "
            "around the ring. Leave the existing tubes in their own holes. Close and lock the lid, "
            "then press START/STOP and leave the rotor turning steadily. "
            f"The panel guides are at resources/{CYCLER_GUIDE} and resources/{CENTRIFUGE_GUIDE}."
        )

    def _score(self, observation):
        scores = []
        for env in observation.env_ids:
            state = self.transfers[env]
            balanced = state.balanced_elapsed + 1e-8 >= SETTLING_TIME
            scores.append(20 * state.removed + 30 * state.dispensed + 20 * state.ever_sealed + 20 * balanced)
        return scores

    def _finished(self, observation):
        return [
            self.transfers[env].spin_elapsed + 1e-8 >= SETTLING_TIME and not self.transfers[env].invalid
            for env in observation.env_ids
        ]

    @cached_property
    def check(self):
        return Check(
            name=self.task_name,
            initial_state="transfer",
            process_check_score=10,
            step_check_score=90,
            step_check=lambda obs: StepCheckResult(points=self._score(obs)),
            process_nodes=(
                CheckNode("transfer", score=0, transitions={FINISH: self._finished}),
                CheckNode(FINISH, score=10, progress=0.10, success=True),
            ),
        )
