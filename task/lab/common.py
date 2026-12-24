"""Shared laboratory scene, contact measurements, and robot motion."""

import os
import re
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache, partial
from hashlib import sha256
from itertools import combinations, product
from math import atan2, ceil, cos, pi, radians, sin, tau
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from plugin.randomizer import jitter_xy
from roboevolve.configs.task_runtime import task_runtime_world
from roboevolve.interface import VisualPrim
from roboevolve.scene.actor import configure_body
from roboevolve.utils.pose import Pose

_LAB_RUNTIME = task_runtime_world("lab.A_pick_designated_tube")
LAB_PHYSICS_DT = _LAB_RUNTIME["sim"]["dt"]
LAB_DECIMATION = _LAB_RUNTIME["decimation"]
LAB_CONTROL_DT = LAB_PHYSICS_DT * LAB_DECIMATION

LAB_ROOM = Path("scene/laboratory/laboratory.usda")
LAB_DESK = "desk/3FO4AYGVYYEB"
BENCH_HEIGHT = 0.824
# A1 and B1 share a U-shaped region in front of their fixed arm base.
BASE_XY = (0.0, 0.100)
OUTER_X, OUTER_DEPTH = 0.500, 0.430
INNER_X, INNER_DEPTH = 0.320, 0.310
RACK_YAW_DEG = 30.0
INSTRUMENT_YAW_DEG = 15.0
CYCLER_X = (-0.110, 0.080)
MIXER_X = (-0.120, 0.080)
INSTRUMENT_Y = (-0.015, 0.115)


def planar_pose(center, yaw):
    return (*center[:3], *Rotation.from_euler("z", yaw, degrees=True).as_quat().tolist())


def sample_plate_pose(rng, center, jitter, max_yaw):
    position = jitter_xy(rng, center, x=jitter[0], y=jitter[1])
    return planar_pose(position, rng.uniform(-max_yaw, max_yaw))


def plate_seat(pose, column, row=0):
    """Bench-supported tube bottom at a zero-based native 60-well plate index."""
    local = (-0.0873 + column * 0.0162, 0.0244 - row * 0.0132, -0.011)
    return np.asarray(pose[:3]) + Rotation.from_quat(pose[3:]).apply(local)


def sample_rack_center(rng):
    bx, by = BASE_XY
    return jitter_xy(
        rng,
        (bx, by - OUTER_DEPTH / 2, BENCH_HEIGHT + 0.030),
        x=OUTER_X,
        y=OUTER_DEPTH / 2,
        accept=lambda p: abs(p[0] - bx) >= INNER_X or p[1] <= by - INNER_DEPTH,
    )


def instrument_max_y(yaw, *, cycler):
    # At positive yaw the raised handle sweeps away from the fixed arm.
    # The mixer has no moving lid and retains its full Y interval.
    return INSTRUMENT_Y[1] - (0.008 * max(0.0, yaw - 8.0) if cycler else 0.0)


def sample_instrument(rng, *, cycler):
    yaw = rng.uniform(-INSTRUMENT_YAW_DEG, INSTRUMENT_YAW_DEG)
    x = rng.uniform(*(CYCLER_X if cycler else MIXER_X))
    y = rng.uniform(INSTRUMENT_Y[0], instrument_max_y(yaw, cycler=cycler))
    return planar_pose((x, y, BENCH_HEIGHT), yaw)


def stationary_colliders(prim, stage):
    """Keep the original geometry while removing a fixed prop's rigid-body state."""
    from pxr import UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims

    for body in schema_prims(prim, UsdPhysics.RigidBodyAPI):
        body.RemoveAPI(UsdPhysics.RigidBodyAPI)


def row_at(values, index):
    return values[torch.arange(len(values), device=values.device), index.to(values.device)]


class SettlingWindow:
    def __init__(self, cfg, seconds=0.5):
        self.seconds = seconds
        self.steps = ceil(seconds / getattr(cfg, "control_dt", LAB_CONTROL_DT))
        self.samples = {}

    def clear(self, env_ids):
        for env_id in env_ids:
            self.samples.pop(env_id, None)

    def observe(self, observation, valid):
        revision = observation.metadata.get("revision")
        period = observation.metadata.get("control_dt")
        steps = ceil(self.seconds / period) if period else self.steps
        episodes = observation.metadata["episode_ids"]
        ready = []
        for env_id, matches in zip(observation.env_ids, valid.tolist(), strict=True):
            if not matches:
                self.samples.pop(env_id, None)
                ready.append(False)
                continue
            episode = episodes[env_id]
            prior_episode, previous, intervals = self.samples.get(env_id, (None, None, 0))
            if prior_episode != episode:
                intervals = 0
            elif revision is None or revision != previous:
                intervals += 1
            self.samples[env_id] = (episode, revision, intervals)
            ready.append(intervals >= steps)
        return ready


def ur5e_pad_paths(resources, robot="robot"):
    """Return the two collision shapes on each UR5e gripper pad."""
    from pxr import UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims

    resource = "autobio-ur5e-2f85"
    asset = resources.assets_root / "embodiments" / resource / f"{resource}.usdc"
    stage = resources.source_stage(asset)
    root = stage.GetDefaultPrim().GetPath()
    pads = {"left": [], "right": []}
    for prim in schema_prims(stage.GetPseudoRoot(), UsdPhysics.CollisionAPI):
        for side, paths in pads.items():
            if any(f"2f85{side}_pad{i}_" in prim.GetName() for i in (1, 2)):
                paths.append(f"{robot}/{prim.GetPath().MakeRelativePath(root)}")
    if any(len(paths) != 2 for paths in pads.values()):
        raise ValueError(f"Expected two 2F85 collision shapes per pad: {pads}")
    return {side: tuple(sorted(paths)) for side, paths in pads.items()}


def _wrapper_pose(node):
    pos = [float(v) for v in node.get("pos", "0 0 0").split()]
    w, x, y, z = (float(v) for v in node.get("quat", "1 0 0 0").split())
    return (*pos, x, y, z, w)


def thread_contacts(groups, substeps=1):
    """Use stiff flank contact without locking the screw or changing pad contacts."""
    if not groups:
        return groups

    def tune(pair):
        surfaces = {pair[key].get("geom") for key in ("first", "second")}
        if "nut" not in surfaces:
            return pair
        friction = list(pair["friction"])
        minimum = 0.45 if "bolt" in surfaces else 0.25
        friction[:2] = [max(minimum, value) for value in friction[:2]]
        return dict(
            pair, friction=friction, solref=(0.004 / substeps, 1.0), solimp=(0.97, 0.995, 0.00012, 0.5, 2.0)
        )

    return {key: [tune(pair) for pair in pairs] for key, pairs in groups.items()}


def configure_threaded_sample(
    prim,
    stage,
    *,
    mechanisms,
    contact_pairs,
    markers,
    liquid_mesh=None,
    liquid_assets_root=None,
    contact_substeps=1,
):
    from pxr import Gf, UsdGeom

    from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset

    configure_asset(
        prim, stage, mechanisms=mechanisms, contact_pairs=thread_contacts(contact_pairs, contact_substeps)
    )
    label = UsdGeom.Xform.Define(stage, prim.GetPath().AppendChild("sample_id"))

    def author(node, path):
        if node.tag == "frame":
            shape = UsdGeom.Xform.Define(stage, path)
            for i, child in enumerate(node):
                author(child, path.AppendChild(f"stroke_{i}"))
        else:
            size = tuple(map(float, node.attrib["size"].split()))
            if node.attrib["type"] == "box":
                shape = UsdGeom.Cube.Define(stage, path)
                shape.CreateSizeAttr(2.0)
            else:
                shape = UsdGeom.Cylinder.Define(stage, path)
                shape.CreateRadiusAttr(size[0])
                shape.CreateHeightAttr(2 * size[1])
            color = tuple(map(float, node.attrib["rgba"].split()))
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color[:3])])
        x, y, z, qx, qy, qz, qw = _wrapper_pose(node)
        shape.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        shape.AddOrientOp().Set(Gf.Quatf(qw, Gf.Vec3f(qx, qy, qz)))
        if node.get("type") == "box":
            shape.AddScaleOp().Set(Gf.Vec3f(*size))

    for i, marker in enumerate(markers):
        author(ET.fromstring(marker), label.GetPath().AppendChild(f"marker_{i}"))
    if liquid_mesh is not None:
        from roboevolve.engine.renderer._isaaclab.tube_liquid import declare_liquid_fill

        declare_liquid_fill(prim, stage, liquid_mesh, liquid_assets_root)


# Native centrifuge_10slot-15ml and -50ml sites, in millimetres. Both
# lattices belong to the same rack. The exported functional marks only cover 50 mL.
WELLS_MM = {
    15: tuple(product(range(-90, 91, 36), (36, 0, -36))),
    50: tuple(product(range(-72, 73, 36), (18, -18))),
}


def spaced_wells(wells):
    # Leave one pitch between labels, and two along the open fingers
    # when their sweep overlaps the adjacent row.
    for (x, y), (u, v) in combinations(wells, 2):
        if abs(x - u) < 36 or (abs(x - u) < 72 and abs(y - v) < 36):
            return False
    return True


UPRIGHT_COSINE = cos(radians(10))


def tube_still(velocity):
    """Free-joint speeds below 25 mm/s and 0.35 rad/s."""
    return (velocity[..., :3].norm(dim=-1) < 0.025) & (velocity[..., 3:].norm(dim=-1) < 0.35)


@dataclass(frozen=True)
class RackTubeState:
    roots: torch.Tensor
    up: torch.Tensor
    still: torch.Tensor

    @classmethod
    def read(cls, obs, names, rack_name, velocity_key):
        poses = torch.stack([obs.read(f"actor/{name}/pose") for name in names], dim=1)
        rack = Pose(obs.read(f"actor/{rack_name}/pose").to(poses))
        rotation = Pose(poses.flatten(0, 1)).R.reshape(len(poses), len(names), 3, 3)
        inverse = rack.R.transpose(-1, -2)
        roots = (inverse[:, None] @ (poses[..., :3] - rack.p[:, None]).unsqueeze(-1)).squeeze(-1)
        up = (inverse[:, None] @ rotation)[..., 2]
        speeds = obs.read(velocity_key).to(poses).reshape(len(poses), len(names), 6)
        return cls(roots, up, tube_still(speeds))


@dataclass(frozen=True)
class ThreadMotion:
    episode: int
    step: int
    retained: bool
    engaged: bool
    yaw: float
    axial: float
    turn: float = 0.0
    advance: float = 0.0
    pending: float = 0.0
    anchored: bool = False
    peak: float = 0.0
    seated: bool = False
    best: float = 0.0


def thread_offset(origin, rotation, nut_height):
    """Measure misalignment at the threads, relative to the nominal seated cap."""
    return origin + nut_height * (rotation[:, 2] - np.array([0.0, 0.0, 1.0]))


def axial_twist(rotation):
    return atan2(rotation[1, 0] - rotation[0, 1], rotation[0, 0] + rotation[1, 1])


@dataclass
class Tightening:
    """Confirmed rotation and matching axial travel within one engagement."""

    pitch: float = 0.003
    start_gap: float | None = None
    last_yaw: float | None = None
    pending: float = 0.0
    turn: float = 0.0
    peak: float = 0.0
    tightest: float = 0.0
    best: float = 0.0
    last_gap: float | None = None
    engaged: bool = False

    def detach(self):
        self.start_gap = self.last_yaw = self.last_gap = None
        self.pending = self.turn = self.peak = self.tightest = 0.0
        self.engaged = False

    def observe(self, yaw, gap, contact):
        if self.last_yaw is not None:
            self.pending += (self.last_yaw - yaw + pi) % tau - pi
        if self.last_gap is not None and not (self.engaged and contact):
            if abs(self.pending) >= pi or abs(gap - self.last_gap) >= self.pitch / 2:
                self.detach()
        self.last_yaw, self.engaged = yaw, contact
        if not contact:
            return
        if self.start_gap is None:
            self.start_gap = gap
        else:
            self.turn += self.pending
            travel = (self.start_gap - gap) * tau / self.pitch
            self.peak = max(self.peak, min(self.turn, travel))
            self.best = max(self.best, self.peak)
            self.tightest = max(self.tightest, self.turn)
        self.last_gap, self.pending = gap, 0.0

    def secured(self, minimum=0.45):
        return self.peak >= minimum and self.turn + self.pending > 0 and self.loosened <= pi / 2 + 1e-6

    @property
    def loosened(self):
        return self.tightest - (self.turn + self.pending)


@dataclass(frozen=True)
class TubeCapState:
    tube: Pose
    cap: Pose
    relative: torch.Tensor
    offset: torch.Tensor
    engaged: torch.Tensor
    steady: torch.Tensor

    @property
    def upright(self):
        return (self.tube.R[:, 2, 2] > UPRIGHT_COSINE) & (self.cap.R[:, 2, 2] > UPRIGHT_COSINE)

    @classmethod
    def read(cls, observation, tube_name, cap_name, contacts, column, velocities):
        tube = Pose(observation.read(f"actor/{tube_name}/pose"))
        cap = Pose(observation.read(f"actor/{cap_name}/pose"))
        relative = tube.R.transpose(1, 2) @ cap.R
        offset = (tube.R.transpose(1, 2) @ (cap.p - tube.p)[..., None])[..., 0]
        engaged = observation.read(contacts)[:, column] > 0
        velocity = observation.read(velocities).reshape(-1, 2, 6)
        return cls(tube, cap, relative, offset, engaged, tube_still(velocity).all(dim=1))


@dataclass(frozen=True)
class OpenTube:
    body: str
    pads_key: str
    velocities_key: str
    pad_columns: dict


class OpenTubeState:
    """Observation view for uncapped samples and their original seats."""

    def __init__(self, samples, slots):
        self.tubes = samples
        self.slots = slots
        self.parts = {sample.body: sample for sample in samples.values()}

    def position(self, name):
        return self.readback[f"actor/{name}/pose"][:3]

    def orientation(self, name):
        return Rotation.from_quat(self.readback[f"actor/{name}/pose"][3:]).as_matrix()

    def stable(self, name):
        speed = self.readback[self.parts[name].velocities_key]
        return bool(tube_still(torch.as_tensor(speed)))

    def pad_contacts(self, name, role=None):
        sample = self.parts[name]
        contacts = self.readback[sample.pads_key]
        if role is None:
            return bool(np.any(contacts > 0))
        return tuple(
            bool(contacts[sample.pad_columns[f"{role}/{side}/tube"]] > 0) for side in ("left", "right")
        )

    def seated(self, label, slot):
        body = self.tubes[label].body
        offset = self.position(body) - self.slots[slot]
        return bool(
            np.linalg.norm(offset[:2]) < 0.0035
            and abs(offset[2]) <= TUBE_SEAT_Z_TOLERANCE
            and self.orientation(body)[2, 2] > 0.995
            and self.stable(body)
        )


LAB_WORK_POSITION = (-0.036, -0.018, 0.830)


def number_marker(number, position, scale=0.0036, *, vertical=False):
    strokes = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg")
    segments = {
        "a": (0, 2, 0.9, 0.12),
        "g": (0, 0, 0.9, 0.12),
        "d": (0, -2, 0.9, 0.12),
        "b": (0.9, 1, 0.12, 0.9),
        "c": (0.9, -1, 0.12, 0.9),
        "e": (-0.9, -1, 0.12, 0.9),
        "f": (-0.9, 1, 0.12, 0.9),
    }

    def numbers(values):
        return " ".join(format(value, ".10g") for value in values)

    quat = "0.7071067812 0.7071067812 0 0" if vertical else "1 0 0 0"
    marker = ET.Element("frame", pos=numbers(position), quat=quat)

    def add(center, half_size, color):
        ET.SubElement(
            marker,
            "geom",
            type="box",
            pos=numbers(center),
            size=numbers(half_size),
            rgba=numbers((*color, 1)),
        )

    add((0, 0, 0), (1.25 * scale, 2.35 * scale, 0.00025), (0.06, 0.10, 0.17))
    for stroke in strokes[number]:
        x, y, w, h = segments[stroke]
        add((x * scale, y * scale, 0.00031), (w * scale, h * scale, 0.00008), (0.97, 0.87, 0.30))
    return marker


LAB_WORKBENCH_RACKS = (
    ("source", (-0.21, -0.29, 0.854)),
    ("target", (0.20, -0.29, 0.854)),
)
PIPETTE_WRIST_CAMERA = "pipette_wrist_camera"


def make_pipette_wrist_camera(tip_offset):
    """Mount the camera on the pipette arm's wrist and aim it at the tip."""
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import PinholeCameraCfg

    from roboevolve.scene.sensor.sensors.camera import aperture_from_fov, look_at_offset

    wrist = "Geometry/base/shoulder_link/upper_arm_link/forearm_link/wrist_1_link/wrist_2_link/wrist_3_link"
    vertical = aperture_from_fov(54.0)
    return CameraCfg(
        prim_path=f"{wrist}/{PIPETTE_WRIST_CAMERA}",
        width=640,
        height=480,
        data_types=["rgb"],
        update_latest_camera_pose=True,
        offset=look_at_offset((0.018, -0.035, 0.062), tip_offset),
        spawn=PinholeCameraCfg(
            focal_length=24.0, vertical_aperture=vertical, horizontal_aperture=vertical * 4 / 3
        ),
    )


def _write_lab_workbench(
    path,
    *,
    named_supports,
    work_position=LAB_WORK_POSITION,
    fixtures=True,
    width=1.280,
    racks=LAB_WORKBENCH_RACKS,
    work_radius=0.0195,
):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Fixtures").GetPrim()
    stage.SetDefaultPrim(root)
    count = 0

    def box(position, half_size, color, *, name=None, collision=True, orient=True):
        nonlocal count
        cube = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(name or f"Fixture_{count}"))
        count += 1
        cube.CreateSizeAttr(2.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*position))
        if orient:
            cube.AddOrientOp().Set(Gf.Quatf(1.0))
        cube.AddScaleOp().Set(Gf.Vec3f(*half_size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collision:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    def label(number, offset, position, scale):
        for stroke in number_marker(number, position, scale):
            center = np.fromstring(stroke.get("pos"), sep=" ")
            box(
                np.asarray(offset) + np.asarray(position) + center,
                np.fromstring(stroke.get("size"), sep=" "),
                np.fromstring(stroke.get("rgba"), sep=" ")[:3],
                collision=False,
            )

    def holder(name, position, radius, height, color):
        center = np.asarray(position)
        box(
            center + (0, 0, -0.003),
            (radius + 0.006, radius + 0.006, 0.003),
            color,
            name=f"support_{name}" if named_supports else None,
        )
        for side in (-1, 1):
            box(center + (radius * side, 0, height / 2), (0.0025, radius, height / 2), color)
            box(center + (0, radius * side, height / 2), (radius, 0.0025, height / 2), color)

    width_scale = width / 1.280
    box((0, 0, 0.813), (width / 2, 0.652, 0.011), (0.74, 0.78, 0.82), name="Tabletop", orient=False)
    box(
        (0, 0, 0.790),
        (0.409 * width_scale, 0.652, 0.012),
        (0.25, 0.35, 0.45),
        name="TabletopUnderside",
        orient=False,
    )
    for index, (x, y) in enumerate(((-0.383, -0.585), (-0.383, 0.585), (0.383, -0.585), (0.383, 0.585))):
        box(
            (x * width_scale, y, 0.401),
            (0.023, 0.023, 0.401),
            (0.14, 0.30, 0.52),
            name=f"Leg_{index}",
            orient=False,
        )
    box(
        (0, 0, 0.127),
        (0.400 * width_scale, 0.604, 0.025),
        (0.25, 0.35, 0.45),
        name="LowerShelf",
        orient=False,
    )

    if not fixtures:
        stage.Save()
        return

    for _, position in racks:
        for column, x in enumerate((-0.072, -0.036, 0.0, 0.036, 0.072)):
            label(column + 1, position, (x, -0.055, 0.006), 0.003)
    holder("work", work_position, work_radius, 0.024, (0.25, 0.60, 0.58))
    holder("buffer", (0.02, -0.42, 0.830), 0.0195, 0.024, (0.78, 0.62, 0.23))
    for number in range(6):
        position = (0.30 + (number % 3 - 1) * 0.061, -0.18 + (number // 3) * 0.062, 0.833)
        holder(f"cap_{number}", position, 0.023, 0.001, (0.39, 0.53, 0.69))
        label(number + 1, (0, 0, 0), (position[0], position[1] - 0.028, position[2]), 0.0025)
    stage.Save()


def declare_lab_workbench(
    task,
    cache_dir,
    *,
    named_supports=False,
    work_position=LAB_WORK_POSITION,
    fixtures=True,
    width=1.280,
    racks=LAB_WORKBENCH_RACKS,
    work_radius=0.0195,
):
    """Declare the common fixed preparation bench, rack labels and tube holders."""
    path = Path(cache_dir) / "fixtures.usdc"
    _write_lab_workbench(
        path,
        named_supports=named_supports,
        work_position=work_position,
        fixtures=fixtures,
        width=width,
        racks=racks,
        work_radius=work_radius,
    )
    task.create_actor("fixtures", actor_type="static", ref_or_path=path, frame="env")
    if not fixtures:
        return
    for name, position in racks:
        task.tube_rack(f"{name}_rack", (*position, 0.0, 0.0, 0.0, 1.0))


TUBE_ML = (15, 15, 50, 50)
FIXED_RACK = partial(configure_body, fixed=True)
RACK_HALF_X, RACK_HALF_Y = 0.1025, 0.048
RACK_FLOOR, RACK_RIM = -0.024, 0.030


SEAT_LAYOUTS = tuple(
    small + large
    for small in combinations(WELLS_MM[15], 2)
    for large in combinations(WELLS_MM[50], 2)
    if spaced_wells(small + large)
)


@dataclass(frozen=True)
class PickEpisode:
    rack_center: tuple[float, float, float]
    seats: tuple[tuple[float, float, float], ...]
    labels: tuple[int, ...]
    dates: tuple[str | None, ...]
    target_index: int
    experiments: tuple[str | None, ...]
    cue: str
    yaw_deg: float = 0.0

    def world_xy(self, site):
        x, y = site[:2]
        angle = radians(self.yaw_deg)
        c, s = cos(angle), sin(angle)
        cx, cy = self.rack_center[:2]
        return cx + c * x - s * y, cy + s * x + c * y


def _yaw_quat(degrees):
    half = radians(degrees) / 2
    return (0.0, 0.0, sin(half), cos(half))


# Native sealed tube dimensions, including the cap's contact envelope (metres).
CAP_TOP = {15: 0.12260, 50: 0.11965}
CAP_RADIUS = {15: 0.012, 50: 0.01775}
# 10% of the largest centre-to-bottom span, rounded up to the next millimetre.
TUBE_SEAT_Z_TOLERANCE = 0.007
INK = "#10172a"


def _glyph(font_path, text, box):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_path), box[1] * 2)
    x, y, right, bottom = font.getbbox(text)
    mask = Image.new("L", (right - x, bottom - y))
    ImageDraw.Draw(mask).text((-x, -y), text, fill=255, font=font)
    mask = mask.crop(mask.getbbox())
    mask.thumbnail(box, Image.Resampling.LANCZOS)
    return mask


def _paper(fonts, ml, number, stamp, experiment):
    from PIL import Image, ImageDraw

    width = {1.5: 690, 15: 462, 50: 812}[ml]
    paper = Image.new("RGB", (width, 1080), "#f9faf4")
    accent = "#325f81"
    draw = ImageDraw.Draw(paper)
    draw.line((28, 146, width - 28, 146), fill=accent, width=5)
    lines = [(f"{ml} mL", 77, 66, accent), (f"#{number}", 305, 190, INK)]
    if experiment:
        lines.extend([("EXP", 478, 45, accent), (experiment, 593, 120, INK)])
    if stamp:
        lines.extend(
            [
                ("DATE", 730, 44, accent),
                (stamp[:4], 826, 86, INK),
                (stamp[5:], 968, 118, INK),
            ]
        )
    for text, y, height, color in lines:
        mask = _glyph(fonts / "DejaVuSans-Bold.ttf", text, (width - 56, height))
        paper.paste(color, ((width - mask.width) // 2, y - mask.height // 2), mask)
    return paper


def sample_ink(rng):
    """Sample the dry marker before looking up either texture cache."""
    streaks = tuple(
        (
            rng.randrange(100, 400),
            rng.randrange(80, 435),
            rng.randint(13, 54),
            rng.randint(2, 13),
            rng.randint(2, 7),
        )
        for _ in range(38)
    )
    gaps = tuple(
        (rng.randrange(100, 410), rng.randrange(80, 430), rng.randrange(2, 10), rng.randrange(2, 6))
        for _ in range(120)
    )
    return streaks, gaps, rng.uniform(-12, 12)


def _lid(fonts, number, ink):
    from PIL import Image, ImageDraw

    streaks, gaps, angle = ink
    glyph = _glyph(fonts / "PermanentMarker-Regular.ttf", str(number), (224, 270))
    mask = Image.new("L", (512, 512))
    mask.paste(glyph, ((512 - glyph.width) // 2, (512 - glyph.height) // 2))
    draw = ImageDraw.Draw(mask)
    for x, y, dx, dy, width in streaks:
        draw.line((x, y, x + dx, y - dy), fill=0, width=width)
    for x, y, dx, dy in gaps:
        draw.ellipse((x, y, x + dx, y + dy), fill=0)
    cap = Image.new("RGBA", mask.size, INK)
    cap.putalpha(mask.rotate(angle, Image.Resampling.BICUBIC))
    return cap


@lru_cache(maxsize=256)
def _prints(cache, fonts, ml, number, stamp, experiment, ink):
    folder = Path(cache).expanduser().resolve() / "roboevolve/lab/sample-v1"
    pattern = sha256(repr(ink).encode()).hexdigest()[:16]
    stem = f"{ml}ml-{number}-{stamp or 0}-{experiment or 0}-{pattern}"
    barrel, lid = folder / f"{stem}.png", folder / f"{stem}-lid.png"
    if barrel.is_file() and lid.is_file():
        return barrel, lid
    folder.mkdir(parents=True, exist_ok=True)
    # Multiple Runtime processes can request the same print simultaneously.
    with TemporaryDirectory(dir=folder) as tmp:
        for image, path in (
            (_paper(fonts, ml, number, stamp, experiment), barrel),
            (_lid(fonts, number, ink), lid),
        ):
            pending = Path(tmp) / path.name
            image.save(pending)
            pending.replace(path)
    return barrel, lid


def tube_label(tube_dir, ml, number, stamp, experiment, ink=((), (), 0)):
    if ml not in (1.5, 15, 50) or number not in range(1, 10 if ml == 1.5 else 7):
        raise ValueError("Expected a native tube and a valid label number")
    if experiment is not None and not re.fullmatch(r"E[0-9]{3}", experiment):
        raise ValueError("Invalid experiment ID")
    if stamp is not None:
        stamp = date.fromisoformat(stamp).isoformat()
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    barrel, lid = _prints(cache, tube_dir / "fonts", ml, number, stamp, experiment, ink)
    return VisualPrim(
        "TubeLabel",
        str(tube_dir / f"{ml}ml".replace(".", "p") / "label.usda"),
        (
            ("Paper/Image.inputs:file", str(barrel)),
            ("CapPrint/Image.inputs:file", str(lid)),
        ),
    )


def threaded_labels(tube_dir, ml, number, stamp, experiment, ink=((), (), 0)):
    label = tube_label(tube_dir, ml, number, stamp, experiment, ink)
    # Catalog normalization moves the physics transform below the actor.
    return tuple(
        VisualPrim(
            "RigidBody/TubeLabel",
            str(tube_dir / f"{ml}ml".replace(".", "p") / f"label_{part}.usda"),
            (asset,),
        )
        for part, asset in zip(("body", "cap"), label.asset_inputs, strict=True)
    )


def sample_prints(task, rng, samples):
    """Attach labels to native actors. Split lids and bodies move independently."""
    directory = task.asset_resources.assets_root / "objects/rigid/tube"
    dates = rng.sample(range(365), len(samples))
    codes = rng.sample(range(100, 1000), len(samples))
    records = {}
    visuals = {}
    for (actor, lid, ml, number), day, code in zip(samples, dates, codes, strict=True):
        stamp = (date(2025, 1, 1) + timedelta(days=day)).isoformat()
        experiment = f"E{code}"
        records[actor] = dict(number=number, ml=ml, date=stamp, experiment=experiment)
        label = tube_label(directory, ml, number, stamp, experiment, sample_ink(rng))
        if lid is None:
            visuals[actor] = label
            continue
        folder = Path(label.usd_path).parent
        for name, part, asset in zip((actor, lid), ("body", "cap"), label.asset_inputs, strict=True):
            if name:
                visuals[name] = VisualPrim("TubeLabel", str(folder / f"label_{part}.usda"), (asset,))
    return records, visuals


def with_label(visual, configure):
    """Native stations create bodies after layout placement. Bind to the actual moving prim."""

    def configure_label(prim, stage):
        from pxr import Sdf

        configure(prim, stage)
        label = stage.DefinePrim(prim.GetPath().AppendPath(visual.path))
        label.GetReferences().AddReference(visual.usd_path)
        for key, filename in visual.asset_inputs:
            attr = label.GetAttributeAtPath(key)
            if not attr or not attr.Set(Sdf.AssetPath(filename)):
                raise ValueError(f"Cannot bind tube texture {key} at {label.GetPath()}")

    return configure_label


ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
PIPETTE_REST = (0.0, 0.0, 0.0, 0.0, 1.3, 1.00592188, 1.3, 1.07486328, 1.3, 1.00580566, 1.3, 1.0)
TIP_ROTATION = ((0.0, 0.0, 1.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))


def pipette_joints(channels):
    tendons = {
        "rh_fft1": "rh_ffj1",
        "rh_fft3": "rh_ffj3",
        "rh_mft3": "rh_mfj3",
        "rh_rft3": "rh_rfj3",
        "rh_lft3": "rh_lfj3",
    }
    return tuple(tendons.get(channel, channel) for channel in channels)
