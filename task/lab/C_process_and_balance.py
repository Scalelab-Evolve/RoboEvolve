"""Seal the sample, run the thermal mixer, and return the tube to its rack."""

import json
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset
from roboevolve.engine.physics.mujoco_autobio.sensor import (
    MechanismSensor,
    MechanismSensorCfg,
)
from task.registry import task

from .base_lab_task import LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    LAB_PHYSICS_DT,
    SettlingWindow,
    Tightening,
    axial_twist,
    configure_threaded_sample,
    plate_seat,
    sample_instrument,
    sample_plate_pose,
    sample_prints,
    thread_offset,
    ur5e_pad_paths,
    with_label,
)

INSTRUMENT_WRIST_CAMERA = "instrument_wrist_camera"
PANEL_GUIDE = "thermal-mixer-controls.png"
DT = LAB_PHYSICS_DT
START_STOP = "button-start-stop"
PANEL_FIELDS = (
    "round_speed",
    "temperature",
    "duration",
    "elapsed_time",
    "remaining_time",
    "completed",
    "seconds_since_completion",
)


@dataclass
class _Cycle:
    """Track a complete run and the first physical exit of the sample."""

    max_step_gap: int = 1
    started: int | None = None
    completed: int | None = None
    withdrawn: int | None = None
    deadline_missed: bool = False
    aborted: bool = False
    previous_step: int | None = None
    cycle_steps: int = 0

    def advance(self, *, step, duration, start_stop, ready, seated, outside):
        """Read one observed control frame and time the cycle in physics steps."""
        if self.previous_step == step:
            return
        continuous = self.previous_step is None or 0 < step - self.previous_step <= self.max_step_gap
        self.previous_step = step
        if self.started is not None and self.completed is None:
            due = self.started + self.cycle_steps
            if not continuous or start_stop or not ready or (not seated and not (step >= due and outside)):
                self.started = None
                self.aborted = True
                self.cycle_steps = 0
                return
            if step >= due:
                self.completed = due
        if self.completed is not None:
            if self.withdrawn is None and not self.deadline_missed:
                if not continuous or step - self.completed > round(1.0 / DT):
                    self.deadline_missed = True
                elif outside:
                    self.withdrawn = step
            return
        if self.started is None and start_stop and ready and seated:
            self.started = step
            self.cycle_steps = round(duration / DT)
            self.aborted = False

    @property
    def accepted(self):
        return self.withdrawn is not None and not self.deadline_missed

    @property
    def running(self):
        return self.started is not None and self.completed is None

    def reading(self, step, duration):
        elapsed_steps = 0 if self.started is None else min(step - self.started, self.cycle_steps)
        if self.completed is not None:
            elapsed_steps = self.cycle_steps
        elapsed = max(0.0, elapsed_steps * DT)
        since = 0.0 if self.completed is None else max(0.0, (step - self.completed) * DT)
        effective_duration = duration if self.started is None else self.cycle_steps * DT
        return (
            elapsed,
            max(0.0, effective_duration - elapsed),
            self.completed is not None,
            since,
        )


class _ProcessPanel:
    """C1 settings and native press edges. Temperature, speed and time have separate units."""

    def __init__(self, control_steps, targets):
        self.values = [900, 25, 2]
        self.targets = targets
        self.cursor = 0
        self.start_down = False
        self.cycle = _Cycle(max_step_gap=control_steps)

    def press(self, events, force):
        if len(events) < self.cursor:
            self.cursor = 0
        new = events[self.cursor :]
        self.cursor = len(events)
        if force <= 0.5:
            self.start_down = False
        start = START_STOP in new and not self.start_down
        self.start_down |= start
        for event in new:
            parts = event.split("-")
            if len(parts) != 3 or parts[2] not in ("up", "down"):
                continue
            stem = parts[1]
            if stem in ("speed", "temp", "time"):
                column = ("speed", "temp", "time").index(stem)
                change = (50, 1, 1)[column] * (1 if parts[2] == "up" else -1)
                if column == 2:
                    self.values[column] = max(1, self.values[column] + change)
                else:
                    self.values[column] += change
        return start


def _sample_clear(point, axis, *, receiver_position, contact):
    if contact:
        return False
    radial = TUBE_RADIUS * np.sqrt(np.maximum(0.0, 1.0 - axis**2))
    top = point + TUBE_MOUTH_Z * axis
    lower = np.minimum(point, top) - radial
    upper = np.maximum(point, top) + radial
    if lower[2] > receiver_position[2] + 0.010 + 0.002:
        return True
    return bool(np.any(upper[:2] < (-0.113, -0.151)) or np.any(lower[:2] > (0.095, 0.155)))


# Measured from the original 24-well block.
WELL_CENTERS = np.asarray(
    (
        (-0.052235, 0.011940),
        (-0.052091, 0.029791),
        (-0.052091, 0.047511),
        (-0.052046, -0.006204),
        (-0.034274, 0.011940),
        (-0.034131, 0.029791),
        (-0.034131, 0.047511),
        (-0.034086, -0.006204),
        (-0.016593, 0.012573),
        (-0.016449, 0.030423),
        (-0.016449, 0.048143),
        (-0.016404, -0.005571),
        (0.002539, -0.005571),
        (0.002584, 0.030423),
        (0.002584, 0.048143),
        (0.002727, 0.012573),
        (0.020220, -0.006204),
        (0.020265, 0.029791),
        (0.020265, 0.047511),
        (0.020409, 0.011940),
        (0.038181, -0.006204),
        (0.038226, 0.029791),
        (0.038226, 0.047511),
        (0.038369, 0.011940),
    )
)
RECEIVER_POSITION = np.array((0.002727, 0.012572501, 0.158928))
RACK_CENTER = (-0.310, -0.305, 0.835)
RACK_JITTER = (0.110, 0.045)
MAX_YAW_DEG = 15.0
SEAL_RACK = (0.0345, -0.2914, 0.835, 0.0, 0.0, 0.0, 1.0)
# Rest the loose cap over a separate opening, with the rim just above the native plate.
CAP_START = (
    *plate_seat(SEAL_RACK, 10, 4)[:2],
    SEAL_RACK[2] + 0.0105 - 0.03599 + 0.0002,
    0.0,
    0.0,
    0.0,
    1.0,
)
THREAD_SLIDING_FRICTION = 0.50
TUBE_MOUTH_Z, TUBE_RADIUS = 0.042595, 0.00535
CAP_SKIRT_Z, CAP_TOP_Z, CAP_RADIUS = 0.03599, 0.04455, 0.0068
CAP_MASS = 0.70
MOUNTS = {
    "robot": (-0.45, -0.02, 0.824, 0.0, 0.0, 0.0, 1.0),
    "instrument_arm": (0.50, 0.0, 0.824, 0.0, 0.0, 1.0, 0.0),
}


def _thread_pair(first, second, surface_friction, dimension=3, *, secondary_friction=1.0):
    return dict(
        first=first,
        second=second,
        condim=dimension,
        friction=(surface_friction, secondary_friction, 0.008, 0.0005, 0.0005),
        solref=(0.002, 1.0),
        solimp=(0.9, 0.95, 0.001, 0.5, 2.0),
    )


def _author_mass(prim, mass_g, *, center_z, radius, length):
    from pxr import Gf, UsdPhysics

    mass = mass_g * 0.001
    axial = mass * radius**2 / 2
    radial = mass * (length**2 + 3 * radius**2) / 12
    physics = UsdPhysics.MassAPI.Apply(prim)
    physics.CreateMassAttr(mass)
    physics.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, center_z))
    physics.CreateDiagonalInertiaAttr(Gf.Vec3f(radial, radial, axial))
    physics.CreatePrincipalAxesAttr(Gf.Quatf(1.0))


def _configure_small_sample(prim, stage, *, kind, pairs, mechanisms):
    """Use the shared screw assets and retain the loaded sample mass."""
    cap = kind == "cap"
    configure_threaded_sample(
        prim,
        stage,
        mechanisms=mechanisms,
        contact_pairs=pairs,
        contact_substeps=C_ProcessAndBalance.contact_substeps,
        markers=(),
    )
    _author_mass(
        prim,
        CAP_MASS if cap else 5.34 - CAP_MASS,
        center_z=0.04027 if cap else 0.021,
        radius=0.0068 if cap else 0.00525,
        length=0.00856 if cap else 0.04259,
    )


class _ProcessDisplay:
    def __init__(self, asset, cache):
        self.asset, self.cache = Path(asset), Path(cache)
        self.spec = json.loads((self.asset / "model_data.json").read_text())["display"]
        self.last = {}

    def update(self, path, values, cycle, time):
        from isaaclab.sim import get_current_stage
        from PIL import Image, ImageDraw, ImageFont
        from pxr import Sdf, UsdShade

        _, remaining, completed, _ = time
        status = (
            "COMPLETE"
            if completed
            else "RUNNING"
            if cycle.running
            else "STOPPED"
            if cycle.aborted
            else "READY"
        )
        shown = (status, *values, int(remaining * 10 + 0.001) if cycle.running else 0)
        if self.last.get(path) == shown:
            return
        self.cache.mkdir(parents=True, exist_ok=True)
        file = self.cache / ("_".join(map(str, shown)) + ".png")
        if not file.exists():
            image = Image.new("RGB", (996, 260), "#d7e9d1")
            draw = ImageDraw.Draw(image)
            font_file = self.asset / "source/autobio/assets/common/font/NotoSans-Bold.ttf"
            big, small = (ImageFont.truetype(str(font_file), size) for size in (56, 32))
            status_font = ImageFont.truetype(str(font_file), 90) if completed else small
            status_y, divider_y = (62, 124) if completed else (32, 62)
            draw.text((498, status_y), status, fill="#173822", font=status_font, anchor="mm")
            draw.line((0, divider_y, 996, divider_y), fill="#173822", width=3)
            labels = (
                f"{remaining:.1f} s" if cycle.running or completed else f"{values[2]} s",
                f"{values[1]} °C",
                f"{values[0]} rpm",
            )
            for index, label in enumerate(labels):
                draw.text(
                    (166 + 332 * index, 191 if completed else 144),
                    label,
                    fill="#142219",
                    font=big,
                    anchor="mm",
                )
            image.save(file)
        stage = get_current_stage()
        material = UsdShade.Material(stage.GetPrimAtPath(f"{path}/{self.spec['material']}"))
        material.CreateInput(self.spec["input"], Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(file)))
        self.last[path] = shown


@dataclass
class _CapReadback:
    motion: Tightening = field(default_factory=Tightening)

    def observe(self, offset, rotation, *, thread_contact):
        gap = thread_offset(offset, rotation, 0.03955)
        if np.linalg.norm(gap) > 0.008 or rotation[2, 2] <= 0.99:
            self.motion.detach()
            return False
        self.motion.observe(axial_twist(rotation), gap[2], thread_contact)
        # The cap may shift as long as it still covers the original tube's mouth.
        mouth = rotation.T @ (np.asarray((0.0, 0.0, TUBE_MOUTH_Z)) - offset)
        covers_mouth = (
            rotation[2, 2] > 0.0
            and CAP_SKIRT_Z <= mouth[2] <= CAP_TOP_Z
            and np.linalg.norm(mouth[:2]) <= CAP_RADIUS - TUBE_RADIUS
        )
        return covers_mouth and self.motion.secured()


@dataclass
class _ProcessHistory:
    reset: int
    native_revision: int
    panel: _ProcessPanel
    cap: _CapReadback = field(default_factory=_CapReadback)
    ever_seated: bool = False
    supported_well: int | None = None
    rack_supported: bool = False


class _ProcessReadback:
    """Track native panel events, well support and cap loosening."""

    fields = (
        "cap_in_place",
        "cap_tightened",
        "seated",
        "seated_now",
        "cycle_accepted",
        "in_rack",
        *PANEL_FIELDS,
    )

    def __init__(
        self,
        asset,
        cache,
        clock,
        control_steps,
        target_settings,
        sample_start,
        mixer_pose,
        sample_name,
        cap_name,
        source_rack,
    ):
        self.sample_name = sample_name
        self.cap_name = cap_name
        self.source_rack = source_rack
        self.mixer_origin = np.array(mixer_pose[:3])
        self.mixer_rotation = Rotation.from_quat(mixer_pose[3:]).as_matrix()
        self.sample_start = sample_start
        self.display = _ProcessDisplay(asset, cache)
        self.clock = clock
        self.control_steps = control_steps
        self.target_settings = target_settings
        self.extensions = None

    def __deepcopy__(self, memo):
        # Check and panel observations read the same native sample.
        return self

    def bind(self, solver, ext, device):
        import mujoco

        model = solver.mj_model
        root = ext.specs[self.sample_name]["prim_path"].rsplit("/", 1)[0] + "/"
        names = [model.geom(i).name for i in range(model.ngeom)]
        local_names = [name.removeprefix(root) if name.startswith(root) else "" for name in names]
        parts = np.full(len(names), -1, dtype=np.int32)
        self.bodies, dofs = [], []
        for part, actor in enumerate((self.sample_name, self.cap_name)):
            selected = np.array([name.startswith((f"{actor}/", f"{actor}:")) for name in local_names])
            parts[selected] = part
            (body,) = set(model.body_rootid[model.geom_bodyid[selected]])
            joint = model.body_jntadr[body]
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Expected a free rigid body for {actor}")
            self.bodies.append(int(body))
            address = model.jnt_dofadr[joint]
            dofs.extend(range(address, address + 6))
        self.parts = torch.as_tensor(parts, device=device)
        self.dofs = torch.as_tensor(dofs, device=device, dtype=torch.long)
        self.bolt = model.geom(root + self.sample_name + ":bolt").id
        self.nut = model.geom(root + self.cap_name + ":nut").id
        mixer = [name.startswith("mixer/") for name in local_names]
        floor = [is_mixer and "WellFloor" in name for is_mixer, name in zip(mixer, local_names, strict=True)]
        if not any(floor):
            raise ValueError("The thermal mixer asset must include its original well floor collider")
        self.mixer = torch.tensor(mixer, device=device)
        self.floor = torch.tensor(floor, device=device)
        self.rack_support = torch.tensor(
            [name.startswith(("table/", self.source_rack + "/")) for name in local_names],
            device=device,
        )
        self.robot = torch.tensor(
            [name.startswith(("robot/", "instrument_arm/")) for name in local_names],
            device=device,
        )
        self.button_contact_meshes = self.mixer
        self.button_pads = torch.tensor(
            [
                is_robot and "_pad" in name
                for is_robot, name in zip(self.robot.tolist(), local_names, strict=True)
            ],
            device=device,
        )
        g = np.asarray(model.opt.gravity).copy()
        self.up = torch.as_tensor(-g / np.linalg.norm(g), device=device, dtype=torch.float32)
        self.data, self.model, self.extensions = solver.mjw_data, solver.mjw_model, ext
        self.envs, self.events = {}, {}
        self.stamp = None

    def __call__(self, ext, owner, mask, *, device):
        import mujoco_warp as mjw
        import warp as wp
        from isaaclab.sim import SimulationContext

        if ext is not self.extensions:
            self.bind(SimulationContext.instance().physics_manager._solver, ext, device)
        step, episodes, origin = self.clock()
        revisions = wp.to_torch(ext.reset_revision).cpu().numpy()
        stamp = (step, tuple(episodes), tuple(revisions))
        if stamp == self.stamp:
            return self.cached

        contacts = ext.contact
        count = int(wp.to_torch(ext.contact_count)[0])
        if count > ext.contact_capacity:
            raise ValueError("C1 native contact buffer overflow")
        geom = wp.to_torch(contacts.geom)[:count].long()
        world = wp.to_torch(contacts.worldid)[:count].long()
        env = world.clamp(0, ext.nworld - 1)
        a, b = geom.clamp(0, len(self.parts) - 1).unbind(-1)
        valid = (
            (world == env)
            & wp.to_torch(ext.contact_valid)[env]
            & ((geom >= 0) & (geom < len(self.parts))).all(-1)
            & (wp.to_torch(contacts.efc_address)[:count, 0] >= 0)
            & (wp.to_torch(contacts.dist)[:count] <= 0.0005)
        )
        body_a, body_b = self.parts[a] == 0, self.parts[b] == 0
        decisions = {
            "thread": valid & (((a == self.bolt) & (b == self.nut)) | ((a == self.nut) & (b == self.bolt))),
            "mixer": valid & ((body_a & self.mixer[b]) | (body_b & self.mixer[a])),
        }
        floor_hit = valid & ((body_a & self.floor[b]) | (body_b & self.floor[a]))
        rack_hit = valid & ((body_a & self.rack_support[b]) | (body_b & self.rack_support[a]))
        load_hits = floor_hit | rack_hit
        force_ids = load_hits.nonzero().flatten().to(torch.int32).contiguous()
        load = torch.zeros(count, device=device)
        if force_ids.numel():
            force = wp.empty(len(force_ids), dtype=wp.spatial_vector, device=ext.device)
            mjw.contact_force(self.model, self.data, wp.from_torch(force_ids), True, force)
            up_force = wp.to_torch(force)[:, :3] @ self.up
            # World-space contact force acts from the first geom on the second.
            load[load_hits] = up_force * torch.where(body_b[load_hits], 1.0, -1.0)
        counts = torch.zeros((ext.nworld, len(decisions)), device=device)
        counts.index_add_(0, env, torch.stack(tuple(decisions.values()), dim=1).float())
        supported = torch.zeros((ext.nworld, 2), device=device)
        supported.index_add_(0, env, torch.stack((load * floor_hit, load * rack_hit), dim=1))
        counts, supported = counts.cpu().numpy(), supported.cpu().numpy()
        positions = wp.to_torch(self.data.xpos)[:, self.bodies].cpu().numpy() - origin[:, None]
        rotations = wp.to_torch(self.data.xmat)[:, self.bodies].cpu().numpy()
        velocities = (
            wp.to_torch(self.data.qvel).index_select(1, self.dofs).reshape(ext.nworld, 2, 6).cpu().numpy()
        )
        paths = ext.specs["mixer"]["world_paths"]
        result = {name: torch.zeros((ext.nworld, 1), device=device) for name in self.fields}

        for index, (points, frames) in enumerate(zip(positions, rotations, strict=True)):
            history = self.envs.get(index)
            if history is None or (history.reset, history.native_revision) != (
                episodes[index],
                revisions[index],
            ):
                targets = self.target_settings[index]
                history = self.envs[index] = _ProcessHistory(
                    episodes[index],
                    int(revisions[index]),
                    _ProcessPanel(self.control_steps, targets),
                )
            thread_contacts, mixer_contact = counts[index]
            floor_load, rack_load = supported[index]
            body, cap = frames
            # Evaluate the native well and housing limits in the mixer's own frame.
            local = (points[0] - self.mixer_origin) @ self.mixer_rotation
            distance = np.linalg.norm(WELL_CENTERS - local[:2], axis=1)
            well = int(distance.argmin())
            fits = (
                distance[well] < 0.002 and abs(local[2] - RECEIVER_POSITION[2]) < 0.002 and body[2, 2] > 0.99
            )
            if not fits or history.supported_well != well:
                history.supported_well = None
            if fits and floor_load > 0.001:
                history.supported_well = well
            seated = history.supported_well is not None
            outside = _sample_clear(
                local,
                body[:, 2] @ self.mixer_rotation,
                receiver_position=RECEIVER_POSITION,
                contact=mixer_contact > 0,
            )
            panel = history.panel
            button = ext.state("mixer", env_id=index)["buttons"]
            self.events[index] = tuple(button["events"])
            start = panel.press(button["events"], button["force"][START_STOP])
            panel.cycle.advance(
                step=step,
                duration=panel.values[2],
                start_stop=start,
                ready=tuple(panel.values) == panel.targets,
                seated=seated,
                outside=outside,
            )
            settings = panel.cycle.reading(step, panel.values[2])
            self.display.update(paths[index], panel.values, panel.cycle, settings)
            history.ever_seated |= seated
            rack_delta = points[0] - self.sample_start[:3]
            stable = (
                np.linalg.norm(velocities[index, :, :3], axis=1).max() < 0.025
                and np.linalg.norm(velocities[index, :, 3:], axis=1).max() < 0.35
            )
            in_rack = (
                np.linalg.norm(rack_delta[:2]) < 0.002 and abs(rack_delta[2]) < 0.002 and body[2, 2] > 0.99
            )
            history.rack_supported = in_rack and (history.rack_supported or rack_load > 0.001)
            in_rack = history.rack_supported and stable
            cap_in_place = history.cap.observe(
                body.T @ (points[1] - points[0]),
                body.T @ cap,
                thread_contact=thread_contacts > 0,
            )
            values = (
                cap_in_place,
                history.cap.motion.best >= 0.45,
                history.ever_seated,
                seated,
                panel.cycle.accepted,
                in_rack,
                *panel.values,
                *settings,
            )
            for name, value in zip(self.fields, values, strict=True):
                result[name][index] = float(value)
        self.stamp, self.cached = stamp, result
        return result


class _BooleanPanelSensor(MechanismSensor):
    @property
    def data(self):
        from types import SimpleNamespace

        values = super().data.output
        return SimpleNamespace(output={**values, "completed": values["completed"].bool()})


@task("lab.C_process_and_balance", category="laboratory")
class C_ProcessAndBalance(BaseLabTask):
    resource_workspace_directory = "resources"
    policy_available_entity = (
        "robot/robot",
        "robot/instrument_arm",
        "sensor/head_camera",
        "sensor/wrist_camera",
        "sensor/instrument_wrist_camera",
    )
    contact_substeps = 6
    default_robot_pose = MOUNTS["robot"]
    head_camera_view = {"eye": (0.0, -1.2, 0.626), "target": (0.0, -0.26, 0.285)}

    def __init__(self, **options):
        options.setdefault("observation_keys", LAB_OBSERVATION_KEYS)
        super().__init__(**options)
        self.solver_options = {
            "jacobian": "sparse",
            "noslip_iterations": 0,
            "implicit_free_bodies": True,
            "arena_bytes": 64 * 1024**2,
            "nconmax": 49152,
            "njmax": 16384,
        }

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.window = SettlingWindow(self.cfg)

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
                    data_types=("rgb",),
                )
            self.cfg.observation_keys.append("sensor/*/rgb")
        self.cache = TemporaryDirectory(prefix="lab-process-return-")
        instrument_arm = self.arm_config(
            "instrument_arm",
            MOUNTS["instrument_arm"],
            cache_dir=self.cache.name,
            wrist_camera=INSTRUMENT_WRIST_CAMERA,
        )
        self.create_robot(instrument_arm)

    def resample_episode(self, rng, layout):
        rack = sample_plate_pose(rng, RACK_CENTER, RACK_JITTER, MAX_YAW_DEG)
        mixer = sample_instrument(rng, cycler=False)
        count = rng.randint(6, 9)
        target = rng.randint(1, count)
        left_count = rng.randint(max(3, count - 4), min(5, count - 2))
        # A horizontal grasp needs a clear lane in front of each tube. Keep
        # two column pitches between lanes, including the work and cap wells.
        left = sorted(rng.sample(range(13 - left_count), left_count))
        center = rng.sample((0, 2, 6, 8), count - left_count)
        row = rng.randrange(5)
        wells = [(0, col + i, row) for i, col in enumerate(left)]
        wells.extend((1, col, rng.randrange(5)) for col in center)
        rng.shuffle(wells)
        settings = (rng.randrange(300, 601, 50), rng.randint(20, 24), rng.randint(2, 5))
        prints = sample_prints(
            self,
            rng,
            [(f"tube_{i}", f"cap_{i}" if i == target else "", 1.5, i) for i in range(1, count + 1)],
        )
        return rack, mixer, target, tuple(wells), prints, settings

    def build_station(self):
        from roboevolve.scene.sensor import SensorCfg

        self.rack_pose, self.mixer_pose, self.target_number, self.wells, prints, _ = self.episodes[0]
        self.prints, self.sample_visuals = prints
        self.targets = tuple(ep[5] for ep in self.episodes)
        self.sample_name = f"tube_{self.target_number}"
        self.cap_name = f"cap_{self.target_number}"
        racks = (self.rack_pose, SEAL_RACK)
        self.tube_starts = {
            f"tube_{i}": (*plate_seat(racks[rack], col, row), 0.0, 0.0, 0.0, 1.0)
            for i, (rack, col, row) in enumerate(self.wells, 1)
        }
        self.sample_start = self.tube_starts[self.sample_name]
        self.source_rack = ("sample_tube_rack", "sealing_rack")[self.wells[self.target_number - 1][0]]
        self.receiver_position = np.asarray(self.mixer_pose[:3]) + Rotation.from_quat(
            self.mixer_pose[3:]
        ).apply(RECEIVER_POSITION)
        finger_paths = tuple(
            pad
            for robot in MOUNTS
            for side in ur5e_pad_paths(self.asset_resources.assets_root, robot).values()
            for pad in side
        )
        parts = [
            *((name, "body", pose) for name, pose in self.tube_starts.items()),
            (self.cap_name, "cap", CAP_START),
        ]
        for name, kind, pose in parts:
            # All numbered tubes have the same pad and thread contacts.
            geom = "cap_cyl" if kind == "cap" else "body_cyl"
            pairs = [
                _thread_pair({"path": pad}, {"actor": name, "geom": geom}, 1.5, dimension=4)
                for pad in finger_paths
            ]
            if kind == "body":
                nut = {"actor": self.cap_name, "geom": "nut"}
                pairs.extend(
                    (
                        _thread_pair(
                            nut,
                            {"actor": name, "geom": "bolt"},
                            THREAD_SLIDING_FRICTION,
                            secondary_friction=THREAD_SLIDING_FRICTION,
                        ),
                        _thread_pair(nut, {"actor": name, "geom": "body_cyl"}, 0.25),
                    )
                )
            tube = self.asset_resources.describe_actor("rigid", f"autobio_centrifuge_tube_1p5ml_{kind}/0")
            self.create_actor(
                name,
                actor_type="rigid",
                ref_or_path=tube.path / "object.usd",
                source_prim_path=tube.metadata["source_prim_path"],
                frame="env",
                pose=pose,
                configure_prim=with_label(
                    self.sample_visuals[name],
                    partial(
                        _configure_small_sample,
                        kind=kind,
                        pairs={name: pairs},
                        mechanisms=tube.metadata["mechanisms"],
                    ),
                ),
            )
        self.sample_plate("sample_tube_rack", self.rack_pose)
        self.sample_plate("sealing_rack", SEAL_RACK)
        mixer = self.asset_resources.describe_actor("rigid", "autobio_thermal_mixer/0")
        self.button_sites = {
            name: site["functional_point"] for name, site in mixer.model["autobio"]["sites"].items()
        }
        self.create_actor(
            "mixer",
            actor_type="rigid",
            ref_or_path=mixer.path / "object.usd",
            source_prim_path=mixer.metadata["source_prim_path"],
            frame="env",
            pose=self.mixer_pose,
            configure_prim=partial(configure_asset, fixed=True, mechanisms=mixer.metadata["mechanisms"]),
            points=mixer.metadata["points"],
        )
        cache = Path(self.cache.name) / "display"
        self.measurement = _ProcessReadback(
            mixer.path,
            cache,
            self._world_clock,
            self.cfg.decimation,
            self.targets,
            self.sample_start,
            self.mixer_pose,
            self.sample_name,
            self.cap_name,
            self.source_rack,
        )
        panel = MechanismSensorCfg(
            prim_path="{ENV_REGEX_NS}/mixer",
            class_type=_BooleanPanelSensor,
            output_callback=self.measurement,
            output_fields=PANEL_FIELDS,
        )
        self.create_sensor(SensorCfg("panel", native_cfg=panel, wrapper=panel))
        self.cfg.observation_keys.extend(
            (
                "actor/mixer/point/functional/env",
                *(f"actor/{name}/pose/env" for name in (*self.tube_starts, self.cap_name)),
                *(f"sensor/panel/{name}" for name in PANEL_FIELDS),
            )
        )
        if self.cameras_enabled:
            self.add_camera(
                "process_view",
                eye=(0.95, -1.15, 1.55),
                target=(-0.04, -0.16, 0.94),
                parent=None,
                fovy=49.0,
                width=640,
                height=480,
                data_types=("rgb",),
            )

    def _world_clock(self):
        world = self.env_builder.world
        return (
            world._physics_step_count,
            world._episode_ids,
            world.scene.env_origins.cpu().numpy(),
        )

    def resource(self, env_id):
        return [PANEL_GUIDE]

    def instruction(self, env_id: int) -> str:
        rpm, temperature, seconds = self.targets[env_id]
        return (
            f"Seal sample tube {self.target_number} with its matching cap labeled {self.target_number}. "
            "Tighten the cap securely and place the whole tube in a thermal mixer well. "
            f"Set the speed to {rpm} rpm, the temperature to {temperature} °C, and the duration to {seconds} s. "
            "Press START/STOP and keep the tube seated until the display shows COMPLETE. "
            "Remove the whole tube within one second of completion. "
            "Return it to its original rack and well. Leave it upright and steady with the original cap "
            f"covering the mouth. The panel guide is at resources/{PANEL_GUIDE}."
        )

    def _observed_state(self, observation):
        observation.read("sensor/panel/completed")
        data = self.measurement.cached
        index = torch.as_tensor(observation.env_ids, device=data["cap_in_place"].device)

        def field(name):
            return data[name].index_select(0, index).flatten()

        parameters = torch.stack([field(name) for name in PANEL_FIELDS[:3]], dim=1)
        targets = parameters.new_tensor(
            [self.measurement.envs[env].panel.targets for env in observation.env_ids]
        )
        settings = (parameters == targets).all(-1)
        return (
            field("cap_in_place").bool(),
            field("seated").bool(),
            settings,
            field("completed").bool(),
            field("cycle_accepted").bool(),
            field("in_rack").bool(),
            field("cap_tightened").bool(),
        )

    def _score(self, observation):
        _, seated, settings, completed, _, _, tightened = self._observed_state(observation)
        return 20.0 * tightened + 20.0 * seated + 20.0 * settings + 20.0 * completed

    def _finished(self, observation):
        return self.window.observe(observation, torch.stack(self._observed_state(observation)).all(0))

    @cached_property
    def check(self):
        return Check(
            name=self.task_name,
            initial_state="process",
            process_check_score=20,
            step_check_score=80,
            step_check=lambda obs: StepCheckResult(points=self._score(obs)),
            process_nodes=(
                CheckNode("process", score=0, transitions={FINISH: self._finished}),
                CheckNode(FINISH, score=20, progress=0.20, success=True),
            ),
        )
