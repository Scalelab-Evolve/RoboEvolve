"""Open or seal a matching cap at the two-UR5e laboratory station."""

import json
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import cached_property, partial
from math import atan2, pi, radians, tau
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from plugin.randomizer import jitter_xy
from plugin.tool.planner.curobo_planner.waypoint import KinematicChain, WaypointPlanningError
from roboevolve.scene.sensor import TubeContactSensorCfg
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    BENCH_HEIGHT,
    FIXED_RACK,
    RACK_FLOOR,
    RACK_RIM,
    SEAT_LAYOUTS,
    TUBE_ML,
    UPRIGHT_COSINE,
    PickEpisode,
    SettlingWindow,
    ThreadMotion,
    TubeCapState,
    _yaw_quat,
    configure_threaded_sample,
    declare_lab_workbench,
    sample_ink,
    threaded_labels,
    ur5e_pad_paths,
)

MOUNTS = {
    "tube_arm": (-0.4, 0.0, BENCH_HEIGHT, 0.0, 0.0, 0.0, 1.0),
    "cap_arm": (0.4, 0.0, BENCH_HEIGHT, 0.0, 0.0, -(2**-0.5), 2**-0.5),
}
RACK_CENTER = (0.0, -0.390, BENCH_HEIGHT + 0.030)
RACK_JITTER = (0.500, 0.110)
MAX_YAW_DEG = 30.0
NECK = {15: 0.115, 50: 0.109}


@dataclass(frozen=True)
class Station:
    direction: str
    ml: int
    held: tuple[float, float, float]
    holder: str

    @property
    def turner(self):
        return "cap_arm" if self.holder == "tube_arm" else "tube_arm"


def station(rng, direction, ml):
    held = (
        rng.uniform(-0.15, 0.15),
        rng.uniform(-0.2, 0.05),
        BENCH_HEIGHT + rng.uniform(0.08, 0.18),
    )
    return Station(direction, ml, held, rng.choice(tuple(MOUNTS)))


@dataclass(frozen=True)
class CapEpisode:
    rack: PickEpisode
    station: Station
    cap_tilt: float
    cap_offset: float
    cap_phase: float
    approach: float

    @property
    def target(self):
        return self.rack.target_index

    def poses(self, i):
        x, y = self.rack.world_xy(self.rack.seats[i])
        pos = (x, y, self.rack.rack_center[2] + RACK_FLOOR + 0.0005)
        turn = Rotation.from_euler("z", self.rack.yaw_deg - 90, degrees=True)
        if self.station.direction == "close" and i == self.target:
            pos = self.station.held
            turn = Rotation.from_euler("z", -90, degrees=True)
            # Rotate about the neck. The two native roots are at the tube bottom.
            neck = NECK[self.station.ml]
            cap = turn * Rotation.from_euler("ZY", [self.cap_phase, self.cap_tilt], degrees=True)
            top = np.add(
                pos,
                (
                    self.cap_offset,
                    0,
                    neck + (0.0036 if self.station.ml == 15 else 0.0045),
                ),
            )
            return (*pos, *turn.as_quat()), (
                *(top - cap.apply([0, 0, neck])),
                *cap.as_quat(),
            )
        pose = (*pos, *turn.as_quat())
        return pose, pose


def draw_episode(rng, setup):
    center = jitter_xy(rng, RACK_CENTER, x=RACK_JITTER[0], y=RACK_JITTER[1])
    yaw = rng.uniform(-MAX_YAW_DEG, MAX_YAW_DEG)
    wells = rng.choice(SEAT_LAYOUTS)
    wells = tuple(rng.sample(wells[:2], 2) + rng.sample(wells[2:], 2))
    seats = tuple((x / 1000, y / 1000, RACK_FLOOR) for x, y in wells)
    labels = tuple(rng.sample(range(1, 5), 4))
    target = TUBE_ML.index(setup.ml)
    days = rng.sample(range(365), 4)
    dates = tuple((date(2025, 1, 1) + timedelta(days=day)).isoformat() for day in days)
    experiments = tuple(f"E{code}" for code in rng.sample(range(100, 1000), 4))
    rack = PickEpisode(center, seats, labels, dates, target, experiments, "number", yaw)
    # Tilt towards the thread lead on the wide cap. Tilting against its
    # lead puts the lower lip through the crest at the extreme offsets.
    tilt = rng.uniform(-8, 8)
    offset = rng.uniform(-0.001, 0.001)
    if setup.ml == 50:
        tilt, offset = abs(tilt), abs(offset)
    return CapEpisode(rack, setup, tilt, offset, rng.uniform(25, 65), rng.uniform(0.14, 0.21))


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
CAP_Z = {15: 0.1188, 50: 0.11475}
BODY_Z = 0.060


def zrot(angle):
    return Rotation.from_euler("z", angle).as_matrix()


class CapInitialPosture:
    def __init__(self, root, ep):
        self.chain = KinematicChain.from_urdf(
            root / "urdf/autobio-ur5e-2f85.urdf",
            "autobio_root",
            "tn__2f85pinch_vH",
            JOINTS,
        )
        self.ep = ep
        self.close = ep.station.direction == "close"
        self.ml = ep.station.ml
        self.pick = np.array(ep.poses(ep.target)[0][:3])
        self.pick[2] -= 0.00035 if not self.close else 0
        if self.close:
            self.turner = ep.station.turner
            self.meet = self.pick.copy()
        else:
            self.turner = "tube_arm" if self.pick[0] < 0 else "cap_arm"
            # Present the lifted tube to the other hand within the shared workspace.
            self.meet = np.array([self.pick[0] * 0.12, self.pick[1] * 0.24, 1.0])
        self.holder = next(role for role in MOUNTS if role != self.turner)
        self.cap_z = CAP_Z[self.ml]
        self.side = self.side_grasp()
        base = MOUNTS[self.turner][0]
        if self.close:
            start = np.array([np.sign(base) * 0.455, -0.29, self.meet[2] + self.cap_z + ep.approach])
        else:
            start = self.pick + [0, 0, self.cap_z + ep.approach]
        self.above = start
        self.top = self.overhead(start)
        if self.close:
            self.top[5] = -4.0
        else:
            # Symmetric jaws permit a half-turn to preserve wrist travel.
            heading = np.deg2rad(ep.rack.yaw_deg) + pi / 2
            tool = self.world(self.turner, self.top)
            delta = atan2(tool[1, 0], tool[0, 0]) - heading
            self.top[5] = 3.0 + ((self.top[5] + delta - 3.0) % pi)

    def world(self, role, q):
        mount = MOUNTS[role]
        m = self.chain.forward(q)
        m[:3] = Rotation.from_quat(mount[3:]).as_matrix() @ m[:3]
        m[:3, 3] += mount[:3]
        return m

    def solve(self, role, pos, rot, q):
        base = MOUNTS[role]
        inv = Rotation.from_quat(base[3:]).as_matrix().T
        goal = np.eye(4)
        goal[:3, :3] = inv @ rot
        goal[:3, 3] = inv @ (pos - np.array(base[:3]))
        return self.chain.solve(goal, q, tolerance=1e-7, iterations=55)

    def _clears_upper_arm(self, q):
        # Work in the upper arm frame. The UR5e shoulder and upper arm capsules
        # have radii 60 and 50 mm. Sweep the wrist and 2F85 back to its base.
        # Sample the wrist and hand axis at roughly 10 mm intervals. An
        # 80 mm envelope covers the fingers and the gaps between samples.
        pose = np.eye(4)
        for origin, _, axis, joint in self.chain.segments:
            if joint in (0, 1, -1):
                continue
            pose = pose @ origin
            pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(q[joint] * axis).as_matrix()
            if joint == 4:
                wrist = pose[:3, 3]
            if joint == 5:
                flange = pose[:3, 3]
                tip = flange + 0.25 * pose[:3, 1]
        points = np.vstack((np.linspace(wrist, flange, 11), np.linspace(flange, tip, 24)))
        shoulder = np.clip(points, [0, -0.10, 0], [0, 0.02, 0])
        arm = np.clip(points, [0, 0, 0], [0, 0, 0.4])
        return (np.linalg.norm(points - shoulder, axis=1).min() > 0.140
                and np.linalg.norm(points - arm, axis=1).min() > 0.130)

    def side_grasp(self):
        pos = self.meet + [0, 0, BODY_Z]
        base = MOUNTS[self.holder]
        az = atan2(pos[1], pos[0] - base[0])
        mount = 0 if base[0] < 0 else -pi / 2
        seed = np.array([3.198, -1.193, 2.772, -1.579, -0.467, -pi / 2])
        seed[0] = (seed[0] + az + 0.049 - mount + pi) % (2 * pi) - pi
        for skew in (33, 50, 70, 90, -50, 110, -90, 135, -120):
            rot = zrot(az + np.deg2rad(skew)) @ np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
            try:
                candidate = self.solve(self.holder, pos, rot, seed)
            except ValueError:
                continue
            if not self.close or self._clears_upper_arm(candidate):
                return candidate
        raise WaypointPlanningError("No clear horizontal tube grasp in reach")

    def overhead(self, pos):
        base = MOUNTS[self.turner]
        mount = 0 if base[0] < 0 else -pi / 2
        az = atan2(pos[1], pos[0] - base[0])
        pan = (az - mount - pi / 2 - 0.35 + pi) % (2 * pi) - pi
        q = np.array([pan, -1.65, 2.0, -1.92, -pi / 2, 0.0])
        return self.solve(self.turner, pos, zrot(pan + pi + mount) @ np.diag([1.0, -1.0, -1.0]), q)


CONTACTS = "sensor/screw/contacts"
PADS = "sensor/screw/pad_contacts"
VELOCITIES = "sensor/screw/part_velocities"
OPEN_CLEARANCE = 0.024
CLOSE_REMAINING_TURN = radians(90)
REQUIRED_THREAD_TURN = tau - CLOSE_REMAINING_TURN
CAP_DIRECTIONS = ("open", "close")
SAMPLE_SLOTS = ("T01", "T02", "T03", "T04")


def _contact_pair(first, second, friction, dimension):
    return {
        "first": first,
        "second": second,
        "friction": friction,
        "condim": dimension,
        "solref": [0.002, 1.0],
        "solimp": [0.9, 0.95, 0.001, 0.5, 2.0],
    }


def _surface(actor, geom):
    return {"actor": actor, "geom": geom}


def _tube_capacity(rng, override=None):
    if override is not None:
        if override not in (15, 50):
            raise ValueError("tube_ml must be 15 or 50")
        return override
    return rng.choice((15, 50))


def _narrow_grip(angle, role):
    # Each 2F85 finger follows the 37 x 44 mm four-bar linkage. The small
    # body and cap radii are 6.2 and 6.1 mm smaller respectively.
    shift = 0.0062 if role == "tube_arm" else 0.0061
    offset = np.arctan2(0.044, 0.037)
    radius = np.hypot(0.037, 0.044)
    closed = np.arccos(np.cos(offset + angle) - shift / radius) - offset
    return np.where(angle > 0.0, np.minimum(closed, 0.8), 0.0)


def _assign_direction(direction, rng):
    if direction == "random":
        return rng.choice(CAP_DIRECTIONS)
    return direction


@task("lab.A_turn_tube_cap", category="laboratory")
class A_TurnTubeCap(BaseLabTask):
    policy_available_entity = (
        "robot/tube_arm",
        "robot/cap_arm",
        "sensor/head_camera",
        "sensor/left_wrist_camera",
        "sensor/right_wrist_camera",
    )
    allow_third_view = False
    settle_seconds = 0.5

    def __init__(
        self,
        *,
        direction="random",
        include_sensors=False,
        solver_options=None,
        servo_decimation=1,
        tube_ml=None,
    ):
        super().__init__(
            observation_keys=LAB_OBSERVATION_KEYS,
            include_sensors=include_sensors,
        )
        if direction not in ("random", *CAP_DIRECTIONS):
            raise ValueError(f"Unknown cap operation: {direction!r}")
        if type(servo_decimation) is not int or servo_decimation < 1:
            raise ValueError("servo_decimation must be a positive integer")
        self.servo_decimation = servo_decimation
        self.requested_direction = direction
        self.requested_ml = tube_ml
        self.solver_options = {
            "jacobian": "sparse",
            "noslip_iterations": 0,
            "nconmax": 1024,
            "njmax": 4096,
            **(solver_options or {}),
        }
        self.include_sensors = include_sensors
        self.cfg.observation_keys.extend((CONTACTS, VELOCITIES, "robot/*/target_qpos"))
        self.window = SettlingWindow(self.cfg, self.settle_seconds)
        self.turn_history = {}

    def create_session(self, world, **options):
        # Keep the physical margin and explicit contact pairs. A 10 mm
        # inactive shell otherwise spans several rack holes and thread teeth.
        world.cfg.sim.physics.default_shape_cfg.gap = 0.0
        # Keep contact control at the physical rate, independent of video cadence.
        if hasattr(self, "servo_decimation"):
            self.cfg.decimation = world.cfg.decimation = self.servo_decimation
            self.window = SettlingWindow(self.cfg)
        return super().create_session(world, **options)

    def configure_world(self, cfg):
        super().configure_world(cfg)
        cfg.decimation = self.servo_decimation
        if len(self.episode_ids) != 1:
            raise ValueError("The cap station needs one World per episode")

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        self.window.clear(session.env_ids)
        for env in session.env_ids:
            self.turn_history.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        self.cache = TemporaryDirectory(prefix="lab-cap-station-")
        declare_lab_workbench(self, self.cache.name, fixtures=False)

    def resample_episode(self, rng, layout):
        direction = _assign_direction(self.requested_direction, rng)
        ml = _tube_capacity(rng, self.requested_ml)
        setup = station(rng, direction, ml)
        ep = draw_episode(rng, setup)
        self._declare_station(ep, layout, tuple(sample_ink(rng) for _ in SAMPLE_SLOTS))
        return ep

    def _declare_station(self, ep, layout, inks):
        # The build hook runs before native cloning and solver construction.
        # Reset joints, pad contacts and sample poses must use the same draw.
        self.direction = ep.station.direction
        self.tube_ml = ep.station.ml
        solver = self.env_builder.world.cfg.sim.physics.solver_cfg
        solver.implicit_free_bodies = self.solver_options.get(
            "implicit_free_bodies", self.direction == "close"
        )
        root = self.asset_resources.assets_root / "embodiments" / self.robot_name
        self.motion = CapInitialPosture(root, ep)
        self.identity = SAMPLE_SLOTS[ep.target]
        self.tube, self.cap = f"tube_{self.identity}", f"cap_{self.identity}"
        self.thread_column = 2 * ep.target
        self.large_spare = "tube_T04" if ep.target != 3 else "tube_T03"
        finger_paths = self._declare_arms(root)
        self._declare_samples(ep, layout, finger_paths, inks)
        self._declare_readback(finger_paths)
        if self.include_sensors:
            self._declare_cameras()

    def _declare_arms(self, root):
        from roboevolve.scene.sensor.sensors.camera import look_at_offset

        joints = json.loads((root / "asset.json").read_text())["name_map"]["joints"]
        finger_paths = {}
        for role, mount in MOUNTS.items():
            name = "left_wrist_camera" if role == "tube_arm" else "right_wrist_camera"
            cfg = self.arm_config(role, mount, cache_dir=self.cache.name, wrist_camera=name)
            if self.include_sensors:
                camera = cfg.sensors[name]
                if role == self.motion.holder:
                    # The stock wrist offset puts the camera below the bench in the side grasp.
                    camera = camera.replace(offset=look_at_offset((-0.115, 0.11, 0.09), (-0.04, 0.255, 0.0)))
                cfg = replace(cfg, sensor_cfgs={name: camera})
                key = f"sensor/{name}/rgb"
                self.cfg.observation_keys.append(key)
            holding = role == self.motion.holder
            q = self.motion.side if holding else self.motion.top
            initial = dict(zip(JOINTS, q, strict=True))
            if holding and self.direction == "close":
                angle = 0.56883 if self.tube_ml == 50 else float(_narrow_grip(0.56883, role="tube_arm"))
                for side in ("left", "right"):
                    for link, value in (
                        ("driver", angle),
                        ("coupler", 0.0),
                        ("spring_link", angle - 0.0058),
                        ("follower", 0.005 - angle),
                    ):
                        initial[f"2f85:{side}_{link}_joint"] = value
            cfg.native_cfg.init_state.joint_pos.update(
                {joints[key].rsplit("/", 1)[-1]: float(value) for key, value in initial.items()}
            )
            self.create_robot(cfg)
            finger_paths[role] = ur5e_pad_paths(self.asset_resources, robot=role)
        return finger_paths

    def _declare_samples(self, ep, layout, finger_paths, inks):
        rack = ep.rack
        layout.actor(
            "source_rack",
            "rigid",
            "autobio_tube_rack/0",
            (*rack.rack_center, *_yaw_quat(rack.yaw_deg)),
            configure_prim=FIXED_RACK,
        )
        root = self.asset_resources.assets_root / "objects/rigid/tube"
        for i, (slot, ml) in enumerate(zip(SAMPLE_SLOTS, TUBE_ML, strict=True)):
            tube = "tube_" + slot
            target = slot == self.identity
            group = "screw" if target else "screw_" + slot
            pairs = [
                _contact_pair(
                    _surface(f"cap_{other}", "nut"),
                    _surface(tube, geom),
                    [friction, 1.0, 0.005, 0.0001, 0.0001],
                    3,
                )
                for other in SAMPLE_SLOTS
                for geom, friction in (("bolt", 1.0), ("body_cyl", 0.25))
            ]
            if target:
                for role, part, collider in (
                    (self.motion.holder, tube, "body_cyl"),
                    (self.motion.turner, self.cap, "cap_cyl"),
                ):
                    pairs.extend(
                        _contact_pair(
                            {"path": path},
                            _surface(part, collider),
                            [1.0, 1.0, 0.01, 0.0005, 0.0005],
                            4,
                        )
                        for paths in finger_paths[role].values()
                        for path in paths
                    )
            labels = threaded_labels(root, ml, rack.labels[i], rack.dates[i], rack.experiments[i], inks[i])
            for kind, name, pose, visual in zip(
                ("body", "cap"), (tube, "cap_" + slot), ep.poses(i), labels, strict=True
            ):
                info = self.asset_resources.describe_actor(
                    "rigid", f"autobio_centrifuge_tube_{ml}ml_{kind}/0"
                )
                mech = info.metadata["mechanisms"]
                if name == self.tube:
                    (thread,) = mech["threads"]
                    self.thread_pitch = float(thread["pitch"])
                    self.thread_span = self.thread_pitch * (thread["high"] - thread["low"])
                    self.thread_radius = float(thread["radius"])
                if name == self.cap:
                    self.nut_height = mech["threads"][0]["position"][2]
                configure = partial(
                    configure_threaded_sample,
                    mechanisms=mech,
                    contact_pairs={group: pairs} if kind == "body" else None,
                    markers=(),
                )
                # Mating thread surfaces and preloaded pads intentionally touch.
                exclude = (tube,) if kind == "cap" else ()
                if name == self.tube and self.direction == "close":
                    exclude = (self.motion.holder,)
                layout.actor(
                    name,
                    "rigid",
                    info.path / "object.usd",
                    pose,
                    configure_prim=configure,
                    visual=visual,
                    collision_exclusions=exclude,
                )

    def _declare_readback(self, finger_paths):
        cfg = TubeContactSensorCfg(self.identity, finger_paths, contact_group="screw")
        columns = cfg.columns
        self.tube_pads = [columns[f"{self.motion.holder}/{side}/tube"] for side in ("left", "right")]
        self.cap_pads = [columns[f"{self.motion.turner}/{side}/cap"] for side in ("left", "right")]
        self.cfg.observation_keys.append(PADS)
        self.create_sensor(cfg.sensor("screw"))

    def _declare_cameras(self):
        # Same fixed front view and rack-local closeup as A1.
        for name, parent, eye, target, fovy in (
            (
                "head_camera",
                None,
                (0.0, -1.46, BENCH_HEIGHT + 0.626),
                (0.0, -0.26, BENCH_HEIGHT + 0.285),
                50.0,
            ),
            (
                "pick_row_camera",
                "source_rack",
                (0.0, -0.285, 0.142),
                (0.0, 0.0, 0.062),
                38.0,
            ),
        ):
            self.add_camera(
                name,
                eye=eye,
                target=target,
                fovy=fovy,
                parent=parent,
                width=640,
                height=480,
                data_types=("rgb",),
                far=15.0,
            )
            self.cfg.observation_keys.append(f"sensor/{name}/rgb")

    @property
    def label(self):
        return str(self.episodes[0].rack.labels[self.episodes[0].target])

    def instruction(self, env_id: int) -> str:
        ep = self.episodes[env_id]
        number = ep.rack.labels[ep.target]
        if self.direction == "open":
            return (
                f"Take tube number {number} completely out of the rack. Hold the body and cap in separate hands, "
                "keep both upright, unscrew the cap and lift it clear. Hold both parts steady."
            )
        return (
            f"Seal tube number {number} with its loosely fitted cap. Keep both the tube and cap upright, "
            "align the cap and tighten it. Hold the sealed tube steady."
        )


    def _measure(self, observation):
        return TubeCapState.read(observation, self.tube, self.cap, CONTACTS, self.thread_column, VELOCITIES)

    def _thread_gap(self, sample):
        axis = sample.relative[:, :, 2]
        return sample.offset + self.nut_height * (axis - axis.new_tensor([0, 0, 1]))

    def _track_turn(self, observation, retained, sample, gap):
        r = sample.relative
        yaw = torch.atan2(r[:, 1, 0] - r[:, 0, 1], r[:, 0, 0] + r[:, 1, 1])
        step = observation.metadata["revision"]
        episodes = observation.metadata["episode_ids"]
        for env_id, retained_now, engaged_now, angle, axial in zip(
            observation.env_ids,
            retained.tolist(),
            sample.engaged.tolist(),
            yaw.tolist(),
            gap[:, 2].tolist(),
            strict=True,
        ):
            episode = episodes[env_id]
            prior = self.turn_history.get(env_id)
            current = ThreadMotion(
                episode,
                step,
                retained_now,
                engaged_now,
                angle,
                axial,
                anchored=retained_now and engaged_now,
            )
            if retained_now and prior and prior.retained and prior.episode == episode and step >= prior.step:
                if step == prior.step:
                    continue  # process and step checks can share an observation
                if prior.anchored:
                    current = self._advance_thread(prior, current)
            same = prior is not None and prior.episode == episode and step >= prior.step
            self.turn_history[env_id] = replace(
                current,
                best=max(current.peak, prior.best if same else 0.0),
            )

    def _advance_thread(self, prior, current):
        # Only confirm travel between two actual thread contacts. During a
        # dropout, unwrap the yaw but retain the last confirmed axial position.
        delta = (current.yaw - prior.yaw + torch.pi) % tau - torch.pi
        pending = prior.pending + delta
        dz = prior.axial - current.axial
        if not (prior.engaged and current.engaged):
            # Across a gap longer than half a turn we cannot identify the
            # same thread flank. A lifted or freely spun lid must re-engage.
            if abs(pending) >= tau / 2 or abs(dz) >= self.thread_pitch / 2:
                return current
        if not current.engaged:
            return replace(
                prior,
                step=current.step,
                engaged=False,
                yaw=current.yaw,
                pending=pending,
            )
        turn = prior.turn + pending
        advance = prior.advance + dz
        sign = 1 if self.direction == "open" else -1
        ratio = min(
            sign * turn / REQUIRED_THREAD_TURN,
            -sign * advance * tau / (self.thread_pitch * REQUIRED_THREAD_TURN),
        )
        # Confirm rotation and advance together within this engagement.
        peak = max(prior.peak, min(1.0, ratio))
        return replace(current, turn=turn, advance=advance, peak=peak)

    def _thread_progress(self, observation):
        progress = []
        for env_id in observation.env_ids:
            motion = self.turn_history.get(env_id)
            same = motion and motion.episode == observation.metadata["episode_ids"][env_id]
            progress.append(motion.best if same else 0.0)
        return progress

    def _opening_turn_bonus(self, observation):
        return [int(30 * progress) for progress in self._thread_progress(observation)]

    def _outside_rack(self, observation, sample):
        rack = Pose(observation.read("actor/source_rack/pose").to(sample.tube.p))
        local = (rack.R.transpose(1, 2) @ (sample.tube.p - rack.p).unsqueeze(-1)).squeeze(-1)
        return (local[:, 2] > RACK_RIM) | (local[:, 0].abs() > 0.120) | (local[:, 1].abs() > 0.066)

    def _opening_stage(self, observation, *, current):
        sample = self._measure(observation)
        outside = self._outside_rack(observation, sample)
        self._track_turn(observation, outside & sample.upright, sample, self._thread_gap(sample))
        stages = []
        for env in observation.env_ids:
            motion = self.turn_history[env]
            if motion.best >= 1.0:
                stages.append("lift")
            elif motion.best > 0 and current != "turn":
                stages.append("turn")
            else:
                stages.append(None)
        return stages

    def _opening_clear(self, observation, sample):
        return (
            self._outside_rack(observation, sample)
            & sample.upright
            & ~sample.engaged
            & (sample.offset.norm(dim=1) > OPEN_CLEARANCE)
            & (sample.tube.p[:, 2] > BENCH_HEIGHT + 0.005)
            & (sample.cap.p[:, 2] > BENCH_HEIGHT + 0.005)
        )

    def _opening_lifted(self, observation):
        sample = self._measure(observation)
        return self._opening_clear(observation, sample) & (sample.offset[:, 2] > OPEN_CLEARANCE)

    def _opening_stable(self, observation):
        sample = self._measure(observation)
        return self.window.observe(observation, self._opening_clear(observation, sample) & sample.steady)

    def _closing_achievement(self, observation):
        sample = self._measure(observation)
        aligned = sample.upright & (sample.relative[:, 2, 2] > UPRIGHT_COSINE)
        gap = self._thread_gap(sample)
        axial = gap[:, 2].abs()
        radial = gap[:, :2].norm(dim=1)
        retained = aligned & (axial <= self.thread_span) & (radial <= self.thread_radius)
        self._track_turn(observation, retained, sample, gap)
        progress = axial.new_tensor(self._thread_progress(observation))
        closed = retained & (radial < 0.0012) & (axial <= self.thread_pitch * (CLOSE_REMAINING_TURN / tau))
        # An old peak earns process points but cannot seat a detached cap.
        confirmed = []
        for env_id, fits in zip(observation.env_ids, closed.tolist(), strict=True):
            motion = self.turn_history[env_id]
            seated = (
                fits
                and motion.peak >= 1.0
                and (motion.engaged or motion.seated)
                and -(motion.turn + motion.pending) >= REQUIRED_THREAD_TURN - CLOSE_REMAINING_TURN
            )
            self.turn_history[env_id] = replace(motion, seated=seated)
            confirmed.append(seated)
        seated = closed.new_tensor(confirmed)
        # Eliminate round-off at integer scores after subtracting two world heights.
        points = torch.floor(60 * progress + 1e-10)
        elevated = sample.tube.p[:, 2] > BENCH_HEIGHT + 0.005
        return points + 20 * seated, seated & sample.steady & elevated

    def _closing_stable(self, observation):
        _, stable = self._closing_achievement(observation)
        return self.window.observe(observation, stable)

    @cached_property
    def check(self):
        if self.direction == "open":
            return Check(
                name=self.task_name,
                initial_state="grasp",
                process_check_score=70,
                step_check_score=30,
                step_check=lambda obs: StepCheckResult(points=self._opening_turn_bonus(obs)),
                process_nodes=(
                    CheckNode(
                        "grasp",
                        score=0,
                        targets=("turn", "lift"),
                        transition=partial(self._opening_stage, current="grasp"),
                    ),
                    CheckNode(
                        "turn",
                        score=20,
                        targets=("lift",),
                        transition=partial(self._opening_stage, current="turn"),
                    ),
                    CheckNode(
                        "lift",
                        score=20,
                        progress=0.2,
                        transitions={FINISH: self._opening_stable, "hold": self._opening_lifted},
                    ),
                    CheckNode(
                        "hold",
                        score=50,
                        progress=0.5,
                        transitions={FINISH: self._opening_stable},
                    ),
                    CheckNode(FINISH, score=70, progress=0.7, success=True),
                ),
            )
        return Check(
            name=self.task_name,
            initial_state="operate",
            process_check_score=20,
            step_check_score=80,
            step_check=lambda obs: StepCheckResult(points=self._closing_achievement(obs)[0]),
            process_nodes=(
                CheckNode("operate", score=0, transitions={FINISH: self._closing_stable}),
                CheckNode(FINISH, score=20, progress=0.2, success=True),
            ),
        )
