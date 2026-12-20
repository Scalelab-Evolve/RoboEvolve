"""Load sealed tubes and start the original 5430 centrifuge."""

import json
from dataclasses import dataclass, field
from functools import cached_property, partial
from math import pi

import torch

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset
from roboevolve.scene.actor.actors.articulation import ArticulationActor, ArticulationCfg
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import INSTRUMENT_ARM_POSE, LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    BENCH_HEIGHT,
    configure_threaded_sample,
    planar_pose,
    sample_plate_pose,
    sample_prints,
    with_label,
)

LID = "j00_lid_hinge"
ROTOR = "j01_rotor_spin"
PANEL_GUIDE = "centrifuge-5430-controls.png"
HOLES = 30
HOLD = 0.5
DEPTH = 0.030
PRESS_FORCE = 0.5
TARGET_SPEED = 2.0
CENTRIFUGE_POSITION = (-0.060, 0.055, BENCH_HEIGHT)
CENTRIFUGE_X = (-0.110, -0.060)
CENTRIFUGE_YAW = (-42.0, -24.0)
# At 30 degrees the 197 x 72 mm plate extends 80.5 mm toward the desk edge at Y=-440 mm.
RACK_CENTER = (0.280, -0.2875, BENCH_HEIGHT + 0.011)
RACK_JITTER = (0.130, 0.0625)
MAX_YAW_DEG = 30.0


# fmt: on


def balanced(slots, tolerance):
    """Test cyclic order and distance from a freely rotated equal spacing pattern."""
    if len(slots) not in (2, 3) or any(slot < 0 for slot in slots) or len(set(slots)) != len(slots):
        return False
    steps = [(slot - slots[0]) % HOLES for slot in slots]
    if steps != sorted(steps):
        return False
    offsets = [round(HOLES * index / len(slots)) for index in range(len(slots))]
    return any(
        all(
            abs((slot - origin - offset + HOLES // 2) % HOLES - HOLES // 2) <= tolerance
            for slot, offset in zip(slots, offsets, strict=True)
        )
        for origin in range(HOLES)
    )


@dataclass
class _Cycle:
    wanted: tuple
    slots: list = field(init=False)
    elapsed: list = field(init=False)
    stable: set = field(default_factory=set)
    accepted: list = field(default_factory=list)
    grasped: set = field(default_factory=set)
    lid_elapsed: float = 0.0
    rotation_elapsed: float = 0.0
    armed: bool = False
    press_eligible: bool = False
    released: bool = False
    release_elapsed: float = 0.0
    press_elapsed: float = 0.0
    events: int = 0
    running: bool = False
    score: float = 0.0
    success: bool = False

    def __post_init__(self):
        self.slots = [-1] * len(self.wanted)
        self.elapsed = [0.0] * len(self.wanted)

    def update(self, dt, slots, lifted, lid_locked, rotor_velocity, force, events, tolerance):
        tube_count = len(self.wanted)
        prior_armed = self.armed
        previous_stable = self.stable
        for n, slot in enumerate(slots):
            self.elapsed[n] = self.elapsed[n] + dt if slot >= 0 and slot == self.slots[n] else 0.0
        self.slots = slots
        self.stable = {n for n, t in enumerate(self.elapsed) if t + 1e-9 >= HOLD}
        # A temporary loss of support should not erase later, correctly ordered insertions.
        if len(self.accepted) < tube_count:
            n = self.wanted[len(self.accepted)]
            if lifted[n]:
                self.grasped.add(n)
            if n in self.stable - previous_stable:
                self.accepted.append(n)

        even = len(self.stable) == tube_count and balanced([slots[n] for n in self.wanted], tolerance)
        self.lid_elapsed = self.lid_elapsed + dt if lid_locked else 0.0
        closed = self.lid_elapsed + 1e-9 >= HOLD
        ready = len(self.accepted) == tube_count and even and closed
        self.armed = ready and (self.running or abs(rotor_velocity) < 0.12)
        new_event = events > self.events
        self.events = events
        self.release_elapsed = self.release_elapsed + dt if force < 0.1 else 0.0
        if self.release_elapsed + 1e-9 >= 0.10:
            self.released = True
            self.press_eligible = False
        if force <= PRESS_FORCE:
            # An intermittent contact restarts the hold timer. Only a full
            # release ends this press and permits another one.
            self.press_elapsed = 0.0
        else:
            if self.released:
                self.released, self.press_eligible = False, prior_armed and self.armed
            self.press_elapsed += dt
        self.press_eligible &= self.armed

        previous_running = self.running
        if not ready:
            self.running = False
        elif new_event and self.press_eligible and self.press_elapsed + 1e-9 >= 0.18:
            self.running, self.press_eligible = True, False
        moving = self.running and previous_running and rotor_velocity >= TARGET_SPEED * 0.45
        self.rotation_elapsed = self.rotation_elapsed + dt if moving else 0.0
        self.success = self.rotation_elapsed + 1e-9 >= HOLD
        grasp_score = 5 * len(self.grasped.difference(self.accepted))
        load_score = 90 * len(self.stable.intersection(self.accepted)) / tube_count
        self.score = grasp_score + load_score + 4 * even + 3 * closed + 3 * self.success
        return self.running != previous_running


class _Centrifuge(ArticulationActor):
    """Update the centrifuge after the native touch and lock kernels have stepped."""

    def reset(self, env_ids=None):
        super().reset(env_ids)
        task = self.cfg.metadata["task"]()
        ids = self._ids(env_ids)
        for env in ids:
            task.cycles[env] = _Cycle(task.orders[env])
        self.set_target_qvel(0.0, ids, joint_names=ROTOR)

    def update(self, dt=0.0):
        super().update(dt)
        if dt <= 0.0:
            return
        task = self.cfg.metadata["task"]()
        world = task.env_builder.world
        actors = world.actor_manager
        # All transforms here use env coordinates, including the live moving holes.
        rotor_frame = self.get_link_poses("rotor", frame="env").to_transformation_matrix()
        if not hasattr(self, "slot_frames"):
            self.slot_frames = task.slot_frames.to(rotor_frame)
        frames = rotor_frame[:, None] @ self.slot_frames
        axes = frames[..., :3, 2]
        seats = frames[..., :3, 3] - DEPTH * axes
        samples = [actors.get(name) for name in task.tubes]
        poses = [sample.get_poses(frame="env") for sample in samples]
        pivots = torch.stack([pose.p for pose in poses], dim=1)
        up = torch.stack([pose.R[:, :, 2] for pose in poses], dim=1)
        difference = pivots[:, :, None] - seats[:, None]
        depth = (difference * axes[:, None]).sum(-1)
        radial = (difference - depth[..., None] * axes[:, None]).norm(dim=-1)
        alignment = (up[:, :, None] * axes[:, None]).sum(-1)
        # Require actual rotor support in addition to axial and radial overlap.
        insertion = DEPTH - depth
        valid_hole = (radial < 0.0045) & (insertion >= 0.018) & (insertion <= 0.040) & (alignment > 0.93)
        slot = radial.masked_fill(~valid_hole, torch.inf).argmin(-1)
        valid = valid_hole.any(-1)
        q = self.get_qpos()
        v = self.get_qvel()
        lid_id, rotor_id = [self.joint_names.index(name) for name in (LID, ROTOR)]
        velocities = torch.stack([sample.get_velocity()[:, :3].norm(dim=-1) for sample in samples], dim=1)
        valid &= (velocities < 0.04) | (v[:, rotor_id].abs()[:, None] > 0.35)
        supported = self._rotor_support(task)
        # Keep contact evidence only for an uninterrupted fit in this exact slot.
        previous = torch.as_tensor([cycle.slots for cycle in task.cycles], device=slot.device)
        valid &= supported | (previous == slot)
        # The tube origin is at its base. Account for tilt so the whole tube clears the rack rim.
        vertical = up[..., 2]
        radial_drop = 0.0075 * (1.0 - vertical.square()).clamp_min(0.0).sqrt()
        tube_bottom = pivots[..., 2] + (0.045 * vertical).clamp_max(0.0) - radial_drop
        lifted = (tube_bottom > task.rack_top) & ~valid_hole.any(-1)
        slots = torch.where(valid, slot, -1).tolist()
        lid_geometry = ((q[:, lid_id] - task.closed).abs() <= task.lid_tolerance) & (
            v[:, lid_id].abs() < 0.05
        )
        extensions = world.engine.physics.sim.physics_manager._solver.extensions
        touch = extensions.tensors(self.name)
        forces, counts = touch["button_force"][:, 0].tolist(), touch["button_events"][:, 0].tolist()
        locks = touch["locks"][:, 0].bool().tolist()
        for env, (holes, picked, geom, lock, speed, force, count) in enumerate(
            zip(
                slots,
                lifted.tolist(),
                lid_geometry.tolist(),
                locks,
                v[:, rotor_id].tolist(),
                forces,
                counts,
                strict=True,
            )
        ):
            cycle = task.cycles[env]
            if cycle.update(dt, holes, picked, geom and lock, speed, force, count, task.hole_tolerance):
                self.set_target_qvel(TARGET_SPEED if cycle.running else 0.0, (env,), joint_names=ROTOR)

    def _rotor_support(self, task):
        """Read native support for each tube in the rotor."""
        import warp as wp

        solver = task.env_builder.world.engine.physics.sim.physics_manager._solver
        ext = solver.extensions
        if getattr(self, "contact_source", None) is not ext:
            model = solver.mj_model
            ids = model.geom_bodyid
            labels = [model.body(n).name for n in range(model.nbody)]
            body = [
                next(i for i, name in enumerate(labels) if name.endswith((f"_{tube}", f"_{tube}_RigidBody")))
                for tube in task.tubes
            ]
            rotor = next(
                i
                for i, name in enumerate(labels)
                if "/centrifuge/" in name.replace("_", "/") and name.endswith("_rotor")
            )
            device = self.device
            self.contact_tubes = torch.stack([torch.as_tensor(ids == index, device=device) for index in body])
            self.contact_surfaces = torch.as_tensor(ids == rotor, device=device)
            self.contact_rows = torch.arange(ext.contact_capacity, device=device)
            self.contact_source = ext
        geoms = wp.to_torch(ext.contact.geom).long()
        a, b = geoms.clamp(0, self.contact_surfaces.numel() - 1).unbind(-1)
        world = wp.to_torch(ext.contact.worldid).long()
        env = world.clamp(0, ext.nworld - 1)
        contact = (
            (self.contact_rows < wp.to_torch(ext.contact_count)[0])
            & (env == world)
            & wp.to_torch(ext.contact_valid)[env]
            & (geoms >= 0).all(dim=1)
            & (wp.to_torch(ext.contact.efc_address)[:, 0] >= 0)
            & (wp.to_torch(ext.contact.dist) <= 0.001)
        )
        first, second = self.contact_tubes[:, a], self.contact_tubes[:, b]
        hits = contact & ((first & self.contact_surfaces[b]) | (second & self.contact_surfaces[a]))
        counts = torch.zeros((len(task.tubes), ext.nworld), dtype=torch.int32, device=self.device)
        counts.scatter_add_(1, env.expand_as(hits), hits.int())
        return (counts > 0).T


@task("lab.B_load_balanced_centrifuge", category="laboratory")
class B_LoadBalancedCentrifuge(BaseLabTask):
    resource_workspace_directory = "resources"
    """Use the fixed original rotor and sealed 1.5 mL tubes."""

    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/wrist_camera",
    )
    default_robot_pose = INSTRUMENT_ARM_POSE

    def __init__(self, *, tube_count=None, hole_tolerance=2, solver_options=None, **options):
        options.setdefault("observation_keys", LAB_OBSERVATION_KEYS)
        super().__init__(**options)
        if tube_count is not None and (type(tube_count) is not int or tube_count not in (2, 3)):
            raise ValueError("Tube count must be two or three")
        self.tube_count = tube_count
        if type(hole_tolerance) is not int or hole_tolerance not in (1, 2):
            raise ValueError("Hole tolerance must be one or two holes")
        self.hole_tolerance = hole_tolerance
        self.solver_options = {
            "jacobian": "sparse",
            "noslip_iterations": 0,
            "implicit_free_bodies": True,
            **(solver_options or {}),
        }

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.cfg.observation_keys.append("scene/env_origin/world")

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.cycles[env] = _Cycle(self.orders[env])
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        self.add_lab_table()
        self.add_arm("robot", self.default_robot_pose)
        self.add_instrument_camera()

    def resample_episode(self, rng, layout):
        rack_pose = sample_plate_pose(rng, RACK_CENTER, RACK_JITTER, MAX_YAW_DEG)
        x, yaw = rng.uniform(*CENTRIFUGE_X), rng.uniform(*CENTRIFUGE_YAW)
        centrifuge_pose = planar_pose((x, *CENTRIFUGE_POSITION[1:]), yaw)
        count = self.tube_count if self.tube_count is not None else rng.randint(2, 3)
        priority = tuple(rng.sample(range(3), 3))
        labels = sample_prints(self, rng, [(f"tube_{n}", None, 1.5, n) for n in range(1, count + 1)])
        return rack_pose, priority, centrifuge_pose, count, labels

    def build_station(self):
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg as NativeArticulationCfg
        from isaaclab.sim import UsdFileCfg
        from pxr import UsdPhysics

        from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        rack_pose, _, self.centrifuge_pose, count, labels = self.episodes[0]
        self.prints, self.sample_visuals = labels
        # Native clones share the first station's tube count and actor set.
        self.orders = [tuple(i for i in ep[1] if i < count) for ep in self.episodes]
        self.tubes = tuple(f"tube_{n + 1}" for n in range(count))
        self.rack_slots = (0, 2) if count == 2 else (0, 1, 2)
        self.cycles = [_Cycle(order) for order in self.orders]
        info = self.asset_resources.describe_actor("articulation", "autobio_centrifuge_5430/0")
        meta = json.loads((info.path / "metadata.json").read_text())
        self.slot_frames = torch.tensor([point["matrix"] for point in meta["points"]["functional"][1:]])
        (lock,) = meta["mechanisms"]["locks"]
        start = torch.eye(4)
        normal = torch.nn.functional.normalize(torch.tensor((0.00602, -0.88055, 0.47396)), dim=0)
        right = torch.nn.functional.normalize(
            torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), normal), dim=0
        )
        start[:3, :3] = torch.stack((right, torch.linalg.cross(normal, right), normal), dim=1)
        # START/STOP projected onto the front panel in the body frame.
        start[:3, 3] = torch.tensor((0.096059, -0.198347, 0.177189))
        start = start.tolist()
        mechanisms = {
            **meta["mechanisms"],
            "buttons": [
                {
                    "link": "body",
                    "name": "START_STOP",
                    "matrix": start,
                    "radius": 0.010,
                    "threshold": PRESS_FORCE,
                    "repeat_s": 0.20,
                }
            ],
        }
        points = {
            "functional": [
                *meta["points"]["functional"],
                {"base": "body", "name": "START_STOP", "matrix": start},
            ]
        }
        self.closed, self.lid_tolerance = lock["closed_position"], lock["tolerance"]
        self.opened = info.joint("lid_hinge")["limits"][1] - 1e-5
        initial = {LID: self.opened, ROTOR: 0.0}
        pose = Pose(self.centrifuge_pose, device="cpu")

        def configure(prim, stage):
            configure_asset(prim, stage, mechanisms=mechanisms, initial_qpos=initial)
            joint = stage.GetPrimAtPath(prim.GetPath().AppendPath("Geometry/body/rotor/j01_rotor_spin"))
            drive = UsdPhysics.DriveAPI.Apply(joint, "angular")
            drive.CreateTypeAttr("force")
            drive.CreateTargetVelocityAttr(0.0)
            drive.CreateStiffnessAttr(0.0)
            drive.CreateDampingAttr(0.15 * pi / 180)
            drive.CreateMaxForceAttr(0.6)

        native = NativeArticulationCfg(
            prim_path="{ENV_REGEX_NS}/centrifuge",
            spawn=UsdFileCfg(usd_path=str(info.path / "object.usd"), fix_root_link=True),
            init_state=NativeArticulationCfg.InitialStateCfg(joint_pos=initial),
            actuators={
                "rotor": ImplicitActuatorCfg(
                    joint_names_expr=[ROTOR], stiffness=0.0, damping=0.15, effort_limit_sim=0.6
                )
            },
        )
        self.create_actor(
            ArticulationCfg(
                name="centrifuge",
                prim_path=native.prim_path,
                actor_type=_Centrifuge,
                pose=pose,
                frame="env",
                asset_path=info.path / "object.usd",
                native_cfg=native,
                points=points,
                fix_root_link=True,
                initial_qpos=initial,
                configure_prim=configure,
                metadata={"task": lambda: self, "source_prim_path": meta["source_prim_path"]},
            )
        )
        for name, fields in (("start_key", ("button_force", "button_events")), ("lid_lock", ("locks",))):
            sensor = MechanismSensorCfg(prim_path=native.prim_path, owner="centrifuge", output_fields=fields)
            self.create_sensor(SensorCfg(name=name, native_cfg=sensor, wrapper=sensor))
            keys = [f"sensor/{name}/{key}" for key in fields]
            self.cfg.observation_keys.extend(keys)

        rack = self.sample_plate("tube_rack", rack_pose)
        self.nominal_seats = {}
        rack_site = rack.metadata["points"]["functional"][0]["matrix"]
        well_depth = rack.model["autobio"]["sites"]["centrifuge_plate-0"]["user"][-1]
        self.rack_top = rack_pose[2] + rack_site[2][3] + well_depth
        tube = self.asset_resources.describe_actor("rigid", "autobio_centrifuge_tube_1p5ml/0")
        rack_matrix = Pose(rack_pose, device="cpu").to_transformation_matrix()
        for n, (name, rack_slot) in enumerate(zip(self.tubes, self.rack_slots, strict=True)):
            site = rack_matrix.new_tensor(rack_site)
            # The native 60-well plate has 12 columns at 16.2 mm pitch.
            site[0, 3] += 4 * rack_slot * 0.0162
            self.nominal_seats[name] = (0.31 + float(site[0, 3]), -0.31 + float(site[1, 3]))
            start = Pose.from_matrix(rack_matrix @ site)
            # The tube starts inside a round well; the layout box includes the wider cap.
            self.create_actor(
                name,
                actor_type="rigid",
                ref_or_path=tube.path / "object.usd",
                pose=start,
                frame="env",
                source_prim_path=tube.metadata["source_prim_path"],
                configure_prim=with_label(
                    self.sample_visuals[name],
                    partial(configure_threaded_sample, mechanisms={}, contact_pairs=None, markers=()),
                ),
            )

    def resource(self, env_id):
        return [PANEL_GUIDE]

    def instruction(self, env_id: int) -> str:
        indices = self.orders[env_id]
        order = ", ".join(str(i + 1) for i in indices)
        layout = (
            "Place the two tubes in opposite holes."
            if len(indices) == 2
            else "Place the three tubes evenly spaced in the same counterclockwise order as viewed from above."
        )
        return (
            f"Load the sealed tubes into the centrifuge in the order {order}. "
            f"{layout} The starting hole is unrestricted. Each tube may be within {self.hole_tolerance} "
            "holes of its ideal hole. Once the tubes are stable, close and lock the lid, then press START/STOP. "
            "Keep the tubes seated and the lid closed until the rotor turns steadily. "
            f"The panel guide is at resources/{PANEL_GUIDE}."
        )


    def _finished(self, obs):
        return [self.cycles[env].success for env in obs.env_ids]

    def _scores(self, obs):
        return torch.tensor([self.cycles[env].score for env in obs.env_ids])

    @cached_property
    def check(self):
        return Check(
            name=self.task_name,
            initial_state="load",
            process_check_score=0,
            step_check_score=100,
            step_check=lambda obs: StepCheckResult(points=self._scores(obs)),
            process_nodes=(
                CheckNode("load", score=0, transitions={FINISH: self._finished}),
                CheckNode(FINISH, score=0, success=True),
            ),
        )
