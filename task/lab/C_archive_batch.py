"""Archive one mixed batch at the fixed two-UR5e station."""

import json
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import torch

from plugin.check import FINISH, Check, CheckNode, StepCheckResult
from roboevolve.engine.physics.mujoco_autobio.assets import configure_asset
from roboevolve.scene.sensor import TubeContactSensor
from roboevolve.utils.pose import Pose
from task.registry import task

from .base_lab_task import LAB_OBSERVATION_KEYS, BaseLabTask
from .common import (
    Tightening,
    axial_twist,
    configure_threaded_sample,
    declare_lab_workbench,
    number_marker,
    thread_offset,
    ur5e_pad_paths,
)

HOLD_STEPS = 250
LID = "j00_lid_hinge"
LEVER = "j01_lid_lever"
CYCLER = (-.06, .27, .824)
STRIP_ARCHIVE = (-.135, -.190, .836)
WORK_POSITION = (-.048, -.120, .830)
MOUNTS = {
    "tube_arm": (-.4, 0., .824, 0., 0., 0., 1.),
    "cap_arm": (.4, 0., .824, 0., 0., -(2**-.5), 2**-.5),
}
TARGET_RACK = ((.128, -.308, .830), (.200, -.308, .830), (.272, -.308, .830))
TUBE_ORIGINS = ((-.282, -.308, .830), (-.138, -.308, .830), (-.282, -.272, .830), (-.138, -.272, .830))
CAP_ORIGINS = ((.239, -.18, .7258), (.30, -.18, .7258), (.361, -.18, .7258), (.239, -.118, .7258))
STRIP_SEATS = tuple((CYCLER[0] + dx, CYCLER[1] - .036, CYCLER[2] + .191) for dx in (-.062, .062))
PALETTE = ((.19, .66, .70), (.86, .46, .14))
SAMPLES = ("T01", "T02", "T03", "T04")
IDENTITY = (0., 0., 0., 1.)


def _box(stage, root, name, xyz, dimensions, color, *, collision=True):
    from pxr import Gf, UsdGeom, UsdPhysics

    shape = UsdGeom.Cube.Define(stage, root.AppendChild(name))
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    shape.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    shape.CreateDisplayColorAttr([color])
    if collision:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    return shape


def _write_strip(path, batch):
    """Author the historical three-position strip and the two original grip tabs."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    color = PALETTE[batch]
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    strip = UsdGeom.Xform.Define(stage, "/Strip").GetPrim()
    stage.SetDefaultPrim(strip)
    UsdPhysics.RigidBodyAPI.Apply(strip)
    UsdPhysics.MassAPI.Apply(strip).CreateMassAttr(.009)
    root = strip.GetPath()
    _box(stage, root, "Spine", (0., 0., .009), (.052, .011, .006), color)
    for n, x in enumerate((-.012, 0., .012)):
        stud = UsdGeom.Cylinder.Define(stage, root.AppendChild(f"CappedStud{n}"))
        stud.CreateRadiusAttr(.0048)
        stud.CreateHeightAttr(.012)
        stud.CreateAxisAttr(UsdGeom.Tokens.z)
        stud.AddTranslateOp().Set(Gf.Vec3d(x, 0., .006))
        stud.CreateDisplayColorAttr([color])
        UsdPhysics.CollisionAPI.Apply(stud.GetPrim())
    for n, x in enumerate((-.030, .030)):
        _box(stage, root, f"GripTab{n}", (x, 0., .010), (.018, .024, .010), color)
    stage.Save()


def _write_strip_racks(path):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    rack = UsdGeom.Xform.Define(stage, "/StripSupports").GetPrim()
    stage.SetDefaultPrim(rack)
    root = rack.GetPath()
    color = (.32, .41, .49)
    for n, (x, y, z) in enumerate((*STRIP_SEATS, STRIP_ARCHIVE)):
        if n == 2:
            _box(stage, root, "ArchiveBase", (x, y, .829), (.101, .048, .010), color)
        for side, dx in enumerate((-.024, .024)):
            _box(stage, root, f"Shoulder{n}_{side}", (x + dx, y, z - .0005),
                 (.009, .026, .011), color)
        if n == 2:
            for side, dy in enumerate((-.016, .016)):
                _box(stage, root, f"ArchiveGuide{side}", (x, y + dy, z + .008),
                     (.087, .005, .022), color)
    stage.Save()


def _pair(first, second, *, pad=False):
    return {
        "first": first, "second": second, "condim": 4 if pad else 3,
        "friction": [1., 1., .01, .0005, .0005] if pad else [1., 1., .005, .0001, .0001],
        "solref": [.002, 1.], "solimp": [.9, .95, .001, .5, 2.],
    }


class _ArchiveContacts:
    """Separate real archive support from incidental contact with nearby objects."""

    def __init__(self):
        self.source = None

    def __call__(self, extensions, owner, mask, *, device):
        import warp as wp
        from isaaclab.sim import SimulationContext

        if self.source is not extensions:
            solver = SimulationContext.instance().physics_manager._solver
            model = solver.mj_model
            self.data = solver.mjw_data
            names = [model.geom(i).name for i in range(model.ngeom)]
            objects = ("strip_0", "strip_1", *(f"tube_{sample}" for sample in SAMPLES))
            self.samples = torch.tensor([[f"/{sample}/" in name for name in names]
                                         for sample in objects], device=device)
            self.strip_rack = torch.tensor(["/strip_supports/" in name and
                                            any(token in name for token in ("Shoulder2_", "ArchiveBase", "ArchiveGuide"))
                                            for name in names], device=device)
            self.tube_rack = torch.tensor(["/target_rack/" in name for name in names], device=device)
            self.grippers = torch.tensor([any(f"/{role}/" in name for role in MOUNTS)
                                          for name in names], device=device)
            if not self.samples.any(1).all() or not self.strip_rack.any() or not self.tube_rack.any():
                raise ValueError("Missing native sample or archive support colliders")
            self.rows = torch.arange(extensions.contact_capacity, device=device)
            self.source = extensions
        contact = extensions.contact
        geom = wp.to_torch(contact.geom).long()
        a,b = geom.clamp(0,self.tube_rack.numel()-1).unbind(-1)
        world = wp.to_torch(contact.worldid).long()
        env = world.clamp(0,extensions.nworld-1)
        valid = ((self.rows < wp.to_torch(extensions.contact_count)[0]) & (world == env)
                 & wp.to_torch(extensions.contact_valid)[env] & (geom >= 0).all(1)
                 & (wp.to_torch(contact.efc_address)[:,0] >= 0) & (wp.to_torch(contact.dist) <= .001))
        first,second = self.samples[:,a],self.samples[:,b]
        support_a = torch.cat((self.strip_rack[a].expand(2,-1),self.tube_rack[a].expand(len(SAMPLES),-1)))
        support_b = torch.cat((self.strip_rack[b].expand(2,-1),self.tube_rack[b].expand(len(SAMPLES),-1)))
        # Elliptic contact rows start with the normal force. The contact normal
        # points from geom 0 to geom 1, so a wall touch provides no upward load.
        row = wp.to_torch(contact.efc_address)[:, 0].long()
        normal_z = wp.to_torch(contact.frame)[:, 0, 2]
        forces = wp.to_torch(self.data.efc.force)
        normal_force = forces[env, row.clamp(0, forces.shape[1] - 1)].clamp_min(0.)
        upward = (first & support_b) * (-normal_z).clamp_min(0.) + (second & support_a) * normal_z.clamp_min(0.)
        load = torch.zeros((len(self.samples), extensions.nworld), device=device)
        load.scatter_add_(1, env.expand(len(self.samples), -1), upward * normal_force * valid)
        held = valid & ((first & self.grippers[b]) | (second & self.grippers[a]))
        counts = torch.zeros_like(load, dtype=torch.int32)
        counts.scatter_add_(1, env.expand(len(self.samples), -1), held.int())
        return {"archive_load": load.T, "robot_contacts": counts.T}


@dataclass
class _Archive:
    episode: int
    step: int
    opened: bool = False
    removed: bool = False
    motions: dict[int, Tightening] = field(default_factory=dict)
    supported: dict = field(default_factory=dict)
    angles: dict = field(default_factory=dict)
    duration: list = field(default_factory=lambda: [0, 0, 0, 0])
    conditions: list = field(default_factory=lambda: [False, False, False, False])
    previous_poses: dict = field(default_factory=dict)

    @property
    def score(self):
        return 25 * sum(t >= HOLD_STEPS for t in self.duration)


@task("lab.C_archive_batch", category="laboratory")
class C_ArchiveBatch(BaseLabTask):
    policy_available_entity = (
        "robot/tube_arm",
        "robot/cap_arm",
        "sensor/review_camera",
    )

    def __init__(self, *, include_sensors=False, spawn_cameras=True, solver_options=None):
        super().__init__(observation_keys=LAB_OBSERVATION_KEYS, include_sensors=include_sensors,
                         spawn_cameras=spawn_cameras)
        self.solver_options = {"jacobian": "sparse", "noslip_iterations": 0, **(solver_options or {})}
        self.include_sensors = include_sensors and spawn_cameras
        self.cfg.observation_keys.extend(("scene/env_origin/world", "sensor/cycler_latch/locks"))
        self.cfg.observation_keys.extend([f"actor/{name}/pose/env" for name in (
            "strip_0", "strip_1", *(f"{part}_{sample}" for part in ("tube", "cap") for sample in SAMPLES)
        )])

    def configure_world(self, cfg):
        super().configure_world(cfg)
        self.records = {}

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        for env in session.env_ids:
            self.records.pop(env, None)
        return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)

    def architecture(self):
        self.add_lab_room()
        self.cache = TemporaryDirectory(prefix="lab-archive-")
        declare_lab_workbench(self, self.cache.name, named_supports=True, work_position=WORK_POSITION)

    def resample_episode(self, rng, layout):
        return rng.randrange(2)

    def build_station(self):
        from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        self.batches = tuple(self.episodes)
        fingers = {}
        for name, mount in MOUNTS.items():
            self.create_robot(self.arm_config(name, mount, cache_dir=self.cache.name))
            fingers[name] = ur5e_pad_paths(self.asset_resources.assets_root, robot=name)

        self._declare_cycler()
        rack_file = Path(self.cache.name) / "strip_supports.usdc"
        _write_strip_racks(rack_file)
        self.create_actor("strip_supports", actor_type="static", ref_or_path=rack_file, frame="env")
        for batch, origin in enumerate(STRIP_SEATS):
            name = f"strip_{batch}"
            path = Path(self.cache.name) / f"{name}.usdc"
            _write_strip(path, batch)
            self.create_actor(
                name, actor_type="rigid", ref_or_path=path, pose=(*origin, *IDENTITY), frame="env",
                points={"contact": [{"matrix": [[-1., 0., 0., 0.], [0., 0., 1., 0.],
                                                 [0., 1., 0., .010], [0., 0., 0., 1.]]}]},
            )

        archive_fields = ("archive_load", "robot_contacts")
        archive_sensor = MechanismSensorCfg(prim_path="{ENV_REGEX_NS}/strip_0", output_fields=archive_fields,
                                            output_callback=_ArchiveContacts())
        self.create_sensor(SensorCfg(name="archive_contacts",native_cfg=archive_sensor,wrapper=archive_sensor))
        self.cfg.observation_keys.extend([f"sensor/archive_contacts/{key}" for key in archive_fields])
        for n, sample in enumerate(SAMPLES):
            tube, cap = f"tube_{sample}", f"cap_{sample}"
            group = f"seal_{sample}"
            pairs = []
            for other in SAMPLES:
                for geom in ("bolt", "body_cyl"):
                    pair = _pair({"actor": f"cap_{other}", "geom": "nut"}, {"actor": tube, "geom": geom})
                    if geom == "body_cyl":
                        pair["friction"][0] = .25
                    pairs.append(pair)
            for arm, part, geom in (("tube_arm", tube, "body_cyl"), ("cap_arm", cap, "cap_cyl")):
                pairs.extend(_pair({"path": path}, {"actor": part, "geom": geom}, pad=True)
                             for side in fingers[arm].values() for path in side)
            self._declare_sample(n, "body", tube, TUBE_ORIGINS[n], {group: pairs})
            self._declare_sample(n, "cap", cap, CAP_ORIGINS[n], None)
            fields = ("contacts", "part_velocities")
            sensor = MechanismSensorCfg(prim_path=f"{{ENV_REGEX_NS}}/{tube}", contact_group=group,
                                        output_callback=TubeContactSensor(sample, fingers), output_fields=fields)
            self.create_sensor(SensorCfg(name=group, native_cfg=sensor, wrapper=sensor))
            self.cfg.observation_keys.extend([f"sensor/{group}/{key}" for key in fields])

        if self.include_sensors:
            from isaaclab.sensors import CameraCfg
            from isaaclab.sim import PinholeCameraCfg

            from roboevolve.scene.sensor.sensors.camera import aperture_from_fov, look_at_offset

            cam = CameraCfg(prim_path="{ENV_REGEX_NS}/review_camera", width=640, height=480,
                            data_types=["rgb"], offset=look_at_offset((-1.24, -1.43, 1.80), (0., .13, .91)),
                            spawn=PinholeCameraCfg(focal_length=24., horizontal_aperture=aperture_from_fov(
                                73., focal_length=24.)))
            self.create_sensor(SensorCfg("review_camera", requires_render=True, native_cfg=cam))

    def _declare_cycler(self):
        from isaaclab.assets import ArticulationCfg
        from isaaclab.sim import UsdFileCfg

        from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg
        from roboevolve.scene.sensor import SensorCfg

        info = self.asset_resources.describe_actor("articulation", "autobio_thermal_cycler/0")
        meta = json.loads((info.path / "metadata.json").read_text())
        lock, = meta["mechanisms"]["locks"]
        lever = next(record for record in meta["mechanisms"]["detents"] if record["joint"] == LEVER)
        self.closed, self.lock_tolerance = lock["closed_position"], lock["tolerance"]
        self.lever_closed, self.lever_open = lever["lower"], lever["upper"]
        self.open = info.joint("lid_hinge")["limits"][1]
        initial = {LID: self.closed, LEVER: self.lever_closed + 1e-5, "j02_pressure_knob": 0.}
        native = ArticulationCfg(prim_path="{ENV_REGEX_NS}/cycler", actuators={},
                                 spawn=UsdFileCfg(usd_path=str(info.path / "object.usd"), fix_root_link=True),
                                 init_state=ArticulationCfg.InitialStateCfg(joint_pos=initial))
        self.create_actor("cycler", actor_type="articulation", ref_or_path=native, asset_path=info.path / "object.usd",
                          source_prim_path=meta["source_prim_path"], points=meta["points"], frame="env",
                          pose=Pose((*CYCLER, *IDENTITY), device="cpu"), initial_qpos=initial, configure_prim=partial(
                              configure_asset, mechanisms=meta["mechanisms"], initial_qpos=initial,
                          ))
        sensor = MechanismSensorCfg(prim_path="{ENV_REGEX_NS}/cycler", owner="cycler", output_fields=("locks",))
        self.create_sensor(SensorCfg(name="cycler_latch", native_cfg=sensor, wrapper=sensor))

    def _declare_sample(self, n, kind, name, location, pairs):
        batch = n // 2
        marker = (number_marker(n+1, (0., -.0144, .074), .0033, vertical=True) if kind == "body"
                  else number_marker(n+1, (0., 0., .1204), .0033))
        # Match the two instrument strips visually while keeping the original numbered caps.
        marker[0].set("rgba", " ".join(map(str, (*PALETTE[batch], 1.))))
        info = self.asset_resources.describe_actor("rigid", f"autobio_centrifuge_tube_50ml_{kind}/0")
        self.create_actor(name, actor_type="rigid", ref_or_path=info.path / "object.usd",
                          source_prim_path=info.metadata["source_prim_path"], frame="env",
                          pose=(*location, *IDENTITY), configure_prim=partial(
                              configure_threaded_sample, mechanisms=info.metadata["mechanisms"],
                              contact_pairs=pairs,
                              markers=(ElementTree.tostring(marker, encoding="unicode"),),
                          ))

    def instruction(self, env_id: int) -> str:
        batch = self.batches[env_id]
        color = ("teal", "orange")[batch]
        labels = f"{2 * batch + 1} and {2 * batch + 2}"
        return (
            f"Archive the {color} batch. Open the thermal cycler, remove the {color} PCR three-tube strip "
            "and leave it seated and steady in the strip archive rack. "
            f"On the bench, find tubes {labels}, screw each of its matching numbered caps on securely, "
            "and leave the sealed tubes seated and steady in the tube archive rack. "
            "Leave the other batch in its original places. Finally close and lock the thermal cycler "
            "and leave the lid and all archived samples steady."
        )

    def _evaluate(self, obs):
        step = obs.metadata["physics_step"]
        episodes = obs.metadata["episode_ids"]
        if all(env in self.records and self.records[env].episode == episodes[env]
               and self.records[env].step == step for env in obs.env_ids):
            return [self.records[env].score for env in obs.env_ids]
        names = obs.metadata["actors"]["cycler"]["joint_names"]
        lid, lever = names.index(LID), names.index(LEVER)
        q, v = obs.read("actor/cycler/qpos"), obs.read("actor/cycler/qvel")
        locks = obs.read("sensor/cycler_latch/locks")[:, 0].bool()
        poses = {name: Pose(obs.read(f"actor/{name}/pose/env")) for name in (
            "strip_0", "strip_1", *(f"{part}_{sample}" for part in ("tube", "cap") for sample in SAMPLES)
        )}
        threads = [obs.read(f"sensor/seal_{sample}/contacts")[:, 2*n] > 0 for n,sample in enumerate(SAMPLES)]
        vel = [obs.read(f"sensor/seal_{sample}/part_velocities").reshape(-1,2,6) for sample in SAMPLES]
        supports = obs.read("sensor/archive_contacts/archive_load")
        for row, env in enumerate(obs.env_ids):
            batch = self.batches[env]
            rec = self.records.get(env)
            if rec is None or rec.episode != episodes[env]:
                rec = self.records[env] = _Archive(episodes[env], step)
            advance = step - rec.step
            if advance <= 0:
                continue
            consecutive = advance <= self.cfg.decimation
            rec.step = step

            def at(name, xyz, *, tolerance=.008):
                point = poses[name]
                return (float((point.p[row] - point.p.new_tensor(xyz)).norm()) < tolerance
                        and float(point.R[row, 2, 2]) > .98)

            active_strip = f"strip_{batch}"
            strip = poses[active_strip]
            past = rec.previous_poses.get(active_strip)
            current = strip.p[row], strip.R[row]
            strip_still = past is not None and float((current[0]-past[0]).norm()) < .00015
            strip_still &= past is not None and float((current[1]-past[1]).abs().max()) < .004
            rec.previous_poses[active_strip] = current
            lid_open = float(q[row,lid]) > .8
            rec.opened |= lid_open
            rec.removed |= lid_open and not at(active_strip, STRIP_SEATS[batch], tolerance=.025)
            at_archive = at(active_strip, STRIP_ARCHIVE) and float(strip.R[row,0,0].abs()) > .96
            rec.supported[active_strip] = at_archive and (
                rec.supported.get(active_strip, False) or bool(supports[row,batch] > .025))
            strip_archived = rec.removed and rec.supported[active_strip] and strip_still

            caps_correct, targets_at_archive, occupied = [], [], set()
            for n in range(2*batch, 2*batch+2):
                sample = SAMPLES[n]
                tube, cap = poses[f"tube_{sample}"], poses[f"cap_{sample}"]
                tube_r = tube.R[row].T
                offset = tube_r @ (cap.p[row] - tube.p[row])
                rel = tube_r @ cap.R[row]
                rotation = rel.cpu().numpy()
                angle = axial_twist(rotation)
                gap = thread_offset(offset.cpu().numpy(), rotation, .11055)
                engaged = bool(threads[n][row])
                motion = rec.motions.setdefault(n, Tightening())
                if np.linalg.norm(gap) > .012 or rotation[2,2] <= .99:
                    motion.detach()
                else:
                    motion.observe(angle, gap[2], engaged)
                rec.angles[n] = (angle, engaged, -motion.turn)
                steady = bool((vel[n][row,:,:3].norm(dim=1)<.025).all() and
                              (vel[n][row,:,3:].norm(dim=1)<.35).all())
                sealed = (motion.secured(.6) and rotation[2,2] > .997
                          and np.linalg.norm(gap[:2]) < .0012 and abs(gap[2]) < .001)
                caps_correct.append(motion.best >= .6)
                positions = [i for i, xyz in enumerate(TARGET_RACK) if at(f"tube_{sample}", xyz)]
                if len(positions) != 1 or rec.supported.get(n) != positions[0]:
                    rec.supported.pop(n, None)
                if len(positions) == 1 and supports[row,2+n] > .08:
                    rec.supported[n] = positions[0]
                targets_at_archive.append(sealed and steady and n in rec.supported
                                          and rec.supported[n] not in occupied)
                occupied.update(positions)

            others_in_place = at(f"strip_{1-batch}", STRIP_SEATS[1-batch])
            for n in range(2*(1-batch), 2*(1-batch)+2):
                other = SAMPLES[n]
                others_in_place &= (at(f"tube_{other}", TUBE_ORIGINS[n]) and at(f"cap_{other}", CAP_ORIGINS[n])
                                    and bool((vel[n][row,:,:3].norm(dim=1) < .025).all()))
            first_three = [strip_archived, all(caps_correct), all(targets_at_archive)]
            locked = (bool(locks[row]) and abs(float(q[row,lid])-self.closed) <= self.lock_tolerance
                      and abs(float(q[row,lever])-self.lever_closed) <= self.lock_tolerance)
            last = (rec.opened and locked and others_in_place and bool((v[row,[lid,lever]].abs()<.05).all())
                    and all(first_three))
            conditions = (*first_three, last)
            rec.duration = [old+advance if current and prior and consecutive else 0
                            for old,current,prior in zip(rec.duration,conditions,rec.conditions,strict=True)]
            rec.conditions = conditions
        return [self.records[env].score for env in obs.env_ids]

    def _score(self, obs):
        return self._evaluate(obs)

    def _finished(self, obs):
        return [score == 100 for score in self._evaluate(obs)]

    @cached_property
    def check(self):
        return Check(
            name=self.task_name, initial_state="archive",
            process_check_score=0, step_check_score=100,
            step_check=lambda obs: StepCheckResult(points=self._score(obs)),
            process_nodes=(
                CheckNode("archive",score=0,transitions={FINISH:self._finished}),
                CheckNode(FINISH,score=0,success=True),
            ),
        )
