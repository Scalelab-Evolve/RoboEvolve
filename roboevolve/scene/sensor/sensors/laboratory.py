"""MuJoCo laboratory sensors. Bind compiled indices once per native world."""

from dataclasses import dataclass

import numpy as np
import torch

from .base_sensor import SensorCfg


def _sensor(name, actor, fields, callback, contact_group=""):
    from roboevolve.engine.physics.mujoco_autobio.sensor import MechanismSensorCfg

    native = MechanismSensorCfg(
        prim_path="{ENV_REGEX_NS}/" + actor,
        contact_group=contact_group,
        output_fields=fields,
        output_callback=callback,
    )
    return SensorCfg(name=name, native_cfg=native, wrapper=native)


@dataclass(frozen=True)
class TubeGraspSensorCfg:
    """One pair of pads, multiple rigid tubes, separate robot and external support."""

    tube_names: tuple[str, ...]
    finger_paths: dict
    robot: str = "robot"
    output_fields = (
        "pad_contacts",
        "external_contacts",
        "robot_contacts",
        "tube_velocities",
    )

    def sensor(self, name):
        callback = TubeGraspSensor(self.tube_names, self.finger_paths, self.robot)
        return _sensor(name, self.tube_names[0], self.output_fields, callback)


@dataclass(frozen=True)
class TubeContactSensorCfg:
    """One threaded tube with optional cap. Columns follow arm, pad, then part."""

    identity: str
    finger_paths: dict
    include_cap: bool = True
    contact_group: str = ""

    @property
    def output_fields(self):
        fields = ("pad_contacts", "part_velocities")
        return ("contacts", *fields) if self.contact_group else fields

    @property
    def columns(self):
        parts = ("tube", "cap") if self.include_cap else ("tube",)
        keys = (
            f"{role}/{side}/{part}"
            for role, sides in self.finger_paths.items()
            for side in sides
            for part in parts
        )
        return {key: i for i, key in enumerate(keys)}

    def sensor(self, name):
        callback = TubeContactSensor(self.identity, self.finger_paths, include_cap=self.include_cap)
        return _sensor(
            name,
            "tube_" + self.identity,
            self.output_fields,
            callback,
            self.contact_group,
        )


@dataclass(frozen=True)
class PipetteSensorCfg:
    """World velocity at a local point on each tube and the pipette drive command."""

    identities: tuple[str, ...]
    offset: tuple[float, float, float]
    robot: str = "pipette_arm"
    plunger: bool = False
    output_fields = ("geom_velocity", "thumb_ctrl")

    def sensor(self, name):
        callback = PipetteSensor(self.identities, self.offset, self.robot, self.plunger)
        fields = self.output_fields + (("plunger",) if self.plunger else ())
        return _sensor(name, "tube_" + self.identities[0], fields, callback)


class TubeGraspSensor:
    """Distinguish robot contact from external support for each tube."""

    def __init__(self, tube_names, finger_paths, robot):
        self.robot = robot
        self.tube_names = tube_names
        self.finger_paths = finger_paths
        self.extensions = None

    def bind(self, extensions, device):
        import mujoco
        from isaaclab.sim import SimulationContext

        solver = SimulationContext.instance().physics_manager._solver
        model = solver.mj_model
        root = "/World/envs/env_0/"
        parts = np.full(model.ngeom, -1, dtype=np.int64)
        pads = np.full_like(parts, -1)
        shape_indices = {
            model.geom(i).name.rpartition("_")[0]: i
            for i in range(model.ngeom)
            if model.geom(i).name.rpartition("_")[2].isdigit()
        }
        dofs = []
        for index, tube in enumerate(self.tube_names):
            shapes = [i for path, i in shape_indices.items() if path.startswith(f"{root}{tube}/")]
            bodies = set(model.body_rootid[model.geom_bodyid[shapes]])
            if len(bodies) != 1:
                raise ValueError(f"Expected one native rigid body for {tube}, found {len(bodies)}")
            body = bodies.pop()
            joint = model.body_jntadr[body]
            if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Expected a free joint for {tube}")
            start = model.jnt_dofadr[joint]
            dofs.extend(range(start, start + 6))
            parts[shapes] = index
        for side_index, side in enumerate(("left", "right")):
            for path in self.finger_paths[side]:
                pads[shape_indices[root + path]] = side_index
        self.parts, self.pads = (torch.as_tensor(array, device=device) for array in (parts, pads))
        robot_shapes = np.zeros(model.ngeom, dtype=bool)
        robot_shapes[[i for path, i in shape_indices.items() if path.startswith(f"{root}{self.robot}/")]] = (
            True
        )
        self.robot_shapes = torch.as_tensor(robot_shapes, device=device)
        self.rows = torch.arange(extensions.contact_capacity, device=device)
        self.dofs = torch.tensor(dofs, dtype=torch.long, device=device)
        self.data = solver.mjw_data
        self.extensions = extensions

    def __call__(self, extensions, owner, mask, *, device):
        import warp as wp

        if self.extensions is not extensions:
            self.bind(extensions, device)
        contact = extensions.contact
        geoms = wp.to_torch(contact.geom).long()
        a, b = geoms.clamp(0, len(self.parts) - 1).unbind(-1)
        pad_first = self.pads[a] >= 0
        pad = torch.where(pad_first, self.pads[a], self.pads[b])
        part = torch.where(pad_first, self.parts[b], self.parts[a])
        world_ids = wp.to_torch(contact.worldid).long()
        world = world_ids.clamp(0, extensions.nworld - 1)
        count = wp.to_torch(extensions.contact_count)[0]
        torch._assert_async(count <= extensions.contact_capacity, "Contact capacity overflow")
        active = (
            (self.rows < count)
            & ((geoms >= 0) & (geoms < len(self.parts))).all(dim=-1)
            & (world_ids == world)
            & wp.to_torch(extensions.contact_valid)[world]
            & (wp.to_torch(contact.efc_address)[:, 0] >= 0)
            & (wp.to_torch(contact.dist) <= 0.001)
        )
        width = 2 * len(self.tube_names)
        output = torch.zeros(extensions.nworld * width, device=device)
        column = world * width + 2 * part.clamp_min(0) + pad.clamp_min(0)
        output.scatter_add_(0, column, (active & (pad >= 0) & (part >= 0)).to(output.dtype))
        n_tubes = len(self.tube_names)
        support = torch.zeros(extensions.nworld * n_tubes * 2, device=device)
        for tube_shape, other in ((a, b), (b, a)):
            part = self.parts[tube_shape]
            supported = active & (part >= 0) & (part != self.parts[other])
            column = 2 * (world * n_tubes + part.clamp_min(0))
            column += self.robot_shapes[other]
            support.scatter_add_(0, column, supported.to(support.dtype))
        support = support.view(extensions.nworld, n_tubes, 2)
        return {
            "pad_contacts": output.view(extensions.nworld, width),
            "external_contacts": support[..., 0],
            "robot_contacts": support[..., 1],
            "tube_velocities": wp.to_torch(self.data.qvel).index_select(1, self.dofs),
        }


class TubeContactSensor:
    """Read constraint-bearing pad contacts and free-joint velocities per sample."""

    def __init__(self, identity, finger_paths, *, include_cap=True):
        self.parts_order = ("tube", "cap") if include_cap else ("tube",)
        self.identity = identity
        self.fingers = [
            (role, side, paths if isinstance(paths, str) else tuple(paths))
            for role, sides in finger_paths.items()
            for side, paths in sides.items()
        ]
        self.columns = TubeContactSensorCfg(identity, finger_paths, include_cap).columns
        self.extensions = None

    def bind(self, solver, extensions):
        import mujoco

        compiled = solver.mj_model
        tube = extensions.specs[f"tube_{self.identity}"]["prim_path"]
        markers = [tube + ":bolt"]
        if "cap" in self.parts_order:
            markers.append(extensions.specs[f"cap_{self.identity}"]["prim_path"] + ":nut")
        env = tube.rsplit("/", 1)[0]
        parts = np.full(compiled.ngeom, -1, dtype=np.int64)
        pads = np.full_like(parts, -1)
        dofs = []
        for i, marker in enumerate(markers):
            body = compiled.geom(marker).bodyid[0]
            parts[compiled.geom_bodyid == body] = i
            joint = compiled.body_jntadr[body]
            if compiled.body_jntnum[body] != 1 or compiled.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Expected one free joint on the body carrying {marker}")
            start = int(compiled.jnt_dofadr[joint])
            dofs.extend(range(start, start + 6))
        # Newton appends the shape index to each imported collision prim path.
        imported = {
            compiled.geom(i).name.rpartition("_")[0]: i
            for i in range(compiled.ngeom)
            if compiled.geom(i).name.rpartition("_")[2].isdigit()
        }
        for i, (_, _, paths) in enumerate(self.fingers):
            for path in (paths,) if isinstance(paths, str) else paths:
                full_path = path if path.startswith("/") else f"{env}/{path}"
                if full_path not in imported:
                    raise ValueError(f"Missing Runtime finger collider {full_path}")
                pads[imported[full_path]] = i
        device = str(extensions.device)
        self.parts = torch.as_tensor(parts, device=device)
        self.pads = torch.as_tensor(pads, device=device)
        self.rows = torch.arange(extensions.contact_capacity, device=device)
        self.dofs = torch.tensor(dofs, dtype=torch.long, device=device)
        self.data = solver.mjw_data
        self.extensions = extensions

    def __call__(self, extensions, owner, mask, *, device):
        import warp as wp

        if self.extensions is not extensions:
            from isaaclab.sim import SimulationContext

            solver = SimulationContext.instance().physics_manager._solver
            self.bind(solver, extensions)
        contact = extensions.contact
        geoms = wp.to_torch(contact.geom).long()
        a, b = geoms.clamp(0, len(self.parts) - 1).unbind(-1)
        first_pad = self.pads[a] >= 0
        pad = torch.where(first_pad, self.pads[a], self.pads[b])
        part = torch.where(first_pad, self.parts[b], self.parts[a])
        world_ids = wp.to_torch(contact.worldid).long()
        world = world_ids.clamp(0, extensions.nworld - 1)
        count = wp.to_torch(extensions.contact_count)[0]
        torch._assert_async(count <= extensions.contact_capacity, "Contact capacity overflow")
        valid = (
            (self.rows < count)
            & (geoms >= 0).all(-1)
            & (geoms < len(self.parts)).all(-1)
            & (world_ids == world)
            & wp.to_torch(extensions.contact_valid)[world]
            & (wp.to_torch(contact.efc_address)[:, 0] >= 0)
            & (wp.to_torch(contact.dist) <= 0.001)
            & (pad >= 0)
            & (part >= 0)
        )
        width = len(self.columns)
        output = torch.zeros(extensions.nworld * width, device=device)
        column = world * width + len(self.parts_order) * pad.clamp_min(0) + part.clamp_min(0)
        output.scatter_add_(0, column, valid.to(output.dtype))
        return {
            "pad_contacts": output.view(extensions.nworld, width),
            "part_velocities": wp.to_torch(self.data.qvel).index_select(1, self.dofs),
        }


class PipetteSensor:
    """Measure world velocity and the DexHand pipette command per world."""

    def __init__(self, identities, offset, robot, plunger=False):
        self.plunger = plunger
        self.robot = robot
        self.local_offset = offset
        self.identities = identities
        self.extensions = None

    def bind(self, solver, extensions, device):
        import mujoco

        m = solver.mj_model
        env = extensions.specs["tube_" + self.identities[0]]["prim_path"].rsplit("/", 1)[0]
        bodies = []
        for identity in self.identities:
            path = extensions.specs["tube_" + identity]["prim_path"]
            root = int(m.body_rootid[m.geom(path + ":bolt").bodyid[0]])
            j = m.body_jntadr[root]
            if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"No free tube body for {path}")
            bodies.append(root)
        self.bodies = torch.tensor(bodies, device=device)
        # Newton uses underscored USD paths for MuJoCo joint and body names.
        prefix = (f"{env}/{self.robot}/").replace("/", "_")
        thumb = [
            j
            for j in range(m.njnt)
            if m.joint(j).name.startswith(prefix) and m.joint(j).name.endswith("_rh_thj3")
        ]
        if len(thumb) != 1:
            raise ValueError(f"Expected one DexHand thumb joint, found {thumb}")
        drives = np.flatnonzero(
            (m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (m.actuator_trnid[:, 0] == thumb[0])
        )
        if len(drives) != 1:
            raise ValueError(f"Expected one native thumb actuator, found {drives}")
        self.thumb = int(drives[0])
        self.offset = torch.tensor(self.local_offset, device=device, dtype=torch.float32)
        if self.plunger:
            (button,) = [
                j
                for j in range(m.njnt)
                if m.joint(j).name.startswith(prefix) and m.joint(j).name.endswith("_tool_pipette_button")
            ]
            self.button = int(m.jnt_qposadr[button])
        self.data, self.extensions = solver.mjw_data, extensions

    def __call__(self, extensions, owner, mask, *, device):
        import warp as wp

        if self.extensions is not extensions:
            from isaaclab.sim import SimulationContext

            self.bind(SimulationContext.instance().physics_manager._solver, extensions, device)
        d = self.data
        rotation = wp.to_torch(d.xmat)[:, self.bodies]
        position = wp.to_torch(d.xpos)[:, self.bodies] + (rotation @ self.offset[..., None]).squeeze(-1)
        offset = position - wp.to_torch(d.subtree_com)[:, self.bodies]
        v = wp.to_torch(d.cvel)[:, self.bodies]
        omega = v[..., :3]
        linear_velocity = v[..., 3:] - torch.linalg.cross(offset, omega)
        result = {
            "geom_velocity": linear_velocity.flatten(1),
            "thumb_ctrl": wp.to_torch(d.ctrl)[:, self.thumb : self.thumb + 1],
        }
        if self.plunger:
            result["plunger"] = wp.to_torch(d.qpos)[:, self.button : self.button + 1]
        return result
