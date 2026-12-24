"""Scene-owned articulations with live link-relative semantic points."""
from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import torch

from roboevolve.scene.actor.actors.base_actor import BaseActor, BaseActorCfg
from roboevolve.utils import indexing
from roboevolve.utils.pose import Pose

from .bounds import transform_bounds, usd_bounds


def forward_kinematics(description, root_poses, qpos):
    """Return link matrices [env, 4, 4] without modifying simulator state.

    Descriptions contain JSON values only: metres, radians and xyzw quaternions.
    Evaluation needs no simulator handle.
    """
    if not description["fix_root_link"]:
        raise ValueError("Articulation prediction requires fix_root_link=True")
    names = description["joint_names"]
    if not isinstance(qpos, torch.Tensor) or qpos.ndim != 2 or qpos.shape[1] != len(names):
        raise ValueError("qpos must be a Tensor [env, joint]")
    if not torch.isfinite(qpos).all():
        raise ValueError("qpos must be finite")
    expected_roots = set(description["kinematics"]["root_links"])
    if set(root_poses) != expected_roots:
        raise ValueError("root_poses must contain exactly the kinematic root links")
    for value in root_poses.values():
        if (not isinstance(value, torch.Tensor) or value.shape != (len(qpos), 4, 4)
                or value.dtype != qpos.dtype or value.device != qpos.device):
            raise ValueError("Root matrices must match qpos env count, dtype and device")
    signs = qpos.new_tensor(description["joint_position_signs"])
    positions = dict(zip(names, (qpos * signs).unbind(-1)))
    result = dict(root_poses)
    pending = list(description["kinematics"]["joints"])
    while pending:
        remaining = []
        for joint in pending:
            parent = result.get(joint["body0"])
            if parent is None:
                remaining.append(joint)
                continue
            motion = torch.eye(4, dtype=qpos.dtype, device=qpos.device).expand(len(qpos), 4, 4).clone()
            kind = joint["joint_type"]
            if kind != "fixed":
                value = positions[joint["name"]]
                axis = qpos.new_tensor(joint["axis"])
                if kind == "revolute":
                    quat = torch.cat((axis[None] * torch.sin(value[:, None] / 2),
                                      torch.cos(value[:, None] / 2)), -1)
                    motion = Pose(torch.cat((torch.zeros_like(quat[:, :3]), quat), -1)).to_transformation_matrix()
                elif kind == "prismatic":
                    motion[:, :3, 3] = axis * value[:, None]
                else:
                    raise ValueError(f"Unsupported joint type: {kind}")
            result[joint["body1"]] = (parent @ qpos.new_tensor(joint["local_pose0"]) @ motion
                @ torch.linalg.inv(qpos.new_tensor(joint["local_pose1"])))
        if len(remaining) == len(pending):
            raise ValueError("Disconnected or cyclic articulation joint graph")
        pending = remaining
    return result


def read_usd_kinematics(root):
    """Read the composed USD tree once, including internal scale and fixed links."""
    from pxr import UsdGeom, UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims

    cache = UsdGeom.XformCache()
    nodes = list(schema_prims(root, (UsdPhysics.RigidBodyAPI, UsdPhysics.Joint)))
    links = [prim for prim in nodes if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    bodies = {prim.GetName(): prim for prim in links}
    if len(bodies) != len(links):
        raise ValueError("Articulation link names must be unique")
    scales = {}
    for name, prim in bodies.items():
        transform = cache.GetLocalToWorldTransform(prim)
        scale = torch.tensor([sum(float(transform[i][j]) ** 2 for j in range(3)) ** .5 for i in range(3)])
        if not torch.allclose(scale, scale[:1].expand(3), atol=1e-5):
            raise ValueError("Articulation links require uniform scale")
        scales[name] = float(scale[0])
    joints = []
    kinds = {"PhysicsFixedJoint": "fixed", "PhysicsRevoluteJoint": "revolute", "PhysicsPrismaticJoint": "prismatic"}
    for prim in nodes:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        if prim.GetAttribute("physics:jointEnabled").Get() is False:
            continue
        targets = [prim.GetRelationship("physics:body" + str(i)).GetTargets() for i in (0, 1)]
        if not all(targets):  # world anchor, not an internal kinematic edge
            continue
        if prim.GetTypeName() not in kinds:
            raise ValueError(f"Unsupported articulation joint: {prim.GetTypeName()}")
        names = [str(value[0]).rsplit("/", 1)[-1] for value in targets]
        if any(name not in bodies for name in names):
            raise ValueError("Articulation joint references a body outside the actor")
        poses = []
        for i, name in enumerate(names):
            position = prim.GetAttribute(f"physics:localPos{i}").Get() or (0., 0., 0.)
            rotation = prim.GetAttribute(f"physics:localRot{i}").Get()
            quat = (*rotation.GetImaginary(), rotation.GetReal()) if rotation is not None else (0., 0., 0., 1.)
            poses.append(Pose([*(float(x) * scales[name] for x in position), *quat], device="cpu").to_transformation_matrix()[0].tolist())
        axis_name = prim.GetAttribute("physics:axis").Get() or "X"
        axis = {"X": [1., 0., 0.], "Y": [0., 1., 0.], "Z": [0., 0., 1.]}[axis_name]
        joints.append(dict(name=prim.GetName(), joint_type=kinds[prim.GetTypeName()],
                           body0=names[0], body1=names[1], local_pose0=poses[0], local_pose1=poses[1], axis=axis))
    children = [joint["body1"] for joint in joints]
    if len(set(children)) != len(children):
        raise ValueError("Articulation prediction requires a tree (one parent per link)")
    roots = sorted(set(bodies) - set(children))
    if not roots:
        raise ValueError("Articulation has no root link")
    return {"joints": joints, "root_links": roots}, scales, bodies


POINT_ALIASES = {"contact": "contact_points", "target": "target_points",
                 "functional": "functional_points", "orientation": "orientation_point"}


def configure_articulation_prim(prim, stage=None, *, mass=None, callback=None):
    """Author per-link mass on the prototype before native views are created."""
    if mass is not None:
        from pxr import UsdPhysics
        from roboevolve.utils.usd_structure import schema_prims
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("Articulation link mass must be positive and finite")
        for body in schema_prims(prim, UsdPhysics.RigidBodyAPI):
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(float(mass))
    if callback is not None:
        callback(prim, stage)


def parse_link_points(source):
    """Validate old {base, matrix} annotations without discarding their link."""
    if not isinstance(source, Mapping):
        raise TypeError("Articulation points must be an in-memory mapping")
    matrices, bases = {}, {}
    for kind, alias in POINT_ALIASES.items():
        records = source.get(kind, source.get(alias))
        if records is None:
            continue
        if isinstance(records, Mapping):
            records = (records,)
        rows, links = [], []
        for record in records:
            if not isinstance(record, Mapping) or not isinstance(record.get("base"), str) or not record["base"]:
                raise ValueError(f"Articulation {kind} point must define its base link")
            rows.append(record["matrix"])
            links.append(record["base"])
        # Share rigid-transform validation with ordinary actors.
        parser = BaseActor(BaseActorCfg(points={kind: rows}))
        matrices[kind], bases[kind] = parser._points[kind], tuple(links)
    return matrices, bases


@dataclass
class ArticulationCfg(BaseActorCfg):
    actor_type: Any = "articulation"
    fix_root_link: bool = False
    joint_position_signs: Any = 1.0
    initial_qpos: Any = None


class ArticulationActor(BaseActor):
    """Borrow Isaac Lab's batched Articulation; never create or step a view."""
    actor_type = "articulation"
    POINTS = POINT_ALIASES

    def __init__(self, cfg, **kwargs):
        super().__init__(cfg, **kwargs)
        manager = kwargs.get("layout_manager")
        self._resource_bases = None if not cfg.resource_paths else tuple(
            manager.load_actor(cfg.resource_type, path).point_bases for path in cfg.resource_paths)
        self.joint_names = ()
        self.link_names = ()
        self._description = None
        self._actor_to_root = None

    def load_points(self, source, *, replace=True):
        points, bases = parse_link_points(source)
        self._points = points if replace else {**self._points, **points}
        self._point_bases = bases if replace else {**self._point_bases, **bases}

    _tensor = staticmethod(indexing.as_tensor)

    def _native_ids(self, ids):
        return torch.tensor(ids, device=self.device, dtype=torch.long)

    def _field(self, name, ids):
        value = self._tensor(getattr(self.native.data, name))
        if value.shape[0] != self.num_envs:
            raise ValueError(f"Articulation {name} must have an env first dimension")
        if ids == tuple(range(self.num_envs)):
            return value
        return value.index_select(0, torch.tensor(ids, device=value.device, dtype=torch.long))

    def initialize(self, prim_paths=None):
        if self.is_initialized:
            return self
        if self.native is None:
            raise RuntimeError("ArticulationActor requires the Scene's native Articulation")
        super().initialize(prim_paths)
        try:
            self.joint_names = tuple(self.native.joint_names)
            self.link_names = tuple(self.native.body_names)
            signs = torch.as_tensor(self.cfg.joint_position_signs, device=self.device, dtype=torch.float32).reshape(-1)
            if signs.numel() == 1:
                signs = signs.expand(len(self.joint_names))
            if signs.shape != (len(self.joint_names),) or not torch.isfinite(signs).all() or (signs == 0).any():
                raise ValueError("joint_position_signs requires one nonzero finite value per joint")
            self._signs = signs.sign()
            # Shape/name compatibility is checked before an edit. Geometry still
            # belongs to each resource: equal DOF counts do not imply equal pivots,
            # scales or actor-to-root transforms. No per-resource Actor wrappers.
            self._descriptions = {}
            self._scales_by_env = {}
            self._link_bounds = None
            self._actor_to_root = torch.eye(4, device=self.device).repeat(self.num_envs, 1, 1)
            for env in self.present_env_ids:
                kinematics, scales, bodies = read_usd_kinematics(self.get_prim(env))
                if set(self.link_names) != set(bodies):
                    raise ValueError("Native body names must retain every USD link; merged fixed links are unsupported")
                if set(self.joint_names) != {joint["name"] for joint in kinematics["joints"] if joint["joint_type"] != "fixed"}:
                    raise ValueError("Native joints and the USD kinematic tree disagree")
                self._scales_by_env[env] = scales
                description = {"type": self.actor_type, "joint_names": list(self.joint_names),
                    "link_names": list(self.link_names), "joint_position_signs": self._signs.tolist(),
                    "fix_root_link": bool(self.native.is_fixed_base),
                    "kinematics": kinematics, "points": {}}
                for kind in self.POINTS:
                    matrices, names = self._point_records(kind, env)
                    if any(name not in bodies for name in names):
                        raise ValueError(f"Unknown base link in {kind} points for {self.name!r}")
                    description["points"][kind] = [dict(base=name, matrix=self._scaled_point(matrix, name, env).tolist())
                                                   for matrix, name in zip(matrices, names)]
                self._descriptions[env] = description
                root_name = (self.native.root_body_names[env] if isinstance(self.native, indexing.NativeBatch)
                             else self.link_names[0])
                actor_matrix = indexing.read_prim_pose(self.prim_paths[env])
                root_matrix = indexing.read_prim_pose(str(bodies[root_name].GetPath()))
                self._actor_to_root[env] = (torch.linalg.inv(Pose(actor_matrix).to_transformation_matrix()[0])
                                          @ Pose(root_matrix).to_transformation_matrix()[0]).to(self.device)
            self._description = self._descriptions[self.present_env_ids[0]]
            self._link_scales = self._scales_by_env[self.present_env_ids[0]]
            self._initial_qpos = self._field("default_joint_pos", tuple(range(self.num_envs))) * self._signs
            if self.cfg.initial_qpos is not None:
                ids = self.present_env_ids
                initial = self.cfg.initial_qpos
                if isinstance(initial, Mapping):
                    unknown = initial.keys() - set(self.joint_names)
                    if unknown:
                        raise ValueError(f"Unknown initial joint names: {sorted(unknown)}")
                    value = self._initial_qpos.clone()
                    for name, positions in initial.items():
                        value[:, self.joint_names.index(name)] = torch.as_tensor(positions, device=self.device)
                else:
                    value = torch.as_tensor(initial, device=self.device)
                if value.ndim == 2 and value.shape[0] == self.num_envs:
                    value = value[list(ids)]
                self._initial_qpos[list(ids)] = self._positions(value, ids)
                self.set_qpos(self._initial_qpos[list(ids)], ids, velocity=torch.zeros_like(self._initial_qpos[list(ids)]))
        except BaseException:
            self._state = "created"
            raise
        return self

    def _point_records(self, kind, env):
        points = self._points if self._resource_points is None else self._resource_points[env]
        bases = self._point_bases if self._resource_bases is None else self._resource_bases[env]
        return points.get(kind, torch.empty(0, 4, 4)), bases.get(kind, ())

    def _scaled_point(self, matrix, base, env=None):
        result = matrix.clone()
        scales = self._link_scales if env is None else self._scales_by_env[env]
        result[:3, 3] *= scales[base]
        return result

    def describe(self, env_id=None):
        self._require_ready()
        if env_id is not None:
            self.require_present((env_id,))
            return deepcopy(self._descriptions[env_id])
        result = deepcopy(self._description)
        if any(value != self._description for value in self._descriptions.values()):
            result["env_descriptions"] = deepcopy(self._descriptions)
        return result

    def _read_poses(self, ids):
        root = Pose(self._field("root_pose_w", ids)).to_transformation_matrix()
        return Pose.from_matrix(root @ torch.linalg.inv(self._actor_to_root[list(ids)].to(root)))[:]

    def _write_poses(self, poses, ids):
        root = Pose.from_matrix(Pose(poses).to_transformation_matrix() @ self._actor_to_root[list(ids)].to(poses))[:]
        self.native.write_root_pose_to_sim_index(root_pose=root, env_ids=self._native_ids(ids))

    @property
    def bbox(self):
        return self.get_bbox(frame="env")

    def get_bbox(self, env_ids=None, *, frame="env"):
        """Union live link AABBs, ignoring links with no geometry."""
        ids = self._ids(env_ids)
        if frame not in ("env", "world"):
            raise ValueError("Bounds frame must be world or env")
        links = self._field("body_link_pose_w", ids)
        if self._link_bounds is None:
            local = torch.full((self.num_envs, len(self.link_names), 2, 3), float("nan"))
            for env in self.present_env_ids:
                scale = torch.tensor([self._scales_by_env[env][name] for name in self.link_names])
                local[env] = usd_bounds(self.get_prim(env), self.link_names) * scale[:, None, None]
            self._link_bounds = local.to(links)
        boxes = self._link_bounds[list(ids)]
        valid = boxes[..., 0, 0].isfinite()
        bounds = transform_bounds(boxes.flatten(0, 1), Pose(links.flatten(0, 1))).reshape_as(boxes)
        low, high = bounds.unbind(2)
        low = low.masked_fill(~valid[..., None], float("inf")).amin(1)
        high = high.masked_fill(~valid[..., None], -float("inf")).amax(1)
        result = torch.stack((low, high), dim=1)
        if frame == "env":
            result -= self._origins[list(ids), None].to(result)
        return result.masked_fill(~valid.any(1)[:, None, None], float("nan"))

    def get_link_poses(self, link_name, env_ids=None, *, frame="world"):
        ids = self._ids(env_ids)
        if link_name not in self.link_names:
            raise KeyError(f"Unknown articulation link {link_name!r}")
        result = Pose(self._field("body_link_pose_w", ids)[:, self.link_names.index(link_name)])
        if frame == "env":
            result.p = result.p - self._origins[list(ids)].to(result.p)
        elif frame != "world":
            raise ValueError("Link frame must be world or env")
        return result

    def get_points(self, point_type, *, env_ids=None, frame="world", mode=None):
        frame = {"local": "env"}.get(mode, mode) if mode is not None else frame
        ids = self._ids(env_ids)
        if point_type not in self.POINTS:
            raise ValueError(f"Unknown point type: {point_type}")
        if frame not in ("actor", "world", "env"):
            raise ValueError("Point frame must be actor, world or env")
        links = Pose(self._field("body_link_pose_w", ids)).to_transformation_matrix()
        rows = []
        for row, env in enumerate(ids):
            if env not in self.present_env_ids:
                matrices, _ = self._point_records(point_type, self.present_env_ids[0])
                transforms = torch.eye(4, device=links.device, dtype=links.dtype).repeat(len(matrices), 1, 1)
                rows.append(Pose.from_matrix(transforms)[:])
                continue
            matrices, names = self._point_records(point_type, env)
            if names:
                local = torch.stack([self._scaled_point(matrix, name, env) for matrix, name in zip(matrices, names)]).to(links)
                transforms = links[row, [self.link_names.index(name) for name in names]] @ local
            else:
                transforms = links.new_empty((0, 4, 4))
            if frame == "actor":
                transforms = torch.linalg.inv(self.get_poses((env,)).to_transformation_matrix())[0] @ transforms
            elif frame == "env":
                transforms = transforms.clone()
                transforms[..., :3, 3] -= self._origins[env].to(transforms)
            rows.append(Pose.from_matrix(transforms)[:])
        values, starts = self.pack_rows(rows)
        return Pose(values), starts

    def get_qpos(self, env_ids=None):
        return self._field("joint_pos", self._ids(env_ids)) * self._signs

    def get_qvel(self, env_ids=None):
        return self._field("joint_vel", self._ids(env_ids)) * self._signs

    def get_qlimits(self, env_ids=None):
        limits = self._field("joint_pos_limits", self._ids(env_ids)) * self._signs[None, :, None]
        return torch.sort(limits, dim=-1).values

    get_joint_limits = get_qlimits

    def get_joint_position(self, joint_name, env_ids=None):
        return self.get_qpos(env_ids)[:, self.joint_names.index(joint_name)]

    def _positions(self, value, ids, *, tolerance=0.):
        self.require_present(ids)
        positions = torch.as_tensor(value, device=self.device, dtype=self.get_qpos(ids).dtype)
        if positions.shape == (len(self.joint_names),):
            positions = positions.expand(len(ids), -1)
        if positions.shape != (len(ids), len(self.joint_names)) or not torch.isfinite(positions).all():
            raise ValueError("qpos requires finite [joint] or [selected_env, joint] values")
        limits = self.get_qlimits(ids)
        if ((positions < limits[..., 0] - tolerance) | (positions > limits[..., 1] + tolerance)).any():
            raise ValueError("qpos exceeds joint limits")
        return positions.clamp(limits[..., 0], limits[..., 1])

    def _velocities(self, value, ids):
        self.require_present(ids)
        velocities = torch.as_tensor(value, device=self.device, dtype=self.get_qvel(ids).dtype)
        if velocities.shape == (len(self.joint_names),):
            velocities = velocities.expand(len(ids), -1)
        if velocities.shape != (len(ids), len(self.joint_names)) or not torch.isfinite(velocities).all():
            raise ValueError("qvel requires finite [joint] or [selected_env, joint] values")
        return velocities

    def set_qvel(self, qvel, env_ids=None):
        """Write joint velocity state and synchronize its actuator target."""
        ids = self._ids(env_ids)
        value = self._velocities(qvel, ids) * self._signs
        native_ids = self._native_ids(ids)
        self.native.write_joint_velocity_to_sim_index(
            velocity=value, env_ids=native_ids)
        self.native.actuators.target_command.set_velocity_index(
            value=value, env_ids=native_ids)

    def set_qpos(self, qpos, env_ids=None, *, velocity=None):
        """Write joint position immediately, optionally replacing velocity.

        This teleports the selected articulation instances.  It is deliberately
        separate from :meth:`set_target_qpos`, which lets configured actuators
        approach a command over subsequent simulation steps.  Omitting
        ``velocity`` preserves the live velocity; pass an explicitly shaped
        zero velocity when a stationary state is required.
        """
        ids = self._ids(env_ids)
        value = self._positions(qpos, ids) * self._signs
        if velocity is not None:
            velocity = self._velocities(velocity, ids) * self._signs
        native_ids = self._native_ids(ids)
        self.native.write_joint_position_to_sim_index(position=value, env_ids=native_ids)
        if velocity is not None:
            self.native.write_joint_velocity_to_sim_index(
                velocity=velocity, env_ids=native_ids)
        # A later scene write must not pull a stale actuator target back toward
        # the pre-teleport state.
        self.native.actuators.target_command.set_position_index(value=value, env_ids=native_ids)
        if velocity is not None:
            self.native.actuators.target_command.set_velocity_index(
                value=velocity, env_ids=native_ids)

    def _selected_joints(self, joint_names):
        if joint_names is None:
            names = self.joint_names
        elif isinstance(joint_names, str):
            names = (joint_names,)
        else:
            names = tuple(joint_names)
        if not names or len(set(names)) != len(names) or any(name not in self.joint_names for name in names):
            raise ValueError("joint_names must be unique known articulation joints")
        return names, tuple(self.joint_names.index(name) for name in names)

    def _selected_values(self, value, ids, joints, *, label):
        self.require_present(ids)
        tensor = torch.as_tensor(value, device=self.device, dtype=self.get_qpos(ids).dtype)
        try:
            tensor = torch.broadcast_to(tensor, (len(ids), len(joints)))
        except RuntimeError as exc:
            raise ValueError(
                f"{label} must broadcast to [selected_env, selected_joint]") from exc
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{label} must be finite")
        return tensor

    def _selected_positions(self, value, ids, joints, *, label):
        tensor = self._selected_values(value, ids, joints, label=label)
        limits = self.get_qlimits(ids)[:, joints]
        if ((tensor < limits[..., 0]) | (tensor > limits[..., 1])).any():
            raise ValueError(f"{label} exceeds selected joint limits")
        return tensor

    def set_target_qpos(self, qpos, env_ids=None, *, joint_names=None):
        """Set actuator position targets without changing current joint state.

        Targets are consumed by the normal scene write/step cycle.  This method
        neither advances simulation nor guarantees convergence: passive joints
        (for example, zero-stiffness drives) may not move toward the target.
        """
        ids = self._ids(env_ids)
        _, joints = self._selected_joints(joint_names)
        target = self._selected_positions(qpos, ids, joints, label="qpos target")
        self.native.actuators.target_command.set_position_index(
            value=target * self._signs[list(joints)], joint_ids=self._native_ids(joints),
            env_ids=self._native_ids(ids))

    def set_target_qvel(self, qvel, env_ids=None, *, joint_names=None):
        """Set actuator velocity targets without changing current joint state."""
        ids = self._ids(env_ids)
        _, joints = self._selected_joints(joint_names)
        target = self._selected_values(qvel, ids, joints, label="qvel target")
        self.native.actuators.target_command.set_velocity_index(
            value=target * self._signs[list(joints)], joint_ids=self._native_ids(joints),
            env_ids=self._native_ids(ids))

    def qpos_reached(self, qpos, env_ids=None, *, joint_names=None,
                     atol=1e-3, velocity_atol=1e-2):
        """Return one bool per selected env after checking position and settling.

        This is an instantaneous live-state predicate.  Scheduling simulation
        steps and enforcing a timeout belong to the caller.
        """
        if (not math.isfinite(atol) or atol < 0 or not math.isfinite(velocity_atol)
                or velocity_atol < 0):
            raise ValueError("qpos tolerances must be finite and nonnegative")
        ids = self._ids(env_ids)
        _, joints = self._selected_joints(joint_names)
        target = self._selected_positions(qpos, ids, joints, label="qpos target")
        position_ok = (self.get_qpos(ids)[:, joints] - target).abs().le(atol).all(dim=-1)
        velocity_ok = self.get_qvel(ids)[:, joints].abs().le(velocity_atol).all(dim=-1)
        return position_ok & velocity_ok

    def reset(self, env_ids=None):
        ids = self._ids(env_ids)
        if self.cfg.metadata.get("scene_owned_reset"):
            return  # InteractiveScene already restored the persisted world baseline.
        ids = tuple(env for env in ids if env in self.present_env_ids)
        if not ids:
            return
        initial = self._initial_qpos[list(ids)]
        self.set_qpos(initial, ids, velocity=torch.zeros_like(initial))

    def predict_link_poses(self, qpos, *, env_ids=None, frame="env"):
        ids = self._ids(env_ids)
        values = self._positions(qpos, ids, tolerance=1e-5)
        rows = []
        for row, env in enumerate(ids):
            description = self._descriptions[env]
            roots = {name: self.get_link_poses(name, (env,), frame=frame).to_transformation_matrix()
                     for name in description["kinematics"]["root_links"]}
            rows.append(forward_kinematics(description, roots, values[row:row+1]))
        return {name: torch.cat([row[name] for row in rows]) for name in self.link_names}

    def get_point_at_qpos(self, point_type, index, qpos, *, env_ids=None, frame="env"):
        ids = self._ids(env_ids)
        links = self.predict_link_poses(qpos, env_ids=ids, frame=frame)
        rows = []
        for row, env in enumerate(ids):
            matrices, bases = self._point_records(point_type, env)
            if type(index) is not int or index < 0 or index >= len(bases):
                raise IndexError("Semantic point index out of range")
            base = bases[index]
            rows.append(links[base][row] @ self._scaled_point(matrices[index], base, env).to(links[base]))
        return Pose.from_matrix(torch.stack(rows))

    def sample_point_trajectory(self, point_type, index, target_qpos, *, env_ids=None,
                                max_joint_step=.0872664626, max_position_step=.02,
                                include_start=False, frame="env"):
        ids = self._ids(env_ids)
        start = self._positions(self.get_qpos(ids), ids, tolerance=1e-5)
        target = self._positions(target_qpos, ids)
        step = torch.as_tensor(max_joint_step, device=start.device, dtype=start.dtype)
        if step.ndim > 1 or step.numel() not in (1, len(self.joint_names)) or not torch.isfinite(step).all() or (step <= 0).any():
            raise ValueError("max_joint_step must be finite, positive and scalar or per joint")
        if max_position_step is not None and (not float("inf") > max_position_step > 0):
            raise ValueError("max_position_step must be finite and positive")
        count = max(1, int(torch.ceil(((target - start).abs() / step).max())))
        for _ in range(12):
            samples = [self.get_point_at_qpos(point_type, index, start + (target-start) * i/count,
                                             env_ids=ids, frame=frame)[:] for i in range(count + 1)]
            path = torch.stack(samples, dim=1)
            distance = torch.linalg.vector_norm(path[:, 1:, :3] - path[:, :-1, :3], dim=-1).max()
            if max_position_step is None or distance <= max_position_step + 1e-7:
                return path if include_start else path[:, 1:]
            count *= max(2, int(torch.ceil(distance / max_position_step)))
        raise RuntimeError("Unable to satisfy articulation point trajectory spacing")

    def set_properties(self, damping=None, stiffness=None, friction=None, force_limit=None,
                       joint_names=None, *, env_ids=None):
        """Edit live joint/drive properties without commanding joint motion."""
        ids = self._ids(env_ids)
        _, joints = self._selected_joints(joint_names)
        writes = []
        for suffix, argument, value in (("damping", "damping", damping), ("stiffness", "stiffness", stiffness),
                ("friction_coefficient", "joint_friction_coeff", friction), ("effort_limit", "limits", force_limit)):
            if value is None:
                continue
            tensor = torch.as_tensor(value, device=self.device, dtype=torch.float32)
            tensor = torch.broadcast_to(tensor, (len(ids), len(joints)))
            if not torch.isfinite(tensor).all() or (tensor < 0).any():
                raise ValueError("Joint drive properties must be finite and nonnegative")
            writes.append((suffix, argument, tensor))
        for suffix, argument, tensor in writes:
            getattr(self.native, f"write_joint_{suffix}_to_sim_index")(**{argument: tensor}, joint_ids=self._native_ids(joints), env_ids=self._native_ids(ids))

    def collect(self, env_ids=None):
        return {**super().collect(env_ids), "qpos": self.get_qpos(env_ids).detach().to("cpu", copy=True),
                "qvel": self.get_qvel(env_ids).detach().to("cpu", copy=True)}

    def get_info(self):
        return {**super().get_info(), **self.describe()}


ArticulationActorCfg = ArticulationCfg
__all__ = ["ArticulationActor", "ArticulationCfg", "ArticulationActorCfg",
           "forward_kinematics", "read_usd_kinematics"]
