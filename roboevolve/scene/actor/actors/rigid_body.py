from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Mapping

import torch

from roboevolve.scene.actor.actors.base_actor import BaseActor, BaseActorCfg
from roboevolve.utils.indexing import as_tensor

from .bounds import transform_bounds, usd_bounds


def configure_body(prim, stage, *, fixed=False, drives=False):
    """Configure support bodies, optional joint drives and contact reporting.

    Pass this as a configure_prim callback. It authors the supplied scene stage,
    never the source asset file, and preserves existing drive parameters.
    """
    from pxr import UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims
    from isaaclab.sim import activate_contact_sensors

    has_rigid_body = False
    schemas = (UsdPhysics.RigidBodyAPI, UsdPhysics.Joint) if drives else UsdPhysics.RigidBodyAPI
    for body in schema_prims(prim, schemas):
        if drives and body.IsA(UsdPhysics.RevoluteJoint):
            UsdPhysics.DriveAPI.Apply(body, "angular")
        elif drives and body.IsA(UsdPhysics.PrismaticJoint):
            UsdPhysics.DriveAPI.Apply(body, "linear")
        if body.HasAPI(UsdPhysics.RigidBodyAPI):
            has_rigid_body = True
            if fixed:
                UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr(True)
    # Collision-only static supports cannot own rigid-body contact reports.
    # Their dynamic counterparts still report contacts with these colliders.
    if has_rigid_body or not fixed:
        activate_contact_sensors(str(prim.GetPath()), stage=stage)


@dataclass
class RigidBodyCfg(BaseActorCfg):
    actor_type: Any = "rigid"
    mass: float | None = None
    kinematic: bool = False
    disable_gravity: bool | None = None
    rigid_props: Any = None
    collision_props: Any = None


def _mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value):
        return asdict(value)
    return {name: getattr(value, name) for name in dir(value)
            if not name.startswith("_") and not callable(getattr(value, name))}


def _set_attr(api: Any, name: str, value: Any) -> bool:
    if "_" in name:
        head, *tail = name.split("_")
        name = head + "".join(part[:1].upper() + part[1:] for part in tail)
    creator = getattr(api, f"Create{name[0].upper()}{name[1:]}Attr", None)
    if creator is None:
        return False
    creator().Set(value)
    return True


def _set_schema_attr(prim: Any, namespace: str, name: str, value: Any) -> None:
    """Set a schema attribute without importing an optional PhysX Python module."""
    from pxr import Sdf
    attr_name = f"{namespace}:{name}"
    attr = prim.GetAttribute(attr_name)
    if not attr:
        if isinstance(value, bool):
            value_type = Sdf.ValueTypeNames.Bool
        elif isinstance(value, int):
            value_type = Sdf.ValueTypeNames.Int
        elif isinstance(value, float):
            value_type = Sdf.ValueTypeNames.Float
        else:
            value_type = Sdf.ValueTypeNames.Float3
        attr = prim.CreateAttribute(attr_name, value_type)
    attr.Set(value)


class RigidBody(BaseActor):
    """Rigid-body Actor that authors and reads USD physics schemas directly."""
    actor_type = "rigid_body"

    def __init__(self, cfg: RigidBodyCfg, *, prim_paths=None, env_origins=None, native=None, layout_manager=None) -> None:
        super().__init__(cfg, prim_paths=prim_paths, env_origins=env_origins, native=native, layout_manager=layout_manager)

        self._layout_manager = layout_manager
        self._local_bounds = None

    @property
    def bbox(self):
        return self.get_bbox(frame="env")

    def get_bbox(self, env_ids=None, *, frame="env"):
        """Live metric AABB [env, min/max, xyz] in env or world coordinates."""
        ids = self._ids(env_ids)
        pose = self.get_poses(ids, frame=frame)
        if self._local_bounds is None:
            cfg = self.cfg
            if cfg.resource_paths:
                entries = (self._layout_manager.load_actor(cfg.resource_type, path) for path in cfg.resource_paths)
                local = self._layout_manager.get_bboxes(entry.resource for entry in entries)
            elif cfg.metadata.get("layout_bbox") is not None:
                local = torch.as_tensor(cfg.metadata["layout_bbox"]).expand(self.num_envs, 2, 3)
            else:
                local = torch.full((self.num_envs, 2, 3), float("nan"))
                for env in self.present_env_ids:
                    local[env] = usd_bounds(self.get_prim(env))[0]
            self._local_bounds = (local * self.scale).to(pose.p)
        bounds = transform_bounds(self._local_bounds[list(ids)], pose)
        missing = [i for i, env in enumerate(ids) if env not in self.present_env_ids]
        if missing:
            bounds[missing] = float("nan")
        return bounds

    def initialize(self, prim_paths=None) -> "RigidBody":
        super().initialize(prim_paths)
        if self.cfg.rigid_props is not None:
            self.set_rigid_properties(self.cfg.rigid_props)
        if self.cfg.collision_props is not None:
            self.set_collision_properties(self.cfg.collision_props)
        if self.cfg.kinematic:
            self.set_rigid_properties({"kinematic_enabled": True})
        if self.cfg.disable_gravity is not None:
            self.set_rigid_properties({"disable_gravity": self.cfg.disable_gravity})
        if self.cfg.mass is not None:
            self.set_mass(self.cfg.mass)
        return self

    def get_position(self, env_id: int = 0) -> torch.Tensor:
        return self.get_pose(env_id).p[0].clone()

    def set_position(self, position: Any, env_id: int = 0) -> None:
        pose = self.get_pose(env_id)
        pose.p = position
        self.set_pose(pose, env_id)

    def get_velocity(self, env_ids: Any = None) -> torch.Tensor | None:
        ids = self._ids(env_ids)
        if self.native is not None:
            value = as_tensor(self.native.data.root_link_vel_w)
            indices = torch.as_tensor(ids, device=value.device, dtype=torch.long)
            return value.index_select(0, indices).clone()
        from pxr import UsdPhysics
        rows = []
        for index in ids:
            api = UsdPhysics.RigidBodyAPI(self.get_prim(index))
            linear = api.GetVelocityAttr().Get() or (0.0, 0.0, 0.0)
            angular = api.GetAngularVelocityAttr().Get() or (0.0, 0.0, 0.0)
            rows.append((*linear, *angular))
        return torch.tensor(rows, dtype=torch.float32)

    def set_velocity(self, velocity: Any, env_ids: Any = None) -> None:
        ids = self._ids(env_ids)
        self.require_present(ids)
        value = torch.as_tensor(velocity, dtype=torch.float32, device=self.device)
        if value.ndim == 1:
            value = value.reshape(1, -1).expand(len(ids), -1)
        if value.shape != (len(ids), 6):
            raise ValueError("velocity must have shape (len(env_ids), 6).")
        if self.native is not None:
            self.native.write_root_velocity_to_sim_index(root_velocity=value, env_ids=torch.as_tensor(ids, device=value.device))
            return
        from pxr import UsdPhysics
        for row, index in zip(value.detach().cpu(), ids):
            api = UsdPhysics.RigidBodyAPI.Apply(self.get_prim(index))
            api.CreateVelocityAttr().Set(tuple(row[:3].tolist()))
            api.CreateAngularVelocityAttr().Set(tuple(row[3:].tolist()))

    def get_mass(self, env_ids: Any = None) -> torch.Tensor | None:
        ids = self._ids(env_ids)
        if self.native is not None:
            mass = as_tensor(self.native.data.body_mass)
            indices = torch.as_tensor(ids, device=mass.device, dtype=torch.long)
            return mass.index_select(0, indices).clone()
        from pxr import UsdPhysics
        values = []
        for index in ids:
            value = UsdPhysics.MassAPI(self.get_prim(index)).GetMassAttr().Get()
            values.append(None if value is None else float(value))
        if all(value is None for value in values):
            return None
        return torch.tensor(values, dtype=torch.float32)

    def set_mass(self, mass: Any, env_ids: Any = None) -> None:
        ids = self._ids(env_ids)
        self.require_present(ids)
        values = torch.as_tensor(mass, dtype=torch.float32, device=self.device).reshape(-1)
        if values.numel() == 1:
            values = values.repeat(len(ids))
        if values.numel() != len(ids) or torch.any(values <= 0) or not torch.isfinite(values).all():
            raise ValueError("mass must be positive and finite.")
        if self.native is not None:
            self.native.set_masses_index(masses=values[:, None], body_ids=torch.tensor([0], device=values.device),
                   env_ids=torch.as_tensor(ids, device=values.device))
            return
        from pxr import UsdPhysics
        for value, index in zip(values.detach().cpu().tolist(), ids):
            UsdPhysics.MassAPI.Apply(self.get_prim(index)).CreateMassAttr().Set(float(value))

    def set_rigid_properties(self, properties: Any) -> None:
        from pxr import Usd, UsdPhysics
        values = _mapping(properties)
        for index in self.present_env_ids:
            prim = self.get_prim(index)
            rigid = UsdPhysics.RigidBodyAPI.Apply(prim)
            # The PhysX schema is optional in USD-only tools; authored values
            # remain valid custom schema properties when the plugin is absent.
            if Usd.SchemaRegistry.GetTypeFromSchemaTypeName("PhysxRigidBodyAPI"):
                prim.ApplyAPI("PhysxRigidBodyAPI")
            for key, value in values.items():
                if value is None:
                    continue
                if key == "rigid_body_enabled":
                    rigid.CreateRigidBodyEnabledAttr().Set(bool(value))
                elif key in ("kinematic", "kinematic_enabled"):
                    _set_schema_attr(prim, "physxRigidBody", "kinematicEnabled", bool(value))
                elif key == "disable_gravity":
                    _set_schema_attr(prim, "physxRigidBody", "disableGravity", bool(value))
                else:
                    _set_schema_attr(prim, "physxRigidBody", key, value)
        self.cfg.rigid_props = properties

    def set_collision_properties(self, properties: Any) -> None:
        from pxr import UsdPhysics
        values = _mapping(properties)
        for index in self.present_env_ids:
            api = UsdPhysics.CollisionAPI.Apply(self.get_prim(index))
            for key, value in values.items():
                if value is None:
                    continue
                if key == "collision_enabled":
                    api.CreateCollisionEnabledAttr().Set(bool(value))
                else:
                    _set_attr(api, key, value)
        self.cfg.collision_props = properties


RigidBodyActor = RigidBody

__all__ = ["RigidBody", "RigidBodyActor", "RigidBodyCfg"]
