"""The process-local Actor manager owned by exactly one BaseScene."""
from __future__ import annotations

from dataclasses import dataclass

from copy import deepcopy
from typing import Any, Iterator

import torch

from roboevolve.utils.indexing import find_scene_component, resolve_prim_paths
from roboevolve.utils.routing import PathRouter
from roboevolve.scene.layout import InstanceBinding

from roboevolve.scene.actor.actors.cloth import ClothActor
from roboevolve.scene.actor.actors.fluid import FluidActor
from roboevolve.scene.actor.actors.base_actor import BaseActor, BaseActorCfg
from roboevolve.scene.actor.actors.prim import PrimActor
from roboevolve.scene.actor.actors.rigid_body import RigidBody
from roboevolve.scene.actor.actors.articulation import ArticulationActor


def _actor_class(kind, cfg=None):
    if isinstance(kind, type) and issubclass(kind, BaseActor):
        return kind
    if str(kind).lower() == "prim":
        return PrimActor
    if str(kind).lower() == "fluid":
        from roboevolve.scene.actor.actors.fluid.vessel import VesselFluidActor
        return VesselFluidActor
    if str(kind).lower() == "cloth":
        return ClothActor
    if str(kind).lower() == "articulation":
        return ArticulationActor
    return RigidBody if str(kind).lower() in {"static", "rigid", "rigid_body", "kinematic"} else BaseActor


@dataclass
class ActorManagerCfg:
    auto_initialize: bool = False


class ActorManager:
    """Bind registered Actor cfgs to concrete prim paths in one World.

    Unlike Robot/Sensor service registries this object is deliberately not a
    ``WorldRegistry``. It contains no world-id map and no serializable native
    handle crosses the Runtime process boundary.
    """

    def __init__(self, cfg: ActorManagerCfg | None = None, *, world: Any | None = None,
                 runtime: Any | None = None) -> None:
        self.cfg = cfg if cfg is not None else ActorManagerCfg()
        self.world = world
        self.runtime = runtime
        self._actors: dict[str, BaseActor] = {}
        self.pre_step = self.post_step = None
        self._configs: dict[str, BaseActorCfg] = {}
        # Runtime-created physics attachments.  Keys include the environment
        # because replicated actors have distinct USD prims and joints.
        self._attachments: dict[tuple[str, int], str] = {}
        self._initialized = False
        self._closed = False
        self.register_observation()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ActorManager is closed.")

    def register_observation(self):
        self._observations = PathRouter()
        self._observations.register("<name>/exists", self._read_exists)
        self._observations.register("<name>/bbox", lambda name, env_ids: self.get(name).get_bbox(env_ids))
        self._observations.register("<name>/pose", self._read_pose, frame="env")
        self._observations.register("<name>/pose/<frame>", self._read_pose)
        self._observations.register("<name>/surface_pose", lambda name, env_ids:
            self.get(name).get_surface_poses(env_ids)[:])
        self._observations.register("<name>/point/<point_type>", self._read_points, frame="env")
        self._observations.register("<name>/point/<point_type>/<frame>", self._read_points)
        self._observations.register("<name>/qpos", lambda name, env_ids: self.get(name).get_qpos(env_ids))
        self._observations.register("<name>/qvel", lambda name, env_ids: self.get(name).get_qvel(env_ids))
        self._observations.register("<name>/qlimits", lambda name, env_ids: self.get(name).get_qlimits(env_ids))
        self._observations.register("<name>/link/<link>/pose", self._read_link_pose, frame="env")
        self._observations.register("<name>/link/<link>/pose/<frame>", self._read_link_pose)
        self._observations.register("<name>/particles/env", lambda name, env_ids:
            self.get(name).particles(env_ids, velocities=False))
        self._observations.register("<name>/particle_velocities/env", lambda name, env_ids:
            self.get(name).particles(env_ids, velocities=True))

    def add(self, actor: BaseActor, name: str | None = None) -> BaseActor:
        self._check_open()
        actor_name = actor.name if name is None else str(name).strip()
        if not actor_name or actor_name != actor.name:
            raise ValueError("Actor name must match the actor configuration.")
        if actor_name in self._actors:
            raise ValueError(f"Actor already exists: {actor_name!r}.")
        owner = actor._owner
        if owner is not None and owner is not self:
            raise ValueError(f"Actor {actor_name!r} is already owned by another ActorManager.")
        actor._owner = self
        self._actors[actor_name] = actor
        if self._initialized:
            try:
                actor.initialize()
                self._publish_instance_paths()
            except BaseException:
                self._actors.pop(actor_name, None)
                actor._owner = None
                raise
        if self._initialized:
            self._bind_step_hooks()
        return actor

    def _bind_step_hooks(self):
        # Only overrides require a Python call. Empty groups keep native folding enabled.
        def combine(method):
            hooks = tuple(getattr(actor, method) for actor in self._actors.values()
                          if getattr(type(actor), method) is not getattr(BaseActor, method))

            def call(dt):
                for hook in hooks:
                    hook(dt)

            return call if hooks else None

        self.pre_step = combine("pre_physics_step")
        self.post_step = combine("post_physics_step")

    def create(self, cfg: BaseActorCfg, **kwargs: Any) -> BaseActor:
        """Register one cfg during architecture construction.

        Native handles are intentionally absent here.  ``initialize`` binds
        the registered cfg to the InteractiveScene object after Isaac Lab has
        created the batched view.
        """
        self._check_open()
        if cfg.name in self._configs:
            raise ValueError(f"Actor already exists: {cfg.name!r}.")
        cfg = deepcopy(cfg)
        cfg.num_envs = int(kwargs.pop("env_nums", self.world.cfg.scene.num_envs))
        actor_type = cfg.actor_type
        actor_cls = _actor_class(actor_type, cfg)
        self._configs[cfg.name] = cfg
        try:
            return self.add(actor_cls(cfg, layout_manager=self.world.layout_manager, **kwargs))
        except BaseException:
            self._configs.pop(cfg.name, None)
            raise

    def _declarations(self) -> tuple[Any, ...]:
        return tuple(self._configs.values())

    def configs(self) -> tuple[BaseActorCfg, ...]:
        return tuple(self._configs.values())

    def get(self, name: str) -> BaseActor:
        try:
            return self._actors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown Actor: {name!r}") from exc

    def _publish_instance_paths(self):
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            resources.publish_instance_bindings("actor", {
                a.name: InstanceBinding(a.prim_paths, a.present_env_ids)
                for a in self._actors.values()
            })

    def remove(self, name: str, *, destroy: bool = True) -> BaseActor:
        actor = self._actors.pop(name)
        self._bind_step_hooks()
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            resources.forget_instance_binding("actor", name)
        try:
            if destroy:
                actor.destroy()
        finally:
            actor._owner = None
        return actor

    def names(self) -> tuple[str, ...]:
        return tuple(self._actors)

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        """Actor state is refreshed by the native scene update."""

    def available_keys(self) -> tuple[str, ...]:
        basic = tuple(key for name, actor in self._actors.items() for key in (
            f"{name}/pose", f"{name}/exists", *(f"{name}/point/{kind}/{frame}" for kind in actor.POINTS
                             for frame in ("actor", "env", "world"))))
        articulated = tuple(key for name, actor in self._actors.items() if isinstance(actor, ArticulationActor)
                            for key in (f"{name}/qpos", f"{name}/qvel", f"{name}/qlimits",
                                *(f"{name}/link/{link}/pose" for link in actor.link_names)))
        surfaces = tuple(f"{name}/surface_pose" for name, actor in self._actors.items() if actor.has_surface)
        particles = tuple(f'{name}/{field}/env' for name, actor in self._actors.items()
                          if isinstance(actor, ClothActor) or (isinstance(actor, FluidActor) and actor.has_particles)
                          for field in ('particles', 'particle_velocities'))
        bounds = tuple(f"{name}/bbox" for name, actor in self._actors.items()
                       if isinstance(actor, (RigidBody, ArticulationActor)))
        return basic + articulated + surfaces + particles + bounds

    def descriptions(self) -> dict[str, Any]:
        return {name: actor.describe() for name, actor in self._actors.items()
                if isinstance(actor, (ArticulationActor, ClothActor, FluidActor)) and actor.is_initialized}

    def read_observation(self, key: str, *, env_ids: Any = None) -> Any:
        name, _, field = key.partition('/')
        if name in self._actors and isinstance(self.get(name), PrimActor) and field not in ('pose', 'pose/env', 'pose/world', 'exists'):
            raise KeyError(f'PrimActor only exposes pose/exists: {key}')
        return self._observations.read(key, env_ids=env_ids)

    def _read_exists(self, name: str, env_ids: Any) -> torch.Tensor:
        result = torch.zeros(self.world.cfg.scene.num_envs, dtype=torch.bool, device=self.world.device)
        if name in self._actors:
            result[list(self.get(name).present_env_ids)] = True
        return result if env_ids is None else result[list(env_ids)]

    def _read_pose(self, name: str, frame: str, env_ids: Any) -> torch.Tensor:
        return self.get(name).get_poses(env_ids, frame=frame)[:]

    def _read_points(self, name: str, point_type: str, frame: str, env_ids: Any):
        return self.get(name).get_points(point_type, env_ids=env_ids, frame=frame)

    def _read_link_pose(self, name: str, link: str, frame: str, env_ids: Any) -> torch.Tensor:
        return self.get(name).get_link_poses(link, env_ids, frame=frame)[:]

    def values(self) -> tuple[BaseActor, ...]:
        return tuple(self._actors.values())

    def items(self) -> tuple[tuple[str, BaseActor], ...]:
        return tuple(self._actors.items())

    def __contains__(self, name: str) -> bool:
        return name in self._actors

    def __getitem__(self, name: str) -> BaseActor:
        return self.get(name)

    def __iter__(self) -> Iterator[BaseActor]:
        return iter(self._actors.values())

    def __len__(self) -> int:
        return len(self._actors)

    @staticmethod
    def _native_for(scene: Any, name: str) -> Any | None:
        return find_scene_component(
            scene,
            name,
            ("rigid_objects", "_rigid_objects", "articulations", "_articulations"),
        )

    def _cfg_paths(self, cfg: BaseActorCfg, env_nums: int, scene: Any) -> tuple[str, ...]:
        if cfg.actor_type == 'fluid':
            # Particle prims are created by the renderer during actor binding.
            return tuple(cfg.prim_path.replace('{ENV_REGEX_NS}', path)
                         for path in scene.env_prim_paths)
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            return resources.instance_paths(
                cfg.prim_path, num_envs=env_nums, prim_paths=cfg.metadata.get("prim_paths"))
        return resolve_prim_paths(cfg.metadata.get("prim_paths"), cfg.prim_path, env_nums,
                                  stage=getattr(scene, "stage", None))

    def initialize(self, *, env_nums: int | None = None, sim: Any = None,
                   scene: Any = None) -> None:
        self._check_open()
        if self.world is None:
            raise RuntimeError("ActorManager requires an owning BaseScene.")
        if self._initialized:
            return
        scene = scene if scene is not None else self.world.scene
        env_nums = int(env_nums if env_nums is not None else self.world.cfg.scene.num_envs)
        origins = scene.env_origins
        created: list[BaseActor] = []
        try:
            for cfg in self._declarations():
                kind = cfg.actor_type
                actor_cls = _actor_class(kind)
                native = None if actor_cls is PrimActor else self._native_for(scene, cfg.name)
                if actor_cls is ArticulationActor and native is None:
                    raise KeyError(f"Scene has no articulation actor component {cfg.name!r}.")
                if (actor_cls is RigidBody and native is None
                        and str(kind).lower() != "static" and not cfg.metadata.get("prim_paths")):
                    raise KeyError(f"Scene has no rigid actor component {cfg.name!r}.")
                paths = self._cfg_paths(cfg, env_nums, scene)
                # Isaac Lab owns the asset and its batched data view.  Keep the
                # complete handle as a borrowed reference so BaseActor/RigidBody
                # can use ``native.data`` and ``write_*_to_sim_index`` instead
                # of falling back to one USD lookup per environment.
                native_hook = native
                actor = self._actors.get(cfg.name)
                if actor is None:
                    actor = actor_cls(cfg, prim_paths=paths, env_origins=origins, native=native_hook,
                                      layout_manager=self.world.layout_manager)
                    self.add(actor)
                    created.append(actor)
                else:
                    actor._native = native_hook
                    actor._paths = paths
                    actor._origins = torch.as_tensor(origins).detach().clone() if origins is not None else actor._origins
            for actor in sorted(self._actors.values(), key=lambda value: isinstance(value, FluidActor)):
                if not actor.is_initialized:
                    actor.initialize()
        except BaseException:
            for actor in created:
                self._actors.pop(actor.name, None)
                actor._owner = None
                actor.close()
            self._bind_step_hooks()
            raise
        self._bind_step_hooks()
        self._publish_instance_paths()
        self._initialized = True

    def reset(self, env_ids: Any = None) -> None:
        if env_ids is None:
            ids = tuple(range(self.world.cfg.scene.num_envs))
        elif isinstance(env_ids, torch.Tensor):
            ids = tuple(int(value) for value in env_ids.reshape(-1).tolist())
        elif isinstance(env_ids, (tuple, list)):
            ids = tuple(int(value) for value in env_ids)
        else:
            ids = (int(env_ids),)
        for (actor_name, env_id), joint_path in tuple(self._attachments.items()):
            if env_id in ids:
                self._remove_attachment(actor_name, env_id, joint_path)
        for actor in self._actors.values():
            actor.reset(env_ids)

    def update(self, dt: float = 0.0) -> None:
        for actor in self._actors.values():
            actor.update(dt)

    def apply_interaction(self, interaction: Any) -> bool:
        target = interaction.target
        if target not in self._actors:
            return False
        actor = self._actors[target]
        kind = type(interaction).__name__
        env_ids = interaction.env_ids
        if kind == 'AttachParticles':
            actor.attach(interaction)
            return True
        if kind == 'ReleaseParticles':
            actor.release(interaction)
            return True
        if kind == "SetPose":
            actor.set_poses(
                interaction.pose,
                env_ids,
                frame=str(interaction.metadata.get("frame", "world")),
            )
            return True
        if isinstance(actor, PrimActor):
            raise TypeError(f"PrimActor only supports SetPose, not {kind}")
        if kind == "AttachActor":
            return self._attach_actor(interaction, actor, env_ids)
        if kind == "DetachActor":
            ids = tuple(range(actor.num_envs)) if env_ids is None else tuple(int(value) for value in env_ids)
            for env_id in ids:
                self._remove_attachment(actor.name, env_id, self._attachments.get((actor.name, env_id)))
            # Detaching after a moving articulation can leave a large solver
            # impulse on the free rigid body.  Clear that physical velocity at
            # the release boundary; gravity remains enabled for subsequent
            # frames and the actor is still fully dynamic.
            if isinstance(actor, RigidBody):
                actor.set_velocity(torch.zeros((len(ids), 6), device=actor.device), ids)
            return True
        if kind == "SetVelocity" and isinstance(actor, RigidBody):
            actor.set_velocity(interaction.velocity, env_ids)
            return True
        if kind == "ApplyForce":
            raise NotImplementedError("Force interactions require a direct USD/physics force operation.")
        return False

    def _robot_link_prim(self, robot: Any, env_id: int, link_name: str, stage: Any) -> Any:
        """Resolve a replicated articulation link without assuming one USD layout."""
        path = robot.prim_paths[env_id]
        root = stage.GetPrimAtPath(str(path))
        if not root.IsValid():
            raise RuntimeError(f"Robot prim does not exist: {path}")
        candidates = (str(link_name).strip().lstrip("/"), f"Embodies/aloha_agilex/Links/{str(link_name).strip().lstrip('/')}")
        for relative in candidates:
            prim = stage.GetPrimAtPath(f"{root.GetPath()}/{relative}")
            if prim.IsValid():
                return prim
        suffix = "/" + str(link_name).strip().lstrip("/")
        from roboevolve.utils.usd_structure import schema_prims
        for prim in schema_prims(root, suffix.rsplit("/", 1)[-1]):
            if str(prim.GetPath()).endswith(suffix):
                return prim
        raise RuntimeError(f"Robot link {link_name!r} was not found below {root.GetPath()}")

    def _remove_attachment(self, actor_name: str, env_id: int, joint_path: str | None) -> None:
        if joint_path:
            from isaaclab.sim.utils.stage import get_current_stage
            stage = get_current_stage()
            prim = stage.GetPrimAtPath(joint_path)
            if prim.IsValid():
                stage.RemovePrim(joint_path)
        self._attachments.pop((actor_name, int(env_id)), None)

    @staticmethod
    def _live_robot_link_world(robot: Any, link_name: str, env_id: int) -> Any | None:
        """Read an articulation link pose from Isaac Lab's live tensor view."""
        native = robot.native
        if native is None:
            return None
        names = tuple(native.body_names)
        if link_name not in names:
            return None
        from roboevolve.utils.indexing import as_tensor
        positions = as_tensor(native.data.body_pos_w)
        quaternions = as_tensor(native.data.body_quat_w)
        index = names.index(link_name)
        from roboevolve.utils.pose import Pose
        pose = Pose(torch.cat((positions[env_id, index], quaternions[env_id, index])))
        return pose.to_transformation_matrix()[0]

    @staticmethod
    def _gf_matrix(matrix: torch.Tensor) -> Any:
        """Convert a torch SE(3) matrix to a mutable USD Gf matrix."""
        from pxr import Gf
        from roboevolve.utils.pose import Pose
        pose = Pose.from_matrix(matrix.unsqueeze(0))
        position = pose.p[0]
        quaternion = pose.q[0]
        result = Gf.Matrix4d()
        result.SetRotate(Gf.Rotation(Gf.Quatd(
            float(quaternion[3]), float(quaternion[0]),
            float(quaternion[1]), float(quaternion[2])
        )))
        result.SetTranslateOnly(Gf.Vec3d(
            float(position[0]), float(position[1]), float(position[2])
        ))
        return result

    def _attach_actor(self, interaction: Any, actor: BaseActor, env_ids: Any) -> bool:
        from isaaclab.sim.utils.stage import get_current_stage
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics
        from roboevolve.utils.usd_structure import schema_prims

        robot = self.world.robot_manager.get(str(interaction.parent))
        ids = tuple(range(actor.num_envs)) if env_ids is None else tuple(int(value) for value in env_ids)
        stage = get_current_stage()
        cache = UsdGeom.XformCache()
        for env_id in ids:
            previous = self._attachments.get((actor.name, env_id))
            if previous is not None:
                self._remove_attachment(actor.name, env_id, previous)
            actor_root = stage.GetPrimAtPath(actor.prim_paths[env_id])
            actor_prim = actor_root
            if not actor_prim.HasAPI(UsdPhysics.RigidBodyAPI):
                actor_prim = next(
                    schema_prims(actor_root, UsdPhysics.RigidBodyAPI),
                    actor_root,
                )
            link_prim = self._robot_link_prim(robot, env_id, str(interaction.parent_link), stage)
            if not actor_prim.IsValid() or not link_prim.IsValid():
                raise RuntimeError(f"Cannot attach {actor.name!r}: invalid actor or robot link prim")
            # Isaac Lab keeps dynamic rigid-body state in its tensor view; the
            # USD xform can still contain the authored spawn pose until the
            # next synchronization.  Use the live actor root pose and only
            # take the rigid body's authored local offset from USD.
            root_world_authored = cache.GetLocalToWorldTransform(actor_root).RemoveScaleShear()
            body_world_authored = cache.GetLocalToWorldTransform(actor_prim).RemoveScaleShear()
            # USD/Gf uses row-vector transforms: relative = child_world *
            # parent_world^-1 (the same convention used by Isaac Lab frame
            # utilities).
            body_local = body_world_authored * root_world_authored.GetInverse()
            live_root = actor.get_pose(env_id, frame="world").to_transformation_matrix()[0]
            actor_world = self._gf_matrix(live_root) * body_local
            live_link = self._live_robot_link_world(robot, str(interaction.parent_link), env_id)
            if live_link is None:
                link_world = cache.GetLocalToWorldTransform(link_prim).RemoveScaleShear()
            else:
                link_world = self._gf_matrix(live_link)
            env_path = f"/World/envs/env_{env_id}/evolve_attachments"
            joint_path = f"{env_path}/{actor.name}_{str(interaction.parent_link).replace('/', '_')}"
            joint = UsdPhysics.FixedJoint.Define(stage, Sdf.Path(joint_path))
            joint.CreateBody0Rel().SetTargets([Sdf.Path(str(actor_prim.GetPath()))])
            joint.CreateBody1Rel().SetTargets([Sdf.Path(str(link_prim.GetPath()))])
            local0 = actor_world * actor_world.GetInverse()
            local1 = actor_world * link_world.GetInverse()
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(local0.ExtractTranslation()))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(local0.ExtractRotationQuat()))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(local1.ExtractTranslation()))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(local1.ExtractRotationQuat()))
            max_break = 3.40282347e38
            joint.CreateBreakForceAttr().Set(max_break)
            joint.CreateBreakTorqueAttr().Set(max_break)
            self._attachments[(actor.name, env_id)] = joint_path
        return True

    def apply_mutations(self, mutations: Any) -> None:
        if tuple(mutations):
            raise NotImplementedError("Actor topology mutations require a Scene rebuild/rebind transaction.")

    def collect(self, env_ids: Any = None) -> dict[str, Any]:
        return {name: actor.collect(env_ids) for name, actor in self._actors.items()}

    def close(self) -> None:
        if self._closed:
            return
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            resources.forget_instance_binding("actor")
        errors = []
        for actor in self._actors.values():
            try:
                actor.close()
            except BaseException as exc:
                errors.append(exc)
        for actor in self._actors.values():
            actor._owner = None
        self._actors.clear()
        self.pre_step = self.post_step = None
        self._configs.clear()
        for (actor_name, env_id), joint_path in tuple(self._attachments.items()):
            try:
                self._remove_attachment(actor_name, env_id, joint_path)
            except BaseException as exc:
                errors.append(exc)
        self._attachments.clear()
        self._initialized = False
        self._closed = True
        if errors:
            raise BaseExceptionGroup("ActorManager close failed", errors)


__all__ = ["ActorManager", "ActorManagerCfg"]
