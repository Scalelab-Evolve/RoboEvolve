"""Shared scene declarations for one support surface, one robot and per-env placement."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from random import Random

import torch

from plugin.randomizer import EpisodeRandomizer, episode_rng
from roboevolve.configs import CONFIG_ROOT, read_config
from roboevolve.configs.task_runtime import aloha_tasks, sample_instructions, task_key
from roboevolve.utils.pose import Pose
from roboevolve.scene.actor import configure_body
from task.base_task import TaskCfg, DEFAULT_OBSERVATION_KEYS, sample_models

IDENTITY = (0., 0., 0., 1.)


def workbench_robot_pose(robot_name, profile="default"):
    poses = read_config(CONFIG_ROOT / "world/robot/workbench.yml")
    return poses[profile].get(robot_name, poses["default"].get(robot_name))


@dataclass
class WorkbenchCfg(TaskCfg):
    """Tool and observation defaults for workbench scenes."""

    tools: tuple[str, ...] = ("interaction", "skill")
    observation_keys: list[str] = field(default_factory=lambda: list(DEFAULT_OBSERVATION_KEYS) + [
        "actor/*/qpos", "actor/*/qvel", "actor/*/qlimits", "actor/*/link/*/pose",
    ])
    robot: dict = field(default_factory=dict)
    physics: str | None = None  # Set by tasks that require a specific backend.
    physics_dt: float | None = None
    decimation: int | None = None


class WorkbenchScene:
    """Scene declarations shared by categories that operate at a workbench."""

    policy_available_entity = (
        "robot/robot",
        "sensor/head_camera",
        "sensor/left_camera",
        "sensor/right_camera",
    )
    use_tabletop_collider = False
    replace_table_collision = False
    robot_pose_profile = "default"
    aloha_expert = False
    camera_lookat = (0., -.05, .85)

    def __init__(self, *, robot_name="aloha-agilex", include_sensors=True,
                 spawn_cameras=True, randomize=True, table=None, robot_pose=None,
                 check_table_collision=True, gripper_steps=None, fixed_base=True, drive_profile=None, arm_profile=None):
        super().__init__(WorkbenchCfg(robot=dict(include_sensors=include_sensors,
                                               spawn_cameras=spawn_cameras)))
        if not check_table_collision:
            self.cfg.robot["collision_exclusions"] = ("table",)
        self.robot_name = robot_name
        self.aloha_expert = self.aloha_expert and robot_name in ("aloha-agilex", "aloha-agilex-mobile")
        if self.aloha_expert:
            self.cfg.scheduling = "async"
        self.gripper_steps = gripper_steps
        if robot_name in ("aloha-agilex", "aloha-agilex-mobile"):
            self.cfg.robot.update(expert=self.aloha_expert, gripper_steps=gripper_steps, arm_profile=arm_profile)
        elif robot_name == "lookie_neo_gripper":
            self.cfg.robot.update(fixed_base=fixed_base, drive_profile=drive_profile, gripper_steps=gripper_steps)
        if robot_pose is None:
            robot_pose = workbench_robot_pose(robot_name, self.robot_pose_profile)
        if robot_pose is not None:
            self.cfg.robot["pose"] = tuple(robot_pose)
        self.randomize = bool(randomize)
        self.asset_seed, self.asset_num_envs = 1234, 1
        self.table_options = {"res_path": "table/desk/0", **(table or {})}
        self.assets = {}
        self.placements = {}

    @property
    def replay_key(self):
        """Task IDs include their module, but saved episodes use the original seed key."""
        return task_key(getattr(self, "task_name", None))

    def layout_keys(self, env_ids):
        return dict(task_id=self.replay_key, episode_ids=tuple(self.episode_ids[i] for i in env_ids))

    @cached_property
    def instruction_source(self):
        """Variants share the source task's prompts within their registered category."""
        from task.registry import task_category

        name = type(self).__module__.removeprefix("task.")
        return task_category(name), self.source_task

    def episode_descriptions(self, seed, env_id, episode_id):
        """Use the episode's own draw without advancing the object layout RNG."""
        def get_rng():
            if hasattr(self, "episode_ids"):
                return episode_rng(self.replay_key, self.episode_ids[env_id])
            return Random(f"{seed}:{self.replay_key}:{env_id}:{episode_id}")

        return sample_instructions(self._instructions(env_id), get_rng)

    place_on_first_reset = False

    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        """Replay placements on resident assets without replacing the World topology."""
        if not hasattr(self, "episode_randomizer") or not self.placements:
            if self.place_on_first_reset and episode_ids is None:
                with self.custom_reset(session, shuffle=shuffle) as setup:
                    if setup:
                        self.place_episode(session)
                return session
            return super().reset_session(session, shuffle=shuffle, episode_ids=episode_ids)
        self.reset_scene(session)
        previous = self.episode_ids
        # Placement samples the selected rows together, after draw binds their episode IDs.
        with self.episode_randomizer.draw(
            session.env_ids, lambda _: None, shuffle=shuffle, episode_ids=episode_ids
        ) as rows:
            selected = tuple(i for i in rows if self.place_on_first_reset or previous[i] != self.episode_ids[i])
            if selected:
                batch = session.for_envs(selected)
                self.place_episode(batch)
                batch.tools("scene").update_reset_state()
        return session

    def place_episode(self, session):
        actors = {obj.name: pose for obj, pose in self.placements.items()}
        self.place_actors(session, actors)

    def place_actors(self, session, actors, **options):
        if hasattr(self, "episode_ids"):
            options.update(self.layout_keys(session.env_ids))
        result = session.tools("interaction").place_objects(actors=actors, **options)
        if not result:
            raise RuntimeError(f"{self.source_task} layout rejected: {result.reason}")

    def contact_sensor(self, name, source, targets, *, track_pose=False):
        from isaaclab.sensors import ContactSensorCfg

        from roboevolve.scene.sensor import SensorCfg

        fields = ("contact_pos_w", "pos_w") if track_pose else ("contact_pos_w",)
        # ContactSensorCfg has no data_types for the observation key resolver.
        self.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
        self.create_sensor(SensorCfg(name=name, prim_path=source,
            native_cfg=ContactSensorCfg(prim_path=source, track_contact_points=True, track_pose=track_pose,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/" + p for p in targets],
                max_contact_data_count_per_prim=1024),
            metadata={"observation_fields": fields}))

    def table_configurator(self):
        configure = partial(configure_body, fixed=True)
        if not self.use_tabletop_collider:
            return configure

        def configure_table(prim, stage):
            configure(prim, stage)
            # Standalone backends configure an asset overlay before cloning,
            # so the stage need not contain Isaac's /env_N parent hierarchy.
            env = prim.GetCustomDataByKey("roboevolve:env_index")
            if env is None:
                env = int(prim.GetParent().GetName().removeprefix("env_"))
            surface = self.assets["table"].for_env(env).metadata.get("surface")
            if surface is not None:
                self._add_tabletop_collider(prim, stage, surface)
                if self.replace_table_collision:
                    from pxr import Usd, UsdPhysics

                    for descendant in Usd.PrimRange(prim):
                        if descendant.GetName() == "WorkSurfaceCollision":
                            continue
                        descendant.RemoveAPI(UsdPhysics.CollisionAPI)
                        descendant.RemoveAPI(UsdPhysics.MeshCollisionAPI)

        return configure_table

    def add_wood_support(self, name, size, center):
        """Fit a textured wood block between the work surface and the supported fixture."""
        surface = Pose(self.env_builder.scene_layout.observation().read("layout/actor/table/surface_pose"))
        block = self.asset_resources.describe_actor("rigid", "086_woodenblock/0")
        box = block.bbox.to(surface.p)
        scale = torch.as_tensor(size).to(box) / (box[1] - box[0])
        local = Pose(torch.as_tensor(center).to(box)).add_bias(-box.mean(0) * scale)
        scale = tuple(scale.tolist())
        support = self.create_actor(name, actor_type="static", ref_or_path=block.path / "object.usd",
            scale=scale, pose=local.rebase(from_coord=surface), frame="env",
            source_prim_path=block.metadata["source_prim_path"], configure_prim=self._configure_fixed_support)
        support.native_cfg.spawn.scale = scale
        return support

    @staticmethod
    def _configure_fixed_support(prim, stage):
        """Keep the fixture's collision shapes fixed, including assets with a nested rigid body."""
        from pxr import Usd, UsdPhysics

        for body in Usd.PrimRange(prim):
            if body.HasAPI(UsdPhysics.RigidBodyAPI):
                body.RemoveAPI(UsdPhysics.RigidBodyAPI)

    @staticmethod
    def _add_tabletop_collider(prim, stage, surface, *, force=False):
        """Give thin SDF desktops an analytic contact face over their annotated work area."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        meshes = (p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI))
        if not force and not any(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() == "sdf" for p in meshes):
            return
        (x0, y0), (x1, y1) = surface["bounds"]
        x, y, z, qx, qy, qz, qw = surface["pose"]
        frame = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz))))
        frame.SetTranslateOnly(Gf.Vec3d(x, y, z))
        thickness = .01
        center = Gf.Matrix4d().SetTranslate(Gf.Vec3d((x0+x1)/2, (y0+y1)/2, -thickness/2))
        scale = Gf.Matrix4d().SetScale(Gf.Vec3d(x1-x0, y1-y0, thickness))
        body = next((p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)), prim)
        cache = UsdGeom.XformCache()
        relative = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(body).GetInverse()
        slab = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild("WorkSurfaceCollision"))
        slab.CreateSizeAttr(1.)
        slab.AddTransformOp().Set(scale * center * frame * relative)
        slab.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(slab.GetPrim())

    def declare_architecture(self):
        super().declare_architecture()
        stride = self.cfg.persistence["every_n_steps"]
        for robot in self.robot_cfgs:
            for arm in robot.metadata.get("manipulation", {}).values():
                arm["gripper_record_stride"] = stride
        self.cfg.observation_keys.append("robot/*/target_qpos")

    def setup_table(self):
        options = dict(self.table_options)
        path = options.pop("res_path")
        pose = options.pop("pose", None)
        if pose is None:
            options.setdefault("random_pose", self.random_pose())
        self.table = self.create_actor(type="rigid", name="table", res_path=path,
            pose=pose, configure_prim=self.table_configurator(), **options)
        self.assets["table"] = self.asset_resources.describe_actor(
            "rigid", self.env_builder.scene_layout.actor("table").res_path)
        self.robot = self.create_robot(name="robot", res_path=self.robot_name)
        if self.gripper_steps is not None and self.robot_name not in (
                "aloha-agilex", "aloha-agilex-mobile", "lookie_neo_gripper"):
            for arm in self.env_builder.scene_layout.robot("robot").metadata["manipulation"].values():
                arm["gripper_steps"] = self.gripper_steps

    def add_asset(self, name, category, model_id, *, kind="rigid", x=(0., 0.), y=(0., 0.),
                  initial_random=False, placement=None,
                  yaw=(0., 0.), quaternion=IDENTITY, clearance=.002, placement_clearance=.002, fixed=False, **options):
        paths = [f"{category}/{i}" for i in model_id]
        info = self.assets[name] = self.asset_resources.describe_actor(kind, paths)
        first = info.for_env(0)
        # Pass ordinary JSON containers at the task declaration boundary. The
        # catalog's frozen nested articulation metadata is not deepcopy-able.
        options = {**first.metadata.get("articulation", {}), **options}
        center_x, center_y = (sum(x)/2,)*2, (sum(y)/2,)*2
        pose = placement if placement is not None else self.random_pose(x=x if self.randomize or initial_random else center_x,
                                y=y if self.randomize or initial_random else center_y, on="table",
                                yaw=yaw if self.randomize else (0., 0.),
                                quaternion=quaternion, clearance=placement_clearance, z_offset=clearance)
        author = options.pop("configure_prim", None) or partial(configure_body, fixed=fixed, drives=bool(options.get("joint_drives")))
        resources = [str(entry.path) for entry in info.entries]
        reference = self.create_actor(type=kind, name=name, res_path=resources, pose=pose,
            configure_prim=author, **options)
        from plugin.randomizer.catalog import ModelSelection
        if isinstance(model_id, ModelSelection):
            if not hasattr(self, '_model_groups'):
                self._model_groups = []
            group = next((i for i, values in enumerate(self._model_groups) if values is model_id), None)
            if group is None:
                group = len(self._model_groups)
                self._model_groups.append(model_id)
            self.randomization.actor(name, kind, self.random_actor(
                candidates=tuple(f'{category}/{item}' for item in model_id.candidates), group=f'models/{group}'), pose,
                dict(configure_prim=author, **options))
        if placement is None and initial_random and not self.randomize:
            # The first draw establishes a valid layout. Subsequent resets use the midpoint.
            pose = replace(pose, x=center_x, y=center_y)
        self.placements[reference] = pose
        return reference

    def place_on_collisions(self, session, vertices, *, clearance=.002):
        """Place rotated colliders above each env's horizontal tabletop."""
        from roboevolve.interface import PlaceScene

        batch = session.for_envs(session.env_ids)
        perception = batch.tools("perception")
        surface = perception.read("actor/table/surface_pose")
        placements = []
        for name, points in vertices.items():
            pose = perception.read(f"actor/{name}/pose").clone()
            rotation = Pose(pose).R
            # Curved bodies do not touch the corners of their rotated bbox.
            for row, env in enumerate(session.env_ids):
                lowest = (points[env].to(pose) @ rotation[row].T)[:, 2].amin()
                pose[row, 2] = surface[row, 2] + clearance - lowest
            placements.append(("actor", name, Pose(pose)))
        batch.tools().interaction(interaction=PlaceScene(placements, session.env_ids))

    def collision_vertices(self, name):
        """Read each rigid asset's enabled colliders in its canonical annotation frame."""
        from pxr import Usd, UsdGeom, UsdPhysics

        batches = []
        for entry in self.assets[name].entries:
            stage = Usd.Stage.Open(str(entry.path / "object.usd"))
            root = stage.GetPrimAtPath(entry.metadata["source_prim_path"])
            xforms = UsdGeom.XformCache()
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
            to_root = xforms.GetLocalToWorldTransform(root).GetInverse()
            points = []
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    continue
                if prim.IsA(UsdGeom.Mesh):
                    vertices = torch.tensor(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=torch.float64)
                else:
                    extent = bounds.ComputeUntransformedBound(prim).GetRange()
                    vertices = torch.cartesian_prod(*torch.tensor(
                        [tuple(extent.GetMin()), tuple(extent.GetMax())], dtype=torch.float64).T)
                matrix = torch.tensor(xforms.GetLocalToWorldTransform(prim) * to_root, dtype=torch.float64)
                points.append(vertices @ matrix[:3, :3] + matrix[3, :3])
            batches.append(torch.cat(points))
        return tuple(batches)

    def sample_models(self, value, category, *, kind="rigid", exclude=()):
        return sample_models(value, category, kind=kind, seed=self.asset_seed,
            num_envs=self.asset_num_envs, exclude=exclude, resources=self.env_builder.resources,
            group_size=getattr(self.env_builder, "asset_group_size", 1),
            task_id=self.replay_key, episode_ids=getattr(self, "episode_ids", None))

    def configure_world(self, cfg):
        super().configure_world(cfg)
        if self.replay_key in aloha_tasks():
            self.episode_randomizer = EpisodeRandomizer(self.replay_key, self._world_episode_ids(cfg))
            self.randomization.task_id = self.replay_key
            self.randomization.episode_ids = self.episode_ids
        self._configure_physics(cfg)
        self.asset_seed, self.asset_num_envs = cfg.seed, cfg.scene.num_envs
        if hasattr(cfg.sim, "default_visualizer_cfg"):
            from isaaclab.visualizers import VisualizerCfg

            cfg.sim.default_visualizer_cfg = VisualizerCfg(
                eye=(-1.45, -2.05, 1.4), lookat=self.camera_lookat)

    def _configure_physics(self, cfg):
        from roboevolve.engine.physics import physics_backends

        backend = self.cfg.physics or self.cfg.launch["physics"]
        cfg.sim.physics = physics_backends.resolve(backend).make_isaaclab_config()
        if backend in ("newton_mjwarp", "mujoco"):
            from roboevolve.scene.scene import AnalyticGroundCfg
            ground = cfg.scene.ground
            ground.spawn = AnalyticGroundCfg(visible=False, collision_props=ground.spawn.collision_props)
            ground.init_state.pos = (0., 0., 0.)
        if self.cfg.physics_dt is not None:
            cfg.sim.dt = self.cfg.physics_dt
        if self.cfg.decimation is not None:
            cfg.decimation = self.cfg.decimation
            cfg.sim.render_interval = self.cfg.decimation

    def start(self, session, settle_steps, max_attempts, *, planning_group=None):
        debug = session.tools("debug")
        scene = session.scene
        if settle_steps:
            scene.wait(steps=settle_steps)
        if session.debug:
            debug.pause(reason="initial scene settled")
        group = {"planning_group": planning_group} if planning_group is not None else {}
        skill = session.tools("skill", robot="robot", arm="left", debug=session.debug, max_attempts=max_attempts, **group)
        return skill, session.tools("perception"), scene
