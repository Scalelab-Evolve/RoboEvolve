"""Construction helpers shared by the laboratory tasks.

Tasks choose which fixtures, arms and cameras to declare. Setting up the
World or adding a table never implicitly creates a robot.
"""

import os
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
from tempfile import TemporaryDirectory

from roboevolve.scene.actor import configure_body
from task.base_task import DEFAULT_OBSERVATION_KEYS, BaseTask, TaskCfg

from .common import (
    _LAB_RUNTIME,
    BENCH_HEIGHT,
    LAB_DECIMATION,
    LAB_DESK,
    LAB_PHYSICS_DT,
    LAB_ROOM,
    stationary_colliders,
)
from .common import (
    SettlingWindow as SettlingWindow,
)

LAB_OBSERVATION_KEYS = (
    *DEFAULT_OBSERVATION_KEYS,
    "actor/*/qpos",
    "actor/*/qvel",
    "actor/*/qlimits",
    "actor/*/link/*/pose",
)
INSTRUMENT_ARM_POSE = (0.5, 0.0, BENCH_HEIGHT, 0.0, 0.0, 1.0, 0.0)


@dataclass
class LabTaskCfg(TaskCfg):
    tools: tuple[str, ...] = ("interaction", "skill")
    observation_keys: list[str] = field(default_factory=list)
    robot: dict = field(default_factory=dict)
    physics: str = "mujoco-autobio"
    physics_dt: float = LAB_PHYSICS_DT
    decimation: int = LAB_DECIMATION


class BaseLabTask(BaseTask):
    default_policy_keys = (
        "view/description",
        "view/arms",
        "view/kinematics",
        "robot/*/embodiment",
        "robot/*/qpos",
        "robot/*/qvel",
        "robot/*/target_qpos",
        "robot/*/link/*/pose",
        "sensor/*/rgb",
    )
    policy_available_entity: tuple[str, ...] = ()
    provides_scene_layout = True
    allow_third_view = False
    contact_substeps = 1
    default_robot = "autobio-ur5e-2f85"
    camera_lookat = (0.0, -0.05, 0.85)

    def __init__(
        self,
        *,
        observation_keys=(),
        robot_name=None,
        robot_pose=None,
        include_sensors=True,
        spawn_cameras=True,
        table=None,
        check_table_collision=True,
    ):
        robot = dict(include_sensors=include_sensors, spawn_cameras=spawn_cameras)
        if not check_table_collision:
            robot["collision_exclusions"] = ("table",)
        super().__init__(LabTaskCfg(robot=robot, observation_keys=list(observation_keys)))
        self.asset_num_envs = 1
        self.robot_name = robot_name or self.default_robot
        self.robot_pose = robot_pose
        self.table_options = table or {}
        self.assets = {}

    @cached_property
    def task_name(self):
        # Direct construction (outside load_task) uses the same public ID.
        return "lab." + type(self).__module__.rsplit(".", 1)[-1]

    @property
    def policy_available_keys(self):
        """Restrict each field to the named arms and RGB cameras of this task."""
        entities = self.policy_available_entity
        fields = super().policy_available_keys
        result = []
        for pattern in self.default_policy_keys:
            if pattern not in fields:
                continue
            if pattern.startswith("view/"):
                if any(name.startswith("robot/") for name in entities):
                    result.append(pattern)
                continue
            kind, field = pattern.split("/*/", 1)
            result.extend(f"{name}/{field}" for name in entities if name.startswith(kind + "/"))
        return tuple(result)

    @property
    def cameras_enabled(self):
        return self.cfg.robot["include_sensors"] and self.cfg.robot["spawn_cameras"]

    def configure_world(self, cfg):
        from isaaclab.visualizers import VisualizerCfg

        from roboevolve.engine.physics.mujoco_autobio.backend import (
            MuJoCoAutobioPhysics,
        )

        super().configure_world(cfg)
        self.asset_num_envs = cfg.scene.num_envs
        cfg.sim.physics = MuJoCoAutobioPhysics.make_isaaclab_config(
            num_substeps=self.contact_substeps,
            solver_options=getattr(self, "solver_options", None),
        )
        cfg.sim.dt = self.cfg.physics_dt
        cfg.decimation = cfg.sim.render_interval = self.cfg.decimation
        cfg.sim.default_visualizer_cfg = VisualizerCfg(eye=(-1.45, -2.05, 1.4), lookat=self.camera_lookat)

    def _prepare_layout(self, session, view):
        super()._prepare_layout(session, view)
        # MuJoCo clones a single station. Build its native sensors and bodies
        # once, after the plugin has drawn the episodes and before cloning.
        if self.build_station is not None:
            self.build_station()

    build_station = None

    def declare_architecture(self):
        recipe = getattr(self, "scene_recipe", None)
        if (
            recipe is not None
            and recipe.catalog == "default"
            and not (recipe.scene_id or recipe.random_task_assets or recipe.placement)
        ):
            self.scene_recipe = replace(recipe, catalog=None)
        super().declare_architecture()

    def create_session(self, world, **options):
        if world.cfg.background is None:
            from roboevolve.scene.background import read_background_config

            world.cfg.background = read_background_config(_LAB_RUNTIME["background"])
        # Runtime installs the launch solver before creating a World. Apply the
        # task's solver settings before the World initializes the native scene.
        # Limit free travel between collision queries on low-mass caps.
        # Keep the world clock, observation period and control rate unchanged.
        if self.contact_substeps > 1:
            world.cfg.sim.physics.num_substeps = self.contact_substeps
        settings = getattr(self, "solver_options", None)
        if settings is not None:
            solver = world.cfg.sim.physics.solver_cfg
            for name, value in settings.items():
                setattr(solver, name, value)
        return super().create_session(world, **options)

    def tube_rack(self, name, pose):
        """Mount the native 2×5 rack and return the seats from that same asset."""
        info = self.asset_resources.describe_actor("rigid", "autobio_tube_rack/0")
        self.create_actor(
            name,
            actor_type="static",
            ref_or_path=info.path / "object.usd",
            source_prim_path=info.metadata["source_prim_path"],
            frame="env",
            pose=pose,
            configure_prim=stationary_colliders,
            points=info.metadata["points"],
        )
        return tuple(point["matrix"] for point in info.metadata["points"]["functional"])

    def sample_plate(self, name, pose):
        """Mount the native 60-well plate, including the bench-level seat."""
        info = self.asset_resources.describe_actor("rigid", "autobio_plate_60well/0")
        self.create_actor(
            name,
            actor_type="static",
            ref_or_path=info.path / "object.usd",
            source_prim_path=info.metadata["source_prim_path"],
            frame="env",
            pose=pose,
            configure_prim=stationary_colliders,
            points=info.metadata["points"],
        )
        return info

    def add_lab_room(self):
        self.create_actor(
            name="lab_room",
            type="prim",
            res_path=str(self.asset_resources.assets_root / LAB_ROOM),
            pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        )

    def add_lab_table(self):
        options = self.table_options.copy()
        path = options.pop("res_path", LAB_DESK)
        pose = options.pop("pose", None)
        if pose is None:
            pose = (0.0, 0.0, 0.449, 0.0, 0.0, 0.0, 1.0)
        self.table = self.create_actor(
            type="rigid",
            name="table",
            res_path=path,
            pose=pose,
            configure_prim=partial(configure_body, fixed=True),
            **options,
        )
        self.assets["table"] = self.asset_resources.describe_actor(
            "rigid", self.env_builder.scene_layout.actor("table").res_path
        )

    def add_arm(self, name, pose):
        """Declare a stock arm, honoring the primary-arm pose override."""
        if name == "robot" and self.robot_pose is not None:
            pose = self.robot_pose
        return self.create_robot(
            name=name,
            res_path=self.robot_name,
            pose=tuple(pose),
            cache_dir=self.arm_cache_dir,
        )

    @cached_property
    def arm_cache_dir(self):
        cache = os.environ.get("ROBOEVOLVE_LAB_PLANNER_CACHE")
        if cache:
            directory = Path(cache) / self.robot_name / "default"
            directory.mkdir(parents=True, exist_ok=True)
            return str(directory)
        self.robot_cache = TemporaryDirectory(prefix="new-lab-robot-")
        return self.robot_cache.name

    def arm_config(self, name, pose, *, cache_dir, wrist_camera=None):
        """Build a native arm config for tasks that customize joints or tools."""
        enabled = self.cameras_enabled and wrist_camera is not None
        cfg = self.asset_resources.load_robot(self.robot_name).make_robot_cfg(
            name=name,
            pose=pose,
            cache_dir=cache_dir,
            include_sensors=enabled,
            spawn_cameras=enabled,
        )
        if enabled:
            cfg = replace(cfg, sensor_cfgs={wrist_camera: cfg.sensors["wrist_camera"]})
        return cfg

    def add_camera(
        self,
        name,
        *,
        eye,
        target,
        fovy,
        parent=None,
        width=320,
        height=240,
        data_types=("rgb", "depth"),
        far=30.0,
    ):
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg

        from roboevolve.scene.sensor import SensorCfg
        from roboevolve.scene.sensor.sensors.camera import (
            aperture_from_fov,
            look_at_offset,
        )
        from roboevolve.utils.pose import Pose

        view = look_at_offset(eye, target)
        if parent == "table":
            import numpy as np

            surfaces = {
                tuple(self.assets["table"].for_env(env).metadata["surface"]["pose"])
                for env in range(self.asset_num_envs)
            }
            if len(surfaces) != 1 or not np.all(np.asarray(self.table_options.get("scale", 1.0)) == 1):
                raise ValueError("Table camera requires one unscaled surface shared by all environments")
            local = Pose.from_matrix(
                Pose(surfaces.pop(), device="cpu").to_transformation_matrix()
                @ Pose([*view.pos, *view.rot], device="cpu").to_transformation_matrix()
            )
            view = CameraCfg.OffsetCfg(
                pos=tuple(local.p.reshape(-1).tolist()),
                rot=tuple(local.q.reshape(-1).tolist()),
                convention=view.convention,
            )
        vertical = aperture_from_fov(fovy)
        camera = CameraCfg(
            prim_path=name if parent else "{ENV_REGEX_NS}/" + name,
            width=width,
            height=height,
            update_period=0.0,
            update_latest_camera_pose=True,
            data_types=list(data_types),
            spawn=PinholeCameraCfg(
                focal_length=24.0,
                vertical_aperture=vertical,
                horizontal_aperture=vertical * width / height,
                clipping_range=(0.01, far),
            ),
            offset=view,
        )
        return self.create_sensor(
            SensorCfg(
                name,
                parent=parent,
                prim_path=name if parent else None,
                requires_render=True,
                native_cfg=camera,
            )
        )

    def add_instrument_camera(self):
        if self.cameras_enabled:
            self.add_camera(
                "head_camera",
                eye=(0.0, -1.42, 1.57),
                target=(0.0, -0.05, 1.01),
                fovy=46.0,
                width=640,
                height=480,
                data_types=("rgb",),
            )
            self.add_camera(
                "instrument_view",
                eye=(0.18, -0.73, 1.39),
                target=(0.0, 0.0, 0.99),
                fovy=44.0,
                width=640,
                height=480,
                data_types=("rgb",),
            )
            self.cfg.observation_keys.append("sensor/*/rgb")
