"""Shared mobile ALOHA kitchen scene, replay and policy permissions."""

from functools import cached_property

import numpy as np
import shapely
import torch

from plugin.randomizer import EpisodeRandomizer, episode_ids_for_world
from task.base_task import BaseTask, TaskCfg

from .common import ASSETS, COUNTER_SURFACE, KitchenLayoutSampler


class BaseKitchenTask(BaseTask):
    """Shared kitchen category with authored geometry and ordinary state reset."""

    exam_score_from_progress = True
    success_criteria_version = "kitchen_live_v2"

    room_asset = ASSETS / "articulation/kitchen/prepared/object.usda"
    chopping_board_asset = ASSETS / "rigid/kitchen/chopping_board/object.usda"
    include_chopping_board = True
    robot_pose = (0.0, 0.9, 0.015, 0.0, 0.0, -0.7071067811865476, 0.7071067811865476)

    def top_surface(self, path, prim=None):
        from pxr import Usd, UsdGeom

        from roboevolve.utils.usd_structure import schema_prims

        resources = getattr(self, "asset_resources", None)
        stage = resources.source_stage(path) if resources else Usd.Stage.Open(str(path))
        if prim is None:
            mesh = UsdGeom.Mesh(next(schema_prims(stage.GetPseudoRoot(), UsdGeom.Mesh)))
        else:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendPath(prim)))
        transform = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        xyz = np.asarray(mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        faces = xyz[np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
        top = faces[faces[:, :, 2].min(axis=1) >= xyz[:, 2].max() - 0.0001]
        return shapely.union_all(shapely.polygons(top[:, :, :2]))

    @cached_property
    def counter_top_polygon(self):
        surface = self.top_surface(self.room_asset, COUNTER_SURFACE.split("/", 1)[1])
        shapely.prepare(surface)
        return surface

    def over_counter(self, points):
        xy = points[:, :2].detach().cpu().numpy()
        inside = shapely.intersects_xy(self.counter_top_polygon, xy[:, 0], xy[:, 1])
        return torch.as_tensor(inside, device=points.device)

    def __init__(
        self, *, include_sensors=False, robot_name="aloha-agilex-mobile", robot_pose=None, seed=None
    ):
        super().__init__(
            TaskCfg(tools=("interaction",))
        )
        if seed is not None:
            self.cfg.seed = int(seed)
        self.include_sensors = include_sensors
        if include_sensors:
            self.cfg.observation_keys += tuple(
                f"sensor/{name}/rgb" for name in ("head_camera", "left_camera", "right_camera")
            )
        self.robot_name = robot_name
        self._explicit_spawn = robot_pose is not None
        if robot_pose is not None:
            self.robot_pose = robot_pose

    @cached_property
    def task_name(self):
        return "kitchen." + type(self).__module__.rsplit(".", 1)[-1]

    def preview(self, env, generation=0):
        """Use the same plugin entry point for an offline preview and a World."""
        if hasattr(self, "episode_randomizer"):
            key = self.episode_ids[env]
        else:
            key = episode_ids_for_world(self.cfg.seed, env + 1)[env]
        if generation:
            key = f"{key}.{generation}"
        sampler = EpisodeRandomizer(self.task_name, (key,))
        with sampler.draw_layouts((0,), self.resample_episode) as (rows, plan):
            return rows[0], plan.robot_poses.get("robot", (self.robot_pose,))[0]

    def episode_at(self, env, generation=0):
        if not hasattr(self, "episode_randomizer"):
            return self.preview(env, generation)[0]
        if generation or self.episodes[env] is None:
            raise RuntimeError("Use the committed episode in a live kitchen World")
        return self.episodes[env]

    @staticmethod
    def sampler(rng):
        return KitchenLayoutSampler(rng.getrandbits(63))

    def _prepare_layout(self, session, view):
        super()._prepare_layout(session, view)
        self.build_station()

    def build_station(self):
        """Declare the episode actors and contact sensors before cloning."""

    base_jitter = (0.0, 0.0)

    def sample_base(self, rng, layout):
        if self._explicit_spawn or not any(self.base_jitter):
            return
        dx, dy = self.base_jitter
        x, y, *rest = self.robot_pose
        layout.robot_poses["robot"] = (x + rng.uniform(-dx, dx), y + rng.uniform(-dy, dy), *rest)


    def spawn_pose(self, env):
        if self._explicit_spawn:
            return self.robot_pose
        if hasattr(self, "_spawn_poses"):
            return self._spawn_poses[env]
        if hasattr(self, "episode_randomizer"):
            if self.episodes[env] is None:
                raise RuntimeError("Kitchen layout has not been prepared")
            return self.robot_pose
        return self.preview(env)[1]

    def apply_layout(self, session, plan):
        result = super().apply_layout(session, plan)
        if result and self._build_view is not None and "robot" in plan.robot_poses:
            self._spawn_poses = plan.robot_poses["robot"]
        return result

    def architecture(self):
        self.room = self.create_actor(
            name="room", type="prim", res_path=str(self.room_asset), pose=[0, 0, 0, 0, 0, 0, 1]
        )
        self.robot = self.create_robot(
            name="robot",
            res_path=self.robot_name,
            include_sensors=self.include_sensors,
            pose=self.robot_pose,
        )
        if self.include_chopping_board:
            self.chopping_board = self.create_actor(
                name="chopping_board",
                type="static",
                res_path=str(self.chopping_board_asset),
                pose=[0, 0, 0, 0, 0, 0, 1],
            )

        if self.include_sensors:
            self._declare_review_camera()

    review_view = ((0.0, 0.99, 1.81), (0.0, 0.04, 0.81))
    def _declare_review_camera(self):
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg

        from roboevolve.scene.sensor import SensorCfg
        from roboevolve.scene.sensor.sensors.camera import (
            aperture_from_fov,
            look_at_offset,
        )

        eye, target = self.review_view
        width, height = 640, 480
        aperture = aperture_from_fov(78.0)
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/review_camera",
            width=width,
            height=height,
            update_period=0.0,
            update_latest_camera_pose=True,
            data_types=["rgb"],
            spawn=PinholeCameraCfg(
                focal_length=24.0, horizontal_aperture=aperture, clipping_range=(0.03, 25.0)
            ),
            offset=look_at_offset(eye, target),
        )
        self.create_sensor(SensorCfg("review_camera", requires_render=True, native_cfg=camera))
        self.cfg.observation_keys += ("sensor/review_camera/rgb",)

    def contact_sensor(self, name, source, targets, *, track_pose=False):
        from isaaclab.sensors import ContactSensorCfg

        from roboevolve.scene.sensor import SensorCfg

        fields = ("contact_pos_w", "pos_w") if track_pose else ("contact_pos_w",)
        # ContactSensorCfg has no data_types, so the current sensor catalog
        # cannot expand contact globs. Declare concrete permission keys.
        self.cfg.observation_keys += tuple(f"sensor/{name}/{field}" for field in fields)
        self.create_sensor(
            SensorCfg(
                name=name,
                prim_path=source,
                native_cfg=ContactSensorCfg(
                    prim_path=source,
                    track_contact_points=True,
                    track_pose=track_pose,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/" + p for p in targets],
                    max_contact_data_count_per_prim=1024,
                ),
                metadata={"observation_fields": fields},
            )
        )

    def track_finger_contacts(self, name, *, track_pose=False):
        pads = [f"robot/Embodies/aloha_agilex/Links/{arm}_link{i}" for arm in ("fl", "fr") for i in (7, 8)]
        self.contact_sensor(f"{name}_fingers", name, pads, track_pose=track_pose)

    def configure_world(self, cfg):
        # Creator and collection pass their resolved world seed here.
        self.__dict__.pop("_spawn_poses", None)
        self.cfg.seed = cfg.seed
        super().configure_world(cfg)
        cfg.scene.env_spacing = 12.0

    def bind_observations(self, session, world):
        self.step_seconds = float(world.cfg.sim.dt)
        self.control_seconds = self.step_seconds * world.cfg.decimation
        super().bind_observations(session, world)


    def reset_session(self, session, *, shuffle=False, episode_ids=None):
        """Commit replay IDs, authored poses and task data together."""
        if episode_ids is not None and shuffle:
            raise ValueError("Specify episode_ids or shuffle, not both")
        prepared = getattr(self, "_prepared_envs", set())
        selected = tuple(
            env for env in session.env_ids if episode_ids is not None or (shuffle and env not in prepared)
        )
        self.clear_history(session)
        self.reset_scene(session)
        if selected:
            with self.episode_randomizer.draw_layouts(
                selected, self.resample_episode, shuffle=shuffle, episode_ids=episode_ids
            ) as (rows, plan):
                if rows:
                    batch = session if len(rows) == len(session.env_ids) else session.for_envs(tuple(rows))
                    if plan.robot_poses:
                        result = self.apply_layout(batch, plan)
                        if not result:
                            raise RuntimeError(result.reason)
                    self.place_station(batch, rows)
                    batch.tools("scene").update_reset_state()
                    if "robot" in plan.robot_poses:
                        self._spawn_poses = plan.robot_poses["robot"]
                    for env, row in rows.items():
                        self.episodes[env] = row
        prepared.difference_update(session.env_ids)
        return session

    def clear_history(self, session):
        """Clear per-attempt check history, including for an identical replay."""

    def place_station(self, session, rows):
        self.place_rows(session, rows.values())

    @staticmethod
    def replace_rigid(session, name, paths, poses):
        from roboevolve.scene.actor import configure_body

        result = session.tools("interaction").replace_actor(
            name=name, actor_type="rigid", res_path=paths,
            pose=torch.tensor(poses, dtype=torch.float32), configure_prim=configure_body,
        )
        if not result:
            raise RuntimeError(result.reason)

    @staticmethod
    def place_rows(session, rows):
        rows = list(rows)
        poses = {name: torch.tensor([row[name] for row in rows], dtype=torch.float32) for name in rows[0]}
        result = session.tools("interaction").place_authored(poses=poses)
        if not result:
            raise RuntimeError(result.reason)
