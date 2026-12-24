"""Application task contract.

``architecture`` declares static assets. ``resample_episode`` samples one layout
and ``run_episode`` runs one expert. ``reset_session`` restores the selected batch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from inspect import getfile, signature
from functools import cached_property
from pathlib import Path
from typing import Any
from types import SimpleNamespace

from plugin.check import Check, CheckManager
from plugin.randomizer.catalog import sample_models as sample_models
from roboevolve.configs.task_runtime import render_instructions
from roboevolve.scene.world_cfg import WorldCfg
from roboevolve.utils.config import config_values

from roboevolve.runtime.session import Session, EnvSession, SessionToolCall


_ACTIVE_RESET = ContextVar("task_reset", default=None)
ASSETS = Path(__file__).resolve().parents[1] / "assets" / "objects"
DEFAULT_OBSERVATION_KEYS = (
    "robot/*/qpos", "robot/*/qvel", "robot/*/link/*/pose", "robot/*/link/*/origin_pose",
    "background/collision/*", "robot/*/chassis/*",
    "layout/*", "actor/*/pose", "actor/*/exists", "actor/*/surface_pose", "actor/*/point/*/env",
)


def validate_model_ids(value):
    """Validate numeric model choices used by actor declarations."""
    if value is None:
        return
    ids = value if isinstance(value, (tuple, list)) else (value,)
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Model IDs must be nonnegative integers, a per-env list, or None for random selection")


class TaskSession(Session):
    """Session specialization carrying a task strategy, never a Runtime."""

    def __init__(self, task, *args, **kwargs):
        self.task = task
        self.session = self
        super().__init__(*args, **kwargs)

    @classmethod
    def create(cls, manager, instance_id, cfg, *, plugins, configure_task=None):
        from roboevolve.runtime import materialize_world_cfg
        from script.collect_data import prepare_session
        native = materialize_world_cfg(cfg)
        task, session = prepare_session(
            manager, instance_id, cfg.task, native,
            task_options=config_values(cfg.task_options),
            session_options={**config_values(cfg.session_options), "debug": cfg.debug},
            sensor_config=config_values(cfg.sensor), background_config=config_values(cfg.background),
            env_spacing=cfg.extras.get("env_spacing"), task_config=cfg.task_config,
            scene_id=cfg.scene_id, random_task_assets=cfg.random_task_assets,
            physics_backend=cfg.launch.get("physics"), configure_task=configure_task,
            task_cfg=cfg, plugin_manager=plugins,
        )
        if not isinstance(session, cls):
            # Custom task/session implementations may return their own logical
            # session object.  Keep it as-is; RuntimeManager owns its binding.
            try:
                session.task = task
                session.session = session
            except AttributeError:
                pass
        else:
            session.task = task
            session.session = session
        return task, session

    def execute(self, manager, instance_id, *, plugins, **options):
        from script.collect_data import execute_session
        return execute_session(manager, instance_id, self.task, self,
                               plugin_manager=plugins, **options)


@dataclass
class TaskCfg(WorldCfg):
    application: str | None = None
    task: str = "supermarket.A_get_drink"
    episode_ids: list[Any] | None = None
    task_options: dict[str, Any] = field(default_factory=dict)
    session_options: dict[str, Any] = field(default_factory=dict)
    sensor: dict[str, Any] = field(default_factory=dict)
    task_config: str | None = None
    scene_id: str | None = None
    random_task_assets: bool = False
    debug: bool = False
    tools: tuple[str, ...] = ("interaction",)
    scheduling: str = "sync"
    # Explicit default scopes: no camera/render fields are acquired implicitly.
    observation_keys: list[str] = field(default_factory=lambda: list(DEFAULT_OBSERVATION_KEYS))


def assign_episode_ids(cfg, worlds):
    """Bind IDs before local or remote launch, while all World assignments are visible."""
    from plugin.randomizer import episode_ids_for_world

    assigned = cfg.episode_ids
    if assigned is None:
        assigned = cfg.extras.get("episode_ids", cfg.extras.get("episode_seeds"))
    occupied = (value for world in worlds if getattr(world, "task", None) == cfg.task
                for value in (getattr(world, "episode_ids", None) or ()))
    cfg.episode_ids = list(episode_ids_for_world(cfg.seed, cfg.scene.num_envs,
                                                 assigned=assigned, occupied=occupied))


# RuntimeManager uses the session factory without importing the task package.
TaskSession.config_type = TaskCfg
TaskSession.assign_episode_ids = staticmethod(assign_episode_ids)


class BaseTask(ABC):
    """One process-local, batch-capable task object.

    A task owns an :class:`EnvBuilder` component.  The component is passed to
    the runtime at world creation time; the task itself only exposes the
    application lifecycle and delegates declaration helpers to the builder.
    """

    _check = None
    instruction_text = ""
    instruction_source: tuple[str, str] | None = None
    policy_available_entity: tuple[str, ...] = ()

    def instruction(self, env_id: int) -> str:
        """Describe the current episode for the selected environment."""
        if self.instruction_source is not None:
            return self._instructions(env_id)[0]
        return self.instruction_text

    def instruction_fields(self, env_id: int) -> dict:
        return {}

    def _instructions(self, env_id: int) -> tuple[str, ...]:
        return render_instructions(self.instruction_source, self.instruction_text, self.instruction_fields(env_id))

    def instruction_for_env(self, env_id: int) -> str:
        """Compatibility entry point for existing policy clients."""
        return self.instruction(env_id)

    def resolve_policy_keys(self, available):
        """Select native fields by exact entity identity. The evaluator selects channels."""
        entities = set(self.policy_available_entity)
        return tuple(
            key for key in available
            if len(parts := key.split("/", 2)) == 3
            and parts[0] in {"robot", "sensor", "actor"}
            and f"{parts[0]}/{parts[1]}" in entities
        )

    @property
    def resource_root(self) -> Path:
        """Root for public task files. Tasks may override this path."""
        return Path(getfile(type(self))).resolve().parent / "resources"

    def resource(self, env_id: int) -> list[str]:
        """Files or directories under resource_root to publish for this episode."""
        return []

    @abstractmethod
    def architecture(self) -> None:
        """Declare static actors, robots, and sensors."""

    _build_view = None

    def resample_episode(self, rng, layout):
        """Declare one episode's actors in layout and return its task data."""

    def _resample_batch(self, session, *, episode_ids=None):
        """Resolve the selected episodes together, before cloning or during a live reset."""
        if type(self).resample_episode is not BaseTask.resample_episode:
            return self._sample_layouts(session, episode_ids)
        if episode_ids is not None:
            raise ValueError("Explicit episode IDs require a resample_episode implementation")

        result = self.apply_layout(session, self.randomization)
        if not result:
            raise RuntimeError(f'Scene resampling rejected: {result.reason}')
        assets = getattr(self, 'assets', {})
        for name, spec in result.actors.items():
            if name in assets:
                assets[name] = self.asset_resources.describe_actor(spec['actor_type'], spec['paths'])
        if self._build_view is None:
            session.tools("scene").update_reset_state()

    def _sample_layouts(self, session, episode_ids):
        """Commit the selected IDs and task data only after the batch succeeds."""
        building = self._build_view is not None
        with self.episode_randomizer.draw_layouts(
            session.env_ids, self.resample_episode,
            shuffle=not building and episode_ids is None, episode_ids=episode_ids,
        ) as (selected, plan):
            if not selected:
                return
            episodes = self.episodes.copy()
            for env, episode in selected.items():
                episodes[env] = episode
            if plan.actors or plan.visuals or plan.robot_poses:
                batch = session if len(selected) == len(session.env_ids) else session.for_envs(tuple(selected))
                result = self.apply_layout(batch, plan)
                if not result:
                    raise RuntimeError(f"{self.task_name} layout rejected: {result.reason}")
                if not building and (plan.actors or plan.robot_poses):
                    batch.tools("scene").update_reset_state()
            self.episodes = episodes

    def _prepare_layout(self, session, view):
        self._build_view = view
        try:
            self._resample_batch(session)
            self._prepared_envs = set(session.env_ids)
        finally:
            self._build_view = None

    def apply_layout(self, session, plan):
        """Use the same resampling tool against construction and runtime observations."""
        if self._build_view is None:
            return session.tools("scene").resample(plan=plan)
        from plugin.interaction.resample import resample
        return self._build_view.run(resample, env_ids=session.env_ids, plan=plan)

    def reset_scene(self, session: Session | EnvSession) -> None:
        """Clear selected checks before scene.reset publishes the first observation."""
        if self.check is not None:
            session.tools('check').reset()
        session.tools('scene').reset()

    def reset_session(self, session: Session | EnvSession, *, shuffle=False, episode_ids=None) -> Session:
        """Restore live state. The first reset consumes the layout prepared before cloning."""
        if shuffle and episode_ids is not None:
            raise ValueError("Specify episode_ids or shuffle, not both")
        self.reset_scene(session)
        prepared = getattr(self, "_prepared_envs", set())
        if episode_ids is not None:
            self._resample_batch(session, episode_ids=episode_ids)
        elif shuffle:
            selected = tuple(env for env in session.env_ids if env not in prepared)
            if selected:
                batch = session if len(selected) == len(session.env_ids) else session.for_envs(selected)
                token = _ACTIVE_RESET.set((self, batch))
                try:
                    self._resample_batch(batch)
                finally:
                    _ACTIVE_RESET.reset(token)
        prepared.difference_update(session.env_ids)
        return session

    @contextmanager
    def custom_reset(self, session, *, shuffle):
        """Commit successful setup only; scene and cache edits are not rolled back."""
        self.reset_scene(session)
        initialized = getattr(self, '_reset_initialized', set())
        should_setup = shuffle or any((session.world_id, env) not in initialized for env in session.env_ids)
        yield should_setup
        if should_setup:
            session.tools('scene').update_reset_state()
            if not hasattr(self, '_reset_initialized'):
                self._reset_initialized = set()
            self._reset_initialized.update((session.world_id, env) for env in session.env_ids)

    def cache_env_state(self, name, values, session):
        """Own a World-sized cache and update only the selected environment rows."""
        if not hasattr(self, '_world_num_envs'):
            raise RuntimeError('Bind a Session before caching environment state')
        if session.world_id != self._bound_world_id:
            raise ValueError('Cache Session must belong to the bound World')
        env_ids = tuple(session.env_ids)
        if any(env < 0 or env >= self._world_num_envs for env in env_ids):
            raise ValueError('Cache environment IDs lie outside the bound World')
        if values.ndim == 0 or values.shape[0] != len(env_ids):
            raise ValueError('Cache values require one row per selected environment')
        previous = getattr(self, name, None)
        if previous is None or len(previous) != self._world_num_envs:
            previous = values.new_zeros((self._world_num_envs, *values.shape[1:]))
        else:
            previous = previous.to(values).clone()
        previous[list(env_ids)] = values
        setattr(self, name, previous)

    def run_episode(self, session: EnvSession, *, steps=30):
        """Observe a benchmark scene when the task does not supply an expert."""
        session.scene.wait(steps=steps)

    @property
    def episode_ids(self):
        return self.episode_randomizer.episode_ids

    def configure_world(self, cfg: Any) -> None:
        """Bind replay IDs for tasks that provide per-episode sampling."""
        if type(self).resample_episode is BaseTask.resample_episode:
            return
        from plugin.randomizer import EpisodeRandomizer

        ids = self._world_episode_ids(cfg)
        self.episode_randomizer = EpisodeRandomizer(self.task_name, ids)
        self.episodes = [None] * len(ids)

    def _world_episode_ids(self, cfg):
        from plugin.randomizer import episode_ids_for_world

        options = getattr(self, "cfg", cfg)
        assigned = getattr(options, "episode_ids", None)
        if assigned is None:
            assigned = getattr(cfg, "episode_ids", None)
        if assigned is None:
            extras = getattr(options, "extras", {})
            assigned = extras.get("episode_ids", extras.get("episode_seeds"))
        return episode_ids_for_world(cfg.seed, cfg.scene.num_envs, assigned=assigned)

    def create_session(self, world: Any, *, debug=False, **options: Any) -> Session:
        """Bind a Session to the empty World before architecture declares fields."""
        arguments = dict(options)
        parameters = signature(self.run_episode).parameters
        if "debug" in parameters:
            arguments["debug"] = debug
        session = TaskSession(self, world.world_id, tuple(range(int(world.cfg.scene.num_envs))),
                              debug=debug, arguments=arguments,
                              observation_patterns=tuple(self.cfg.observation_keys))
        session.scheduling = self.cfg.scheduling
        signature(self.run_episode).bind(session, **arguments)
        if type(self).resample_episode is not BaseTask.resample_episode:
            self.env_builder.on_resample = lambda view: self._prepare_layout(session, view)
        self._bound_world_id = world.world_id
        self._world_num_envs = int(world.cfg.scene.num_envs)
        return session

    def bind_observations(self, session, world):
        """Resolve the Session field declaration after the native scene is ready."""
        available = world.observation_manager.available_keys(world_ids=(world.world_id,))
        keys = []
        for pattern in self.cfg.observation_keys:
            keys.extend((key for key in available if fnmatchcase(key, pattern))
                        if any(char in pattern for char in '*?[') else (pattern,))
        if not keys:
            raise ValueError('TaskCfg.observation_keys selects no observation fields')
        session.observation_keys = tuple(dict.fromkeys(keys))
        session.observation_patterns = tuple(self.cfg.observation_keys)

    def declare_architecture(self):
        """Resolve declared scene choices in architecture, before native cloning."""
        recipe = getattr(self, 'scene_recipe', None)
        if recipe is not None:
            world = self.env_builder.world
            options, background, spacing, selection = recipe.resolve(
                self.asset_resources, seed=world.cfg.seed, num_envs=world.cfg.scene.num_envs,
                episode_ids=self.randomization.episode_ids)
            # Constructors only validate/store options. Resolve their input before
            # invoking architecture; retain this task identity and its bound Session.
            configured = type(self)(**options)
            preserved = {key: self.__dict__[key] for key in
                ('env_builder', 'cfg', 'scene_recipe', 'task_name', 'task_options') if key in self.__dict__}
            self.__dict__.update(configured.__dict__)
            self.__dict__.update(preserved)
            self.asset_seed, self.asset_num_envs = world.cfg.seed, world.cfg.scene.num_envs
            self.scene_selection = selection
            self.randomization.background = recipe
            self.randomization.scene_id = selection['scene_id'] if selection else None
            if background is not None:
                world.cfg.background = background
            if spacing is not None and not getattr(self, '_explicit_env_spacing', False):
                world.cfg.scene.env_spacing = spacing
        self.architecture()
        from plugin.randomizer import RandomBackground
        from plugin.randomizer.architecture import BackgroundRecipe
        world = self.env_builder.world
        if isinstance(world.cfg.background, RandomBackground):
            self.randomization.background = BackgroundRecipe(world.cfg.background)
            _, world.cfg.background, _, _ = self.randomization.background.resolve_selected(
                self.asset_resources, seed=world.cfg.seed, env_ids=tuple(range(world.cfg.scene.num_envs)),
                num_envs=world.cfg.scene.num_envs)

    @property
    def check(self) -> Check | None:
        """Return the shared task check, or None for scenes without an objective."""
        return self._check

    def __init__(self, cfg: Any = None) -> None:
        from roboevolve.runtime import EnvBuilder

        self.cfg = cfg if cfg is not None else TaskCfg().to_config()
        from plugin.randomizer.scene import declare_actor, declare_robot, resolve_native_pose
        self.env_builder = EnvBuilder(architecture=self.declare_architecture,
            actor_resolver=declare_actor, robot_resolver=declare_robot, pose_resolver=resolve_native_pose)

    @cached_property
    def randomization(self):
        from plugin.randomizer.architecture import ArchitecturePlan
        return ArchitecturePlan()

    @property
    def asset_resources(self):
        return self.env_builder.resources

    # Declaration helpers remain available to task implementations while the
    # native builder stays a separate component.
    def create_actor(self, *args: Any, type: str | None = None, actor_type: str | None = None,
                     name: str | None = None, res_path: Any = None, pose: Any = None, **kwargs: Any) -> Any:
        kind = type or actor_type
        # Low-level native cfg declarations remain available for custom scenes.
        if args or "ref_or_path" in kwargs:
            if not args and name is not None:
                args = (name,)
            if pose is not None:
                self.randomization.native_poses[args[0]] = pose
            return self.env_builder.create_actor(*args, actor_type=kind, pose=pose, **kwargs)
        if kind is None:
            raise TypeError("create_actor requires type or actor_type")
        defaults = getattr(self.cfg, kind, None)
        options = dict(defaults or {})
        base_pose = options.pop("base_pose", None)
        options.update(kwargs)
        default_path = options.pop("res_path", None)
        path = res_path if res_path is not None else default_path
        if path is None and options.get("random_actor") not in (None, False, True):
            path = options.pop("random_actor")
            from plugin.randomizer.declarations import RandomActor
            path = path if isinstance(path, RandomActor) else RandomActor(path)
        if path is None:
            raise ValueError(f"create_actor({kind!r}) requires res_path or cfg.{kind}['res_path']")
        default_pose = options.pop("pose", None)
        active = _ACTIVE_RESET.get()
        default_pose = default_pose if active is not None and active[0] is self else base_pose
        selected_pose = pose if pose is not None else default_pose
        if active is not None and active[0] is self:
            result = self._interaction_call(active[1], "create_actor", name=name or kind,
                actor_type=kind, res_path=path, pose=selected_pose, **options)
        else:
            self.randomization.actor(name or kind, kind, path, selected_pose, options)
            if self.randomization.episode_ids is not None:
                options.update(task_id=self.randomization.task_id, episode_ids=self.randomization.episode_ids)
            self.env_builder.declare_actor(name=name or kind, actor_type=kind,
                                          res_path=path, pose=selected_pose, **options)
            result = None
        from plugin.interaction.actor import SceneObject
        return SceneObject(name or kind, "actor", self, result)

    def random_actor(self, pattern=None, *, candidates=(), replace=True, group=None):
        from plugin.randomizer.declarations import RandomActor
        return RandomActor(pattern, tuple(candidates), replace, group)

    def random_pose(self, **ranges: Any):
        from plugin.randomizer.declarations import RandomPose
        return RandomPose(**ranges)

    def prohibit_area(self, name: str, polygon: Any, *, on: str | None = None):
        active = _ACTIVE_RESET.get()
        if active is not None and active[0] is self:
            return self._interaction_call(active[1], "prohibit_area", name=name, polygon=polygon, on=on)
        from plugin.randomizer.scene import resolve_create
        view = self.env_builder.scene_layout
        view.execute(resolve_create(view.observation(), self.asset_resources, areas=((name, polygon, on),),
                                    env_ids=tuple(range(view.num_envs))))

    def create_robot(self, *args: Any, name: str | None = None, res_path: Any = None, **kwargs: Any) -> Any:
        if res_path is None:
            if not args and name is not None:
                args = (name,)
            return self.env_builder.create_robot(*args, **kwargs)
        if args:
            raise TypeError("Use name= with res_path= for an embodiment declaration")
        options = dict(getattr(self.cfg, "robot", {}) or {})
        options.update(kwargs)
        active = _ACTIVE_RESET.get()
        if active is not None and active[0] is self:
            result = self._interaction_call(active[1], "create_robot", name=name, res_path=res_path, **options)
        else:
            self.env_builder.declare_robot(name=name, res_path=res_path, **options)
            result = None
        from plugin.interaction.actor import SceneObject
        return SceneObject(name, "robot", self, result)

    def _place_object(self, kind, name, pose):
        if self._build_view is not None:
            from plugin.interaction.layout import place_objects
            return self._build_view.run(place_objects, env_ids=tuple(range(self._build_view.num_envs)),
                                        **{kind + "s": {name: pose}})
        active = _ACTIVE_RESET.get()
        if active is None or active[0] is not self:
            raise RuntimeError("Scene pose updates belong in reset_session().")
        session = active[1]
        return session.for_envs(session.env_ids).call(f"interaction.place_{kind}", name=name, pose=pose)

    def set_poses(self, placements):
        """Place several batch objects together, resolving supports before dependents."""
        actors = {obj.name: pose for obj, pose in placements.items() if obj.kind == "actor"}
        robots = {obj.name: pose for obj, pose in placements.items() if obj.kind == "robot"}
        if self._build_view is not None:
            from plugin.interaction.layout import place_objects
            return self._build_view.run(place_objects, env_ids=tuple(range(self._build_view.num_envs)),
                                        actors=actors, robots=robots)
        active = _ACTIVE_RESET.get()
        if active is None or active[0] is not self:
            raise RuntimeError("Scene pose updates belong in reset_session().")
        session = active[1]
        return session.for_envs(session.env_ids).tools("interaction").place_objects(actors=actors, robots=robots)

    def execute_reset_session(self, session, *, shuffle=False, episode_ids=None):
        """Bind the creation helpers to interpreter tools for this lifecycle phase."""
        token = _ACTIVE_RESET.set((self, session))
        try:
            if episode_ids is not None:
                return self.reset_session(session, shuffle=shuffle, episode_ids=episode_ids)
            return self.reset_session(session, shuffle=shuffle)
        finally:
            _ACTIVE_RESET.reset(token)

    @staticmethod
    def _interaction_call(session, operation, **arguments):
        if isinstance(session, EnvSession):
            raise ValueError("Scene topology is world-wide; initialize with the full Session")
        return session.for_envs(session.env_ids).call("interaction." + operation, **arguments)

    def create_sensor(self, *args: Any, **kwargs: Any) -> Any:
        return self.env_builder.create_sensor(*args, **kwargs)

    @property
    def actor_cfgs(self) -> tuple[Any, ...]:
        return self.env_builder.actor_cfgs

    @property
    def robot_cfgs(self) -> tuple[Any, ...]:
        return self.env_builder.robot_cfgs

    @property
    def sensor_cfgs(self) -> tuple[Any, ...]:
        return self.env_builder.sensor_cfgs

    def register_check(self, plugins: Any, *, world_id: str, env_nums: int) -> Check | None:
        """Bind the task definition to the plugin-owned stateful backend."""

        check = self.check
        if check is None:
            return None
        CheckManager.load(plugins).bind(check, world_id=world_id, env_nums=env_nums)
        return check

    def check_observation(self, session: EnvSession):
        """Give run-time predicates the same selected read/env_ids view as Check."""
        perception = session.tools("perception")
        class Descriptions(dict):
            def __init__(self, describe):
                super().__init__()
                self.describe = describe

            def __missing__(self, name):
                self[name] = self.describe(name)
                return self[name]

        # Observation readers may pass env_ids; this view keeps the Session selection.
        return SimpleNamespace(env_ids=session.env_ids,
            metadata={"robots": Descriptions(lambda name: perception.describe(name)),
                      "actors": Descriptions(lambda name: perception.describe_actor(name))},
            read=lambda key, *, env_ids=None: perception.read(key))

    def check_result(self, session: EnvSession):
        """Query the registered backend for this session's selected environments."""
        if self.check is None:
            raise ValueError("This task has no check definition")
        return session.tools("check").result(name=self.check.name)


__all__ = ["TaskCfg", "BaseTask", "Session", "EnvSession", "SessionToolCall"]
