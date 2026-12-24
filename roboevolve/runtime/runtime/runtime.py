"""Unified application and world control for one Isaac Sim process.

``Runtime`` owns one Kit launch, one cross-World ActionManager, and one World.
Multi-device and multi-process routing belongs to :mod:`runtime_manager`. The default launch path is Isaac
Lab's ``launch_simulation`` context manager. Direct ``SimulationApp`` launch is
not a Runtime mode because this framework depends on Isaac Lab's resolved
physics and launcher lifecycle. Isaac-coupled world modules are imported only
after that launch context has produced a live Kit application.
"""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import AbstractContextManager, ExitStack
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from queue import Empty, Queue
import math
import threading
import sys
from types import TracebackType
from typing import TYPE_CHECKING, Any, Callable, Mapping
from roboevolve.utils.config import config_values

from roboevolve.interface import ActionCommand, Interaction, Pause, Reset, UpdateResetState, SetBackground, Wait, DrawFrames, CreateScene, ReplaceScene, PlaceScene, CameraRequest, AttachParticles, ReleaseParticles
from roboevolve.interface.action_manager import ActionManager
from roboevolve.interface.interaction import InteractionKind
from roboevolve.observation.observation import Observation, _copy
from roboevolve.observation.utils.transport import ObservationRequest, ObservationResponse

if TYPE_CHECKING:
    from .runtime_manager import RuntimeCfg
    from roboevolve.scene.scene import BaseScene as BaseSceneType
    from roboevolve.scene.scene import EnvBuilder as EnvBuilderType
    from roboevolve.scene.scene import WorldCfg as WorldCfgType
    from roboevolve.scene.scene import WorldState as WorldStateType


# Native classes are bound by ``load_native_types`` after Kit has started.
# Runtime itself remains importable for control-plane wiring and tests.
BaseScene: Any = None
EnvBuilder: Any = None
WorldCfg: Any = None
WorldState: Any = None


def _native(name):
    public = sys.modules.get("roboevolve.runtime.runtime")
    return getattr(public, name, globals()[name]) if public is not None else globals()[name]


class RuntimeCancelled(RuntimeError):
    pass


@dataclass
class _Request:
    command: Any
    reply: Future


@dataclass
class _FieldRead:
    fetch: Callable
    reply: Future


class _CommandObservation(Observation):
    """Revision-bound view. Fetch selected rows on the Kit owner thread on first use."""
    def __init__(self, keys, metadata, fetch):
        super().__init__(allowed_keys=keys, world_id=metadata["world_id"], metadata=metadata)
        self._keys = tuple(keys)
        self._fetch = fetch

    def permits(self, keys):
        return set(keys).issubset(self._allowed_keys)

    def read_many(self, keys, world_ids=None, env_ids=None, *, target_device=None):
        keys = tuple(dict.fromkeys(keys))
        if not self.permits(keys):
            raise PermissionError("Field outside command observation selection")
        world = self.metadata["world_id"]
        if world_ids is not None:
            selected = (world_ids,) if isinstance(world_ids, str) else tuple(world_ids)
            if selected != (world,):
                raise ValueError("Invalid world selection for command observation")
        if not keys:
            return {}
        return self._fetch(self.metadata["revision"], keys, env_ids, target_device)

    def read(self, key=None, world_ids=None, env_ids=None, *, target_device=None):
        keys = (key,) if isinstance(key, str) else self._keys if key is None else key
        values = self.read_many(keys, world_ids, env_ids, target_device=target_device)
        return values[key] if isinstance(key, str) else values


class CommandClient:
    """Only submit/response access. No Runtime, World or native object reference."""
    def __init__(self, requests, cancelled, observation):
        self._requests = requests
        self._cancelled = cancelled
        self.observation = observation
        self._finished = threading.Event()

    def submit(self, command):
        if not isinstance(command, (ActionCommand, Interaction)):
            raise TypeError("Runtime accepts only ActionCommand or Interaction")
        if self._cancelled.is_set() or self._finished.is_set():
            raise RuntimeCancelled("Runtime command loop is closed")
        reply = Future()
        self._requests.put(_Request(command, reply))
        while not reply.done():
            if self._cancelled.wait(.02) and not reply.done():
                raise RuntimeCancelled("Runtime command loop is closed")
        self.observation = reply.result()
        return self.observation

    def close(self):
        """Signal that the producer has finished submitting commands."""
        self._finished.set()


class RuntimeMode(StrEnum):
    MANUAL = "manual"
    COMMAND = "command"


@dataclass(frozen=True)
class EnvAddress:
    world_id: str
    env_id: int


@dataclass(frozen=True)
class ObservationPacket:
    """Atomic, owned state and observation snapshot crossing a Runtime boundary."""

    instance_id: str
    world_id: str
    state: WorldState
    observation: Any
    revision: int = 0


@dataclass(frozen=True)
class IsaacSimInstance:
    instance_id: str
    device_id: str
    simulation_app: Any
    world: BaseScene
    owns_simulation_app: bool = True


LaunchContextFactory = Callable[[Mapping[str, Any], str], AbstractContextManager[Any]]
AppFactory = LaunchContextFactory


class Runtime:
    """Own one complete Isaac Sim instance on one device."""

    _native_lock = threading.RLock()
    _native_owner: "Runtime | None" = None

    def __init__(
        self,
        *,
        instance_id: str = "instance",
        device_id: str = "cuda:0",
        scene_cfg_factory: Any | None = None,
        launch_context_factory: LaunchContextFactory | None = None,
        app_factory: AppFactory | None = None,
        simulation_app: Any | None = None,
        simulation_app_factory: AppFactory | None = None,
        action_manager: ActionManager | None = None,
        runtime_cfg: RuntimeCfg | None = None,
        mode: RuntimeMode | str = RuntimeMode.MANUAL,
    ) -> None:
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ValueError("instance_id must be a non-empty string.")
        if not isinstance(device_id, str) or not device_id.strip():
            raise ValueError("device_id must be a non-empty string.")
        if launch_context_factory is not None and app_factory is not None:
            raise TypeError("Pass launch_context_factory or app_factory, not both.")
        if (launch_context_factory is not None or app_factory is not None) and simulation_app_factory is not None:
            raise TypeError("Pass one launch context factory only.")
        if runtime_cfg is None:
            from roboevolve.runtime.runtime.runtime_manager import RuntimeCfg
            runtime_cfg = RuntimeCfg().to_config()
        self.runtime_cfg = runtime_cfg
        if action_manager is not None:
            if runtime_cfg is not None and config_values(action_manager.cfg) != config_values(self.runtime_cfg.action_manager):
                raise ValueError("Injected ActionManager configuration disagrees with RuntimeCfg")
            self.runtime_cfg.action_manager = action_manager.cfg
            action_manager.cfg = self.runtime_cfg.action_manager
        self.instance_id = instance_id.strip()
        self._mode = RuntimeMode(mode)
        self._owner_thread = threading.get_ident()
        self._command_loop_active = False
        self._command_client = self._camera_control = self._command_collision_cache = None
        self.device_id = device_id.strip()
        self.scene_cfg_factory = scene_cfg_factory
        self.app_factory = launch_context_factory or app_factory or simulation_app_factory
        self.simulation_app = simulation_app
        self._owns_action_manager = action_manager is None
        self.action_manager = action_manager if action_manager is not None else ActionManager(self.runtime_cfg.action_manager)
        self.phase = "created"
        self.scene: BaseScene | None = None
        self._launch_context: AbstractContextManager[Any] | None = None
        self._scene_module = None
        self._launch_value: Any | None = None
        self._launched_physics_cfg: Any | None = None
        if self.simulation_app is not None:
            # A caller that owns the launch context has already crossed the
            # Kit boundary; publish native classes before task construction.
            self._load_native_types()

    @property
    def instance(self) -> IsaacSimInstance | None:
        if self.scene is None:
            return None
        return IsaacSimInstance(
            self.instance_id,
            self.device_id,
            self.simulation_app,
            self.scene,
            self._launch_context is not None,
        )

    @property
    def launch_value(self) -> Any | None:
        return self._launch_value

    def create_scene(
        self,
        cfg: "WorldCfgType",
        env_builder: "EnvBuilderType",
        *,
        world_id: str = "world",
        scene_cfg_factory: Any | None = None,
        app_config: Mapping[str, Any] | None = None,
        **manager_kwargs: Any,
    ) -> "BaseSceneType":
        if self.scene is not None:
            raise RuntimeError("A Runtime can own only one BaseScene.")
        # An injected factory is an adapter/test boundary: it is safe to
        # enter only that caller-provided context here.  The real launcher
        # path has no factory and therefore requires an explicit ``start``.
        if self.simulation_app is None and self.app_factory is not None:
            self.start(app_config=app_config, cfg=cfg)
        self._require_started()
        self._load_native_types()
        if self._launched_physics_cfg is not None:
            cfg.sim.physics = self._launched_physics_cfg
        # Application tasks own EnvBuilder as a component.  Keep this
        # boundary generic so core runtime does not import repository tasks.
        component = getattr(env_builder, "env_builder", None)
        if component is not None:
            env_builder = component
        if "action_manager" in manager_kwargs:
            raise TypeError("Runtime owns action_manager; inject it when constructing Runtime.")
        if "runtime_cfg" in manager_kwargs:
            raise TypeError("Runtime owns runtime_cfg; inject it when constructing Runtime.")
        world: Any | None = None
        try:
            builder_type = _native("EnvBuilder")
            scene_type = _native("BaseScene")
            if builder_type is not None and not isinstance(env_builder, builder_type):
                raise TypeError("env_builder must be an EnvBuilder instance.")
            world = scene_type(
                cfg,
                world_id=world_id,
                env_builder=env_builder,
                scene_cfg_factory=scene_cfg_factory or self.scene_cfg_factory,
                simulation_app=self.simulation_app,
                device_id=self.device_id,
                action_manager=self.action_manager,
                runtime_cfg=self.runtime_cfg,
                **manager_kwargs,
            )
            world.initialize()
        except BaseException:
            cleanup_errors: list[BaseException] = []
            if world is not None:
                try:
                    world.close()
                except BaseException as exc:
                    cleanup_errors.append(exc)
            self.scene = None
            if cleanup_errors:
                raise RuntimeError("World initialization cleanup failed") from cleanup_errors[0]
            raise
        self.scene = world
        return world

    @property
    def world(self):
        """Compatibility access to the owned BaseScene; no separate BaseWorld exists."""
        return self.scene

    @world.setter
    def world(self, value):
        self.scene = value

    def create_world(self, cfg, env_builder, **kwargs):
        """Existing task entry point for create_scene()."""
        return self.create_scene(cfg, env_builder, **kwargs)

    @property
    def state(self):
        return self._require_world().state

    @property
    def revision(self):
        return self._require_world().revision

    @property
    def cfg(self):
        return self._require_world().cfg

    @property
    def world_id(self):
        return self._require_world().world_id

    @property
    def actor_manager(self):
        return self._require_world().actor_manager

    @property
    def robot_manager(self):
        return self._require_world().robot_manager

    @property
    def sensor_manager(self):
        return self._require_world().sensor_manager

    @property
    def layout_manager(self):
        return self._require_world().layout_manager

    @property
    def background_manager(self):
        return self._require_world().background_manager

    @property
    def observation_manager(self):
        return self._require_world().observation_manager

    def start(self, *, app_config: Mapping[str, Any] | None = None, cfg: Any | None = None) -> Any:
        """Start Kit before any world is created.

        ``RuntimeManager`` owns the process/actor boundary.  This method owns
        the native boundary inside that process.  It must be called explicitly
        before :meth:`create_world`; world construction never starts Kit as a
        hidden side effect.
        """
        if self.simulation_app is not None:
            self._claim_native_slot()
            self._load_native_types()
            self.phase = "ready"
            return self.simulation_app

        if self._owns_action_manager and self.phase in ("closed", "recovery_required"):
            self.action_manager = ActionManager(self.runtime_cfg.action_manager)
        self._claim_native_slot()
        context: AbstractContextManager[Any] | None = None
        try:
            context = self._open_launch_context(app_config or {}, cfg)
            self._launch_context = context
            self._launch_value = context.__enter__()
            physics = (app_config or {}).get("physics")
            if physics and self._scene_module is None:
                if self._launch_value is None:
                    raise RuntimeError("Launcher did not resolve the requested physics backend")
                self._launched_physics_cfg = self._launch_value
                physics_options = (app_config or {}).get("physics_options", {})
                if self.app_factory is None:
                    from roboevolve.engine.physics import physics_backends
                    from roboevolve.engine.physics.mujoco import MuJoCoPhysics

                    if physics_backends.resolve(physics) is MuJoCoPhysics:
                        physics_options = dict(physics_options)
                        physics_options["solver_cfg"] = {
                            "integrator": MuJoCoPhysics.default_integrator,
                            **physics_options.get("solver_cfg", {}),
                        }
                if physics_options:
                    from roboevolve.engine.physics import with_isaaclab_physics_options
                    self._launched_physics_cfg = with_isaaclab_physics_options(
                        self._launched_physics_cfg, physics_options)
            self.simulation_app = self._get_simulation_app(context)
            self._load_native_types()
            self.phase = "ready"
            return self.simulation_app
        except BaseException:
            cleanup_errors: list[BaseException] = []
            if context is not None:
                try:
                    context.__exit__(*self._exception_tuple())
                except BaseException as exc:
                    cleanup_errors.append(exc)
            self._clear_after_failed_create()
            if cleanup_errors:
                raise RuntimeError("Runtime startup cleanup failed") from cleanup_errors[0]
            raise

    def get(self, world_id: str = "world") -> "BaseSceneType":
        world = self.scene
        if world is None or world.world_id != world_id:
            raise KeyError(world_id)
        return world

    def resolve(self, address: EnvAddress) -> "BaseSceneType":
        world = self.get(address.world_id)
        if not 0 <= address.env_id < world.cfg.scene.num_envs:
            raise IndexError(address.env_id)
        return world

    def step(self) -> "WorldStateType":
        self._require_manual_mode()
        world = self._require_world()
        try:
            return world.step()
        except BaseException:
            if getattr(world, "phase", None) == "recovery_required":
                self.phase = "recovery_required"
            raise

    @property
    def mode(self) -> RuntimeMode:
        return self._mode

    def set_mode(self, mode: RuntimeMode | str) -> None:
        """Select an execution mode while no command loop is active."""
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("Runtime mode must be selected on its owner thread")
        if self._command_loop_active or self._command_client is not None:
            raise RuntimeError("Cannot change Runtime mode while its loop is active")
        self._mode = RuntimeMode(mode)

    def _require_manual_mode(self) -> None:
        if self.mode is not RuntimeMode.MANUAL or self._command_loop_active:
            raise RuntimeError("Direct control is disabled in command mode; submit an Action/Interaction")
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("Runtime control must execute on its owner thread")

    def _command_snapshot(self, keys, on_state, command=None):
        from fnmatch import fnmatchcase
        world = self._require_world()
        if on_state is not None:
            on_state(command)
        if any(any(char in key for char in "*?[") for key in keys):
            available = world.observation_manager.available_keys(world_ids=(world.world_id,))
            keys = tuple(dict.fromkeys(
                field for pattern in keys
                for field in (tuple(key for key in available if fnmatchcase(key, pattern))
                              if any(char in pattern for char in "*?[") else (pattern,))))
        state = world.state
        metadata = {**state.metadata, "world_id": world.world_id, "revision": world.revision,
                    "physics_step": state.physics_step_count, "simulation_time": getattr(state, "simulation_time", None)}
        if fetch := getattr(self, "_command_field_reader", None):
            return _CommandObservation(keys, metadata, fetch)
        view = world.observation_manager.create_observation(
            world_ids=(world.world_id,), allowed_keys=keys, admin=False)
        # Requested fields of not-yet-created entities are absent until their
        # creation Interaction succeeds. Other invalid fields still fail loudly.
        readable = []
        for key in keys:
            parts = key.split("/")
            if parts[0] in {"actor", "robot"} and len(parts) > 1:
                registry = getattr(world, f"{parts[0]}_manager")
                if parts[1] not in registry and parts[2:] != ["exists"]:
                    continue
            readable.append(key)
        # Collision geometry is immutable until its own publication timestamp
        # changes. Do not re-fetch/copy a static room at every control frame.
        state = world.state
        collision = state.metadata.get('collision')
        static_keys = tuple(key for key in readable if key.startswith('background/collision/'))
        token = None if collision is None else (world.world_id, collision['id'], collision['timestamp'], static_keys)
        cache = self._command_collision_cache
        if cache is None or cache[0] != token:
            static_values = {key: _copy(value) for key,value in view.read_many(static_keys).items()} if static_keys else {}
            self._command_collision_cache = token, static_values
        else:
            static_values = cache[1]
        values = {key: _copy(value) for key, value in view.read_many(
            tuple(key for key in readable if key not in static_keys)).items()}
        values.update(static_values)
        return Observation(values, allowed_keys=keys, world_id=world.world_id, metadata=metadata)

    def open_commands(self, *, observation_keys, allowed_interactions=None, on_frame=None, on_state=None,
                      on_draw_frames=None, on_idle=None, lazy_observations=False):
        """Create a command-only channel on the native owner thread."""
        if self.mode is not RuntimeMode.COMMAND:
            raise RuntimeError("Runtime command channel requires mode='command'")
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("Runtime command channel must open on its creating thread")
        if self._command_loop_active or self._command_client is not None:
            raise RuntimeError("Runtime command loop is already active")
        if on_draw_frames is not None and not callable(on_draw_frames):
            raise TypeError("on_draw_frames must be callable")
        if on_idle is not None and not callable(on_idle):
            raise TypeError("on_idle must be callable")
        self._require_world()
        keys = tuple(observation_keys)
        if not keys or any(not isinstance(key, str) or not key for key in keys):
            raise ValueError("observation_keys must explicitly select fields")
        from roboevolve.interface import Sync
        allowed = tuple(allowed_interactions) if allowed_interactions is not None else (Pause, Reset, UpdateResetState, SetBackground, Wait, DrawFrames, CreateScene, ReplaceScene, PlaceScene, Sync, CameraRequest, AttachParticles, ReleaseParticles)
        client = CommandClient(Queue(), threading.Event(), None)
        if lazy_observations:
            world = self._require_world()

            def fetch(revision, names, env_ids, target_device):
                def on_owner():
                    if world.revision != revision:
                        raise RuntimeError("Observation frame has expired")
                    view = world.observation_manager.create_observation(world_ids=(world.world_id,),
                                                                        allowed_keys=names, admin=False)
                    return {key: _copy(value) for key, value in
                            view.read_many(names, env_ids=env_ids, target_device=target_device).items()}

                if client._finished.is_set() or client._cancelled.is_set():
                    raise RuntimeCancelled("Runtime command channel is closed")
                if threading.get_ident() == self._owner_thread:
                    return on_owner()
                reply = Future()
                client._requests.put(_FieldRead(on_owner, reply))
                while not reply.done():
                    if client._finished.is_set() or client._cancelled.wait(.002):
                        raise RuntimeCancelled("Runtime command channel is closed")
                return reply.result()

            self._command_field_reader = fetch
        else:
            self._command_field_reader = None
        try:
            client.observation = self._command_snapshot(keys, on_state)
        except BaseException:
            self._command_field_reader = None
            raise
        self._command_client = client
        self._command_idle = on_idle
        self._command_options = (keys, allowed, on_frame, on_state, on_draw_frames)
        return client

    def _camera_request(self, command):
        from roboevolve.scene.sensor.sensors.camera import CameraControl
        world = self._require_world()
        if self._camera_control is None or self._camera_control.world is not world:
            self._camera_control = CameraControl(world)
        return self._camera_control.execute(command)

    def serve_commands(self):
        """Consume Action/Interaction on the owner thread until the channel closes.

        The caller owns the producer thread and its result; Runtime has no
        knowledge of tasks, sessions or interpreters.
        """
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("Runtime command loop must execute on its creating thread")
        client = self._command_client
        if client is None or self._command_loop_active:
            raise RuntimeError("Open one command channel before serving it")
        world = self._require_world()
        keys, allowed, on_frame, on_state, on_draw_frames = self._command_options
        requests, cancelled = client._requests, client._cancelled

        def check_alive():
            if self.simulation_app is not None and not self.simulation_app.is_running():
                raise RuntimeCancelled("Simulation window closed")
            if world.sim.is_stopped():
                raise RuntimeCancelled("Simulation stopped")

        def step(label, *, wait=None):
            check_alive()
            self._wait_for_play()
            if wait is not None and wait.physical:
                world.step(single=True)
            else:
                world.step()
            if on_state is not None:
                on_state(wait)
            if on_frame is not None:
                on_frame(label)

        def consume(command):
            from roboevolve.interface import CommandBatch, Sync
            from roboevolve.interface.action import ActionType
            from roboevolve.interface.interaction import SetPose, SetVelocity

            def authorize_action(action):
                if action.set_state:
                    group = action.group('joint')
                    permission = SetPose if group.action_type is ActionType.QPOS else SetVelocity
                    if permission not in allowed:
                        raise PermissionError(f"Interaction is not granted: {permission.__name__} (Action.set_state)")

            if isinstance(command, CommandBatch):
                actions = [c for c in command.commands if isinstance(c, ActionCommand)]
                if any(isinstance(c, Wait) and c.final for c in command.commands):
                    raise ValueError("Final waits require a separate round")
                if any(isinstance(c, Wait) and c.physical for c in command.commands):
                    raise ValueError("Physical waits require a separate round")
                if any(isinstance(c, UpdateResetState) for c in command.commands) and any(
                    isinstance(c, (ActionCommand, Wait)) for c in command.commands
                ):
                    raise ValueError("UpdateResetState requires a separate barrier after actions and waits")
                # Validate the complete envelope before any native mutation.
                robots = set()
                for child in command.commands:
                    if isinstance(child, ActionCommand):
                        authorize_action(child)
                        if child.world != world.world_id:
                            raise ValueError("Command targets another World")
                        if child.robot_name in robots:
                            raise ValueError("Batch actions must be composed per robot")
                        robots.add(child.robot_name)
                        if "dt" in child.metadata:
                            dt = float(world.cfg.sim.dt) * int(world.cfg.decimation)
                            if not math.isclose(child.metadata["dt"], dt, rel_tol=1e-7):
                                raise ValueError("Action trajectory dt must match Runtime control dt")
                    elif type(child) not in allowed:
                        raise PermissionError(f"Interaction is not granted: {type(child).__name__}")
                    if isinstance(child, DrawFrames) and on_draw_frames is None:
                        raise RuntimeError("DrawFrames requires an on_draw_frames renderer")
                from roboevolve.scene.layout.utils.scene_creation import prepare_layout_batch
                children = prepare_layout_batch(world, command.commands)
                steps = max((c.duration for c in actions), default=0)
                command_results = [{} for _ in command.commands]
                for child_index, child in enumerate(children):
                    if isinstance(child, ActionCommand):
                        continue
                    if isinstance(child, Pause):
                        self._pause_until_resume(child.metadata.get("reason", ""))
                        world.render()
                    elif isinstance(child, CameraRequest):
                        command_results[child_index] = {"camera_result": self._camera_request(child)}
                    elif isinstance(child, Sync):
                        pass
                    elif isinstance(child, SetBackground):
                        world.background_manager.replace_selected(child.configuration, child.env_ids)
                        world._revision += 1
                    elif isinstance(child, UpdateResetState):
                        world.update_reset_state(child.env_ids)
                    elif isinstance(child, Reset):
                        ids = child.selected_env_ids
                        if ids is None or ids:
                            world.reset(ids)
                            if on_state is not None:
                                on_state(child)
                    elif isinstance(child, Wait):
                        steps = max(steps, child.steps)
                    elif isinstance(child, DrawFrames):
                        on_draw_frames(child, world.scene.env_origins)
                        self._pump_ui()
                    elif isinstance(child, CreateScene):
                        world.create_scene(child)
                        command_results[child_index] = {"creation": dict(world.state.metadata["creation"])}
                    elif isinstance(child, PlaceScene):
                        world.place_scene(child)
                        command_results[child_index] = {"placement": dict(world.state.metadata["placement"])}
                    elif child.kind == InteractionKind.RUNTIME:
                        raise ValueError("Unknown Runtime interaction")
                    else:
                        world.apply_interaction(child)
                        steps = max(steps, 1)
                if len(actions) == 1:
                    world.apply_action(actions[0])
                elif actions:
                    world.action_manager.submit_many(actions)
                for index in range(steps):
                    step(f"batch:{index:04d}")
                observation = self._command_snapshot(keys, on_state, command)
                observation.metadata["command_results"] = tuple(command_results)
                return observation
            if isinstance(command, ActionCommand):
                authorize_action(command)
                if command.world != world.world_id:
                    raise ValueError("Command targets another World")
                if "dt" in command.metadata:
                    control_dt = float(world.cfg.sim.dt) * int(world.cfg.decimation)
                    if not math.isclose(command.metadata["dt"], control_dt, rel_tol=1e-7):
                        raise ValueError("Action trajectory dt must match Runtime control dt")
                world.apply_action(command)
                for index in range(command.duration):
                    step(f"{command.metadata.get('skill', 'action')}:{index:04d}")
            else:
                if type(command) not in allowed:
                    raise PermissionError(f"Interaction is not granted: {type(command).__name__}")
                if isinstance(command, Pause):
                    self._pause_until_resume(command.metadata.get("reason", ""))
                    world.render()
                elif isinstance(command, CameraRequest):
                    result = self._camera_request(command)
                    return self._command_snapshot(keys, on_state, command).with_metadata({"camera_result": result})
                elif isinstance(command, Sync):
                    pass
                elif isinstance(command, CreateScene):
                    world.create_scene(command)
                elif isinstance(command, PlaceScene):
                    world.place_scene(command)
                elif isinstance(command, SetBackground):
                    world.background_manager.replace_selected(command.configuration, command.env_ids)
                    world._revision += 1
                elif isinstance(command, UpdateResetState):
                    world.update_reset_state(command.env_ids)
                elif isinstance(command, Reset):
                    ids = command.selected_env_ids
                    if ids is None or ids:
                        world.reset(ids)
                elif isinstance(command, Wait):
                    for index in range(command.steps):
                        step(f"wait:{index:04d}", wait=command if command.physical or command.final else None)
                elif isinstance(command, DrawFrames):
                    if on_draw_frames is None:
                        raise RuntimeError("DrawFrames requires an on_draw_frames renderer")
                    on_draw_frames(command, world.scene.env_origins)
                    self._pump_ui()
                elif command.kind == InteractionKind.RUNTIME:
                    raise ValueError("Unknown Runtime interaction")
                else:
                    world.apply_interaction(command)
                    step(type(command).__name__)
            # Final waits already published every control tick, including the last.
            notify = None if isinstance(command, Wait) and command.final else on_state
            return self._command_snapshot(keys, notify, command)

        self._command_loop_active = True
        pending = None
        try:
            while not client._finished.is_set():
                check_alive()
                try:
                    pending = requests.get(timeout=.01)
                except Empty:
                    self._pump_ui()
                    continue
                try:
                    if isinstance(pending, _FieldRead):
                        try:
                            pending.reply.set_result(pending.fetch())
                        except Exception as exc:
                            pending.reply.set_exception(exc)
                        continue
                    pending.reply.set_result(consume(pending.command))
                except BaseException as exc:
                    if getattr(world, "phase", None) == "recovery_required":
                        self.phase = "recovery_required"
                    pending.reply.set_exception(exc)
                    # Native execution errors require recovery; never accept another command.
                    raise
                finally:
                    pending = None
        finally:
            cancelled.set()
            self._command_loop_active = False
            while not requests.empty():
                request = requests.get_nowait()
                request.reply.set_exception(RuntimeCancelled("Runtime stopped"))
            self._command_client = None
            self._command_options = None
            self._command_idle = None
            self._command_field_reader = None

    def run(self, program, *, observation_keys, allowed_interactions=None, on_frame=None, on_state=None,
            on_draw_frames=None, on_idle=None, lazy_observations=False):
        """Convenience runner for a command producer; collection owns its own worker."""
        client = self.open_commands(observation_keys=observation_keys,
                                    allowed_interactions=allowed_interactions,
                                    on_frame=on_frame, on_state=on_state, on_draw_frames=on_draw_frames, on_idle=on_idle,
                                    lazy_observations=lazy_observations)
        completed = Future()
        def produce():
            try:
                completed.set_result(program(client))
            except BaseException as exc:
                completed.set_exception(exc)
            finally:
                client.close()
        worker = threading.Thread(target=produce, name="command-producer", daemon=True)
        worker.start()
        try:
            self.serve_commands()
            return completed.result()
        finally:
            worker.join(timeout=.2)

    def _pump_ui(self) -> None:
        callback = getattr(self, "_command_idle", None)
        if callback is not None:
            callback()  # Owner-thread display work; never advances physics.
        if self.simulation_app is None:
            return
        # Headless collection has no UI to service while a planner is busy.
        # Extra Kit updates re-evaluate SyntheticData graphs without a new
        # simulation frame and contend with the planner for the same GPU.
        # Physics steps and explicit camera requests render through the World.
        if self.scene is not None and not self.scene.sim.has_gui:
            return
        import carb
        settings = carb.settings.get_settings()
        previous = settings.get("/app/player/playSimulations")
        settings.set("/app/player/playSimulations", False)
        try:
            self.simulation_app.update()
        finally:
            settings.set("/app/player/playSimulations", previous)

    def _wait_for_play(self) -> None:
        import time
        if self.simulation_app is None:
            return
        simulation = self._require_world().sim
        while not simulation.is_playing():
            if simulation.is_stopped() or not self.simulation_app.is_running():
                raise RuntimeCancelled("Simulation stopped or window closed")
            self._pump_ui()
            time.sleep(.01)

    def _pause_until_resume(self, reason: str) -> None:
        """Suspend command consumption without changing the physics timeline.

        SimulationContext.pause/play also dispatch backend/visualizer lifecycle
        callbacks (including a PhysX Fabric reattach on resume). A Session pause
        only pumps the application with physics disabled.
        """
        import time
        world = self._require_world()
        if self.simulation_app is None or not world.sim.has_gui:
            raise RuntimeError("Pause requires an interactive GUI")
        import omni.ui as ui
        resumed = threading.Event()
        window = ui.Window("Session paused", width=440, height=150)
        with window.frame:
            with ui.VStack(spacing=10):
                ui.Label(reason or "Paused at checkpoint", word_wrap=True)
                ui.Button("Continue", clicked_fn=resumed.set, height=32)
        print(f"[pause] {reason} — click Continue in Session paused; Stop to cancel", flush=True)
        try:
            while not resumed.is_set():
                if not self.simulation_app.is_running() or world.sim.is_stopped():
                    raise RuntimeCancelled("Simulation stopped or window closed")
                if not window.visible:
                    raise RuntimeCancelled("Session pause window closed")
                self._pump_ui()
                time.sleep(.01)
        finally:
            window.destroy()

    def reset(self, env_ids: Any = None) -> Any:
        self._require_manual_mode()
        return self._require_world().reset(env_ids)

    def render(self) -> Any:
        """Refresh the frontend; observations request camera captures separately."""
        self._require_manual_mode()
        world = self._require_world()
        world.render()
        return world.state

    def capture(self, *, names=None, env_ids=None, force=False):
        """Sample requested sensors without advancing physics."""
        self._require_manual_mode()
        world = self._require_world()
        return world.sensor_manager.sample(state=world.state, names=names, env_ids=env_ids, force=force)

    def apply_action(self, command: Any) -> Any:
        self._require_manual_mode()
        return self._require_world().apply_action(command)

    def apply_interaction(self, interaction: Any) -> Any:
        self._require_manual_mode()
        return self._require_world().apply_interaction(interaction)

    def apply_mutation(self, mutation: Any) -> Any:
        self._require_manual_mode()
        return self._require_world().apply_mutation(mutation)

    def read_observations(self, requests: Any) -> tuple[ObservationResponse, ...]:
        """Serve a batched, key/world/env lazy Observation request locally."""
        world = self._require_world()
        normalized = tuple(requests)
        if any(not isinstance(request, ObservationRequest) for request in normalized):
            raise TypeError("Runtime observation requests must be ObservationRequest values.")
        return world.observation_manager.read_world_batch(normalized)

    def available_observation_keys(self, world_id: str = "world") -> tuple[str, ...]:
        world = self.get(world_id)
        return tuple(world.observation_manager.available_keys(world_ids=(world_id,)))

    def snapshot(self) -> ObservationPacket:
        """Export state and observation atomically without advancing physics."""
        world = self._require_world()
        packet = ObservationPacket(
            instance_id=self.instance_id,
            world_id=world.world_id,
            state=world.state,
            observation=world.export_observation(),
            revision=world.revision,
        )
        return deepcopy(packet)

    def observation_frame(self) -> Any:
        """Return the latest frame envelope without materializing fields."""
        world = self._require_world()
        return world._capture_frame()

    def unload_world(self) -> None:
        """Keep the native application alive between tasks on a fixed slot."""
        if self._command_loop_active:
            raise RuntimeError("Cannot unload a World while its command loop is active")
        if self.scene is not None:
            self.scene.close()
            self.scene = None
        self._camera_control = self._command_collision_cache = None
        if self.simulation_app is not None:
            import omni.usd
            if not omni.usd.get_context().new_stage():
                raise RuntimeError("Failed to clear the previous task's USD stage")
        self.phase = "ready"

    def close(self) -> None:
        exception_info = sys.exc_info()
        errors: list[BaseException] = []

        def cleanup(callback, *args):
            try:
                callback(*args)
            except BaseException as exc:
                errors.append(exc)

        try:
            with ExitStack() as stack:
                if self._owns_action_manager:
                    stack.callback(cleanup, self.action_manager.close)
                if self._launch_context is not None:
                    stack.callback(cleanup, self._launch_context.__exit__, *exception_info)
                if self.scene is not None:
                    stack.callback(cleanup, self.scene.close)
        finally:
            self.scene = None
            self._launch_context = None
            self._launch_value = None
            self._scene_module = None
            self._launched_physics_cfg = None
            self.simulation_app = None
            self.phase = "recovery_required" if errors else "closed"
            self._release_native_slot()
        if errors:
            raise BaseExceptionGroup("Runtime close failed", errors)

    def _require_world(self) -> "BaseSceneType":
        if self.phase == "recovery_required":
            raise RuntimeError("Runtime suspended after a failed step. Unload the world before continuing.")
        if self.scene is None:
            raise RuntimeError("No BaseScene has been created.")
        return self.scene

    def _require_started(self) -> None:
        if self.simulation_app is None:
            raise RuntimeError(
                "Isaac Sim is not running. Call Runtime.start() (or pass an already "
                "running simulation_app) before Runtime.create_world()."
            )

    def _load_native_types(self) -> None:
        """Bind scene classes after the caller has started Kit."""
        global BaseScene, EnvBuilder, WorldCfg, WorldState
        from roboevolve.runtime import load_native_types, _active_scene_module

        expected = self._scene_module or "roboevolve.scene.scene"
        if _native("BaseScene") is not None and getattr(_active_scene_module, "__name__", expected) == expected:
            return
        native = load_native_types(app=self.simulation_app, scene_module=self._scene_module)
        BaseScene = native.BaseScene
        EnvBuilder = native.EnvBuilder
        WorldCfg = native.WorldCfg
        WorldState = native.WorldState

    def _open_launch_context(self, app_config: Mapping[str, Any], cfg: Any | None) -> AbstractContextManager[Any]:
        args = dict(app_config)
        args["device"] = self.device_id
        args["require_kit"] = True
        if self.app_factory is not None:
            context = self.app_factory(args, self.device_id)
            return context
        # CUDA backends require different MuJoCo versions. Select one before Kit starts.
        packages = {"newton_mjwarp": "newton-mjwarp-mesh/current", "lambdasim": "lambdasim/site"}
        if args.get("physics") in packages:
            from pathlib import Path
            package_dir = (Path(__file__).resolve().parents[3] / ".cache" / packages[args["physics"]]).resolve()
            if package_dir.is_dir() and str(package_dir) not in sys.path:
                sys.path.insert(0, str(package_dir))
        try:
            from isaaclab.app import launch_simulation
        except ImportError as exc:
            raise RuntimeError("Isaac Lab is required by Runtime; inject launch_context_factory only for tests.") from exc
        if args.get("physics"):
            from roboevolve.engine.physics import physics_backends
            backend = physics_backends.resolve(args["physics"])
            self._scene_module = backend.scene_module
            if self._scene_module:
                # Kit owns the cameras. This backend supplies the physics world.
                return launch_simulation(None, {**args, "physics": getattr(backend, "launcher_backend", "physx")})
            cfg = backend.launch_config(cfg)
            args["physics"] = getattr(backend, "launcher_backend", backend.backend_id)
        return launch_simulation(cfg, args)

    def _get_simulation_app(self, context: AbstractContextManager[Any]) -> Any:
        try:
            from omni.kit.app import get_app
        except ImportError as exc:
            raise RuntimeError("Kit launched but omni.kit.app.get_app is unavailable.") from exc
        return get_app()

    def _claim_native_slot(self) -> None:
        with type(self)._native_lock:
            owner = type(self)._native_owner
            if owner is not None and owner is not self:
                raise RuntimeError(f"Native simulation is already owned by Runtime {owner.instance_id!r}.")
            type(self)._native_owner = self

    def _release_native_slot(self) -> None:
        with type(self)._native_lock:
            if type(self)._native_owner is self:
                type(self)._native_owner = None

    def _clear_after_failed_create(self) -> None:
        self._launch_context = None
        self._launch_value = None
        self._launched_physics_cfg = None
        self.simulation_app = None
        if self._owns_action_manager:
            self.action_manager.close()
        self._release_native_slot()

    @staticmethod
    def _exception_tuple() -> tuple[type[BaseException], BaseException, TracebackType | None]:
        exc_type, exc, tb = sys.exc_info()
        assert exc_type is not None and exc is not None
        return exc_type, exc, tb


__all__ = [
    "AppFactory",
    "EnvAddress",
    "IsaacSimInstance",
    "ObservationPacket",
    "Runtime",
    "RuntimeMode",
    "LaunchContextFactory",
]
