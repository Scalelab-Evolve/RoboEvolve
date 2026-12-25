"""World registration, synchronized dispatch and Runtime process management."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, is_dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from omegaconf import DictConfig, OmegaConf

from roboevolve.interface.action_manager import ActionManager, ActionManagerCfg
from roboevolve.observation.observation_manager import (
    ObservationManager,
    ObservationManagerCfg,
)
from roboevolve.observation.utils.transport import (
    RayObservationEndpoint,
    RuntimeObservationEndpoint,
    map_packet_values,
    pack_ray_responses,
    pack_ray_value,
    unpack_ray_responses,
    unpack_ray_value,
)
from roboevolve.plugin.plugin_manager import PluginManager, PluginManagerCfg
from roboevolve.runtime.runtime.world_registry import (
    WorldBatchResult,
    WorldRegistration,
    WorldRegistry,
    WorldSelection,
    WorldView,
)
from roboevolve.runtime.service.service_manager import ServiceManager, ServiceManagerCfg
from roboevolve.scene.world_cfg import WorldCfg as WorldLaunchCfg
from roboevolve.utils.config import config_node, config_values

if TYPE_CHECKING:
    from roboevolve.observation.observation import PerceptionRouter
    from roboevolve.runtime.runtime import ObservationPacket, Runtime
    from roboevolve.scene.scene import EnvBuilder, WorldCfg, WorldState


@dataclass
class RuntimeManagerCfg:
    device_capacity: int = 1
    use_ray: bool = False
    share_world_services: bool = False
    ray_init_kwargs: dict[str, Any] = field(default_factory=dict)
    ray_actor_options: dict[str, Any] = field(default_factory=dict)
    task_session: str = "task.base_task:TaskSession"

    def __post_init__(self):
        if type(self.device_capacity) is not int or self.device_capacity < 1:
            raise ValueError("device_capacity must be a positive integer")
        if type(self.use_ray) is not bool:
            raise TypeError("use_ray must be boolean")
        if type(self.share_world_services) is not bool:
            raise TypeError("share_world_services must be boolean")


@dataclass
class RuntimeCfg:
    """Shared control-plane configuration owned by RuntimeManager.

    A standalone Runtime can consume this contract too. It does not imply that
    each worker owns a separate copy of the central aggregation managers.
    """
    runtime_manager: RuntimeManagerCfg = field(default_factory=RuntimeManagerCfg)
    observation_manager: ObservationManagerCfg = field(default_factory=ObservationManagerCfg)
    action_manager: ActionManagerCfg = field(default_factory=ActionManagerCfg)
    plugin_manager: PluginManagerCfg = field(default_factory=PluginManagerCfg)
    service_manager: ServiceManagerCfg = field(default_factory=ServiceManagerCfg)
    worlds: dict[str, Any] = field(default_factory=dict)

    def to_config(self, overrides=None):
        return config_node(type(self), self if overrides is None else OmegaConf.merge(self, overrides))

    @classmethod
    def from_config(cls, value):
        return config_node(cls, value)

    def __post_init__(self):
        for name, expected in (
            ("runtime_manager", RuntimeManagerCfg),
            ("observation_manager", ObservationManagerCfg),
            ("action_manager", ActionManagerCfg),
            ("plugin_manager", PluginManagerCfg),
            ("service_manager", ServiceManagerCfg),
        ):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be {expected.__name__}")


class _RayRuntimeWorker:
    """Ray actor target. Isaac Sim and all managers stay inside this actor."""

    def __init__(self, runtime_kwargs: Mapping[str, Any]):
        kwargs = dict(runtime_kwargs)
        # Worker observations serve native fields; only the central manager
        # owns persistence. Never let workers write to the same frame store.
        worker_cfg = deepcopy(kwargs.get("runtime_cfg", RuntimeCfg()))
        worker_cfg.worlds = {}
        kwargs["runtime_cfg"] = worker_cfg
        # Ray exposes only the reserved GPU to the actor. Isaac Lab should see
        # it as cuda:0 even when the driver requested another physical index.
        if str(kwargs.get("device_id", "")).startswith("cuda"):
            kwargs["device_id"] = "cuda:0"
        from roboevolve.runtime.runtime import Runtime
        self.runtime = Runtime(**kwargs)

    def create_world(self, *args: Any, **kwargs: Any) -> None:
        self.runtime.create_world(*args, **kwargs)

    def start(self, *, app_config: Mapping[str, Any] | None = None) -> None:
        self.runtime.start(app_config=app_config)

    def step(self) -> WorldState:
        return self.runtime.step()

    def reset(self, env_ids: Any = None) -> Any:
        return self.runtime.reset(env_ids)

    def render(self) -> Any:
        return self.runtime.render()

    def apply_action(self, command: Any) -> Any:
        return self.runtime.apply_action(command)

    def apply_interaction(self, interaction: Any) -> Any:
        return self.runtime.apply_interaction(interaction)

    def apply_mutation(self, mutation: Any) -> Any:
        return self.runtime.apply_mutation(mutation)

    def snapshot(self) -> ObservationPacket:
        return map_packet_values(self.runtime.snapshot(), pack_ray_value)

    def observation_frame(self) -> Any:
        return self.runtime.observation_frame()

    def read_observations(self, requests: Any) -> Any:
        return pack_ray_responses(self.runtime.read_observations(requests))

    def available_observation_keys(self, world_id: str = "world") -> tuple[str, ...]:
        return self.runtime.available_observation_keys(world_id)

    def close(self) -> None:
        # Isaac Lab's Kit launcher may exit the process inside __exit__.
        # Keep it alive until Ray reaps this dedicated actor, after the scene,
        # child renderers, plugins and services have closed and acknowledged.
        if getattr(self.runtime, "_launch_context", None) is not None and self.runtime.app_factory is None:
            self._kit_context, self.runtime._launch_context = self.runtime._launch_context, None
        if hasattr(self, "manager"):
            self.manager.close()
        else:
            self.runtime.close()

    def configure_world(self, cfg):
        cfg.device = self.runtime.device_id
        local_cfg = deepcopy(self.runtime.runtime_cfg)
        local_cfg.runtime_manager.use_ray = False
        self.manager = RuntimeManager(local_cfg, runtime_factory=lambda *_: self.runtime)
        self.runtime.action_manager.close()
        self.manager.create_runtime(self.runtime.instance_id, device_id=self.runtime.device_id)
        self.manager._configure_world(self.runtime.instance_id, cfg)
        return self.manager._world_bindings[self.runtime.instance_id]

    def configuration_snapshot(self):
        return self.manager.configuration_snapshot()

    def execute_world(self, options):
        result = self.manager.execute_world(self.runtime.instance_id, **options)
        # Native Observation facades stay in their owner process.
        return {key: value for key, value in result.items() if key != "observation"} if isinstance(result, dict) else result


RuntimeFactory = Callable[[str, str], "Runtime"]


@dataclass(frozen=True)
class SessionBinding:
    """Logical Session to Runtime binding owned by RuntimeManager."""
    session_id: str
    runtime_ids: tuple[str, ...]


@dataclass
class WorldRun:
    manager: Any = field(repr=False)
    instance_id: str

    def __getattr__(self, name):
        return getattr(self.manager, name)

    @property
    def cfg(self):
        return self.manager.world_configs[self.instance_id]

    @property
    def application(self):
        return self.manager.applications[self.instance_id]

    @property
    def plugin_manager(self):
        return self.manager.world_plugins[self.instance_id]

    @property
    def service_manager(self):
        return self.manager.world_services[self.instance_id]

    def execute(self, **options):
        return self.manager.execute_world(self.instance_id, **options)

    def load_plugins(self, paths=None, *, cfg=None):
        """Record late registration data in this World's configuration."""
        self.plugin_manager.load_modules(paths, cfg=cfg)
        self.cfg.plugins = OmegaConf.merge(self.cfg.plugins, self.plugin_manager.cfg.module_options)

    def close(self):
        self.manager.destroy_runtime(self.instance_id)


class RuntimeManager:
    """Manage Runtime lifecycles across devices.

    A local Runtime is limited by Isaac Sim's process-global Kit state. With
    ``use_ray=True``, each Runtime is placed in its own Ray actor. Native
    managers stay inside the actor; the main process exchanges
    ``WorldState``/Observation metadata and addressed Action/Interaction
    requests with it.
    ``device_capacity`` is enforced per requested device; the default reflects
    the current one-instance-per-device constraint.
    """

    def __init__(
        self,
        cfg: RuntimeCfg | None = None,
        *,
        runtime_factory: RuntimeFactory | None = None,
        device_capacity: int | None = None,
        use_ray: bool | None = None,
        ray_init_kwargs: Mapping[str, Any] | None = None,
        ray_actor_options: Mapping[str, Any] | None = None,
        observation_manager: "ObservationManager | None" = None,
        perception_manager: "PerceptionRouter | None" = None,
        action_manager: "ActionManager | None" = None,
        plugin_manager: Any | None = None,
    ) -> None:
        legacy = {name: value for name, value in dict(
            device_capacity=device_capacity, use_ray=use_ray,
            ray_init_kwargs=ray_init_kwargs, ray_actor_options=ray_actor_options).items()
            if value is not None}
        if cfg is not None and legacy:
            raise TypeError("Pass RuntimeCfg or legacy RuntimeManager configuration keywords, not both")
        # RuntimeCfg is the sole public parsing boundary.  Keep the legacy
        # keyword constructor as an adapter, but never let a raw dataclass
        # become the manager's internal configuration.
        self.cfg = (RuntimeCfg.from_config(cfg) if cfg is not None else
                     RuntimeCfg(runtime_manager=RuntimeManagerCfg(**legacy)).to_config())
        # Injected instances already have configuration. Adopt it for legacy
        # construction, or require agreement with an explicit configuration tree.
        for name, manager in (("observation_manager", observation_manager),
                              ("action_manager", action_manager),
                              ("plugin_manager", plugin_manager),
                              ("service_manager", getattr(plugin_manager, "services", None))):
            if manager is None:
                continue
            manager_cfg = getattr(manager, "cfg", None)
            if cfg is not None and config_values(manager_cfg) != config_values(self.cfg[name]):
                raise ValueError(f"Injected {name} configuration disagrees with RuntimeCfg")
            if manager_cfg is not None:
                self.cfg[name] = manager_cfg
                manager.cfg = self.cfg[name]
        options = self.cfg.runtime_manager
        device_capacity, use_ray = options.device_capacity, options.use_ray
        ray_init_kwargs, ray_actor_options = options.ray_init_kwargs, options.ray_actor_options
        if isinstance(device_capacity, bool) or not isinstance(device_capacity, int) or device_capacity < 1:
            raise ValueError("device_capacity must be an integer >= 1.")

        self.runtime_factory = runtime_factory
        self.device_capacity = device_capacity
        self.use_ray = use_ray
        self.runtimes: dict[str, Runtime | Any] = {}
        self._devices: dict[str, set[str]] = {}
        self._world_bindings: dict[str, tuple[str, int]] = {}
        self._command_clients: dict[str, Any] = {}
        self.world_configs: dict[str, DictConfig] = {}
        self.world_plugins: dict[str, PluginManager] = {}
        self.world_services: dict[str, ServiceManager] = {}
        self.applications: dict[str, Any] = {}
        self.sessions: dict[str, Any] = {}
        self.session_bindings: dict[str, SessionBinding] = {}
        self._closed = False
        self.service_manager = plugin_manager.services if plugin_manager is not None else ServiceManager(self.cfg.service_manager)
        self.plugin_manager = plugin_manager if plugin_manager is not None else PluginManager(self.cfg.plugin_manager, service_manager=self.service_manager)
        self._owns_services = plugin_manager is None
        if perception_manager is None and observation_manager is not None:
            perception_manager = observation_manager.perception_manager
        self.perception_manager = perception_manager
        self.observation_manager = observation_manager or ObservationManager(
            cfg=self.cfg.observation_manager, perception_manager=self.perception_manager
        )
        if self.observation_manager.perception_manager is not self.perception_manager:
            raise ValueError("RuntimeManager requires one shared PerceptionManager")
        self.action_manager = action_manager or ActionManager(self.cfg.action_manager)
        self._owns_managers = {
            "observation": observation_manager is None,
            "perception": perception_manager is None,
            "action": action_manager is None,
            "plugin": plugin_manager is None,
        }
        self._ray = None
        self._ray_actor_options = dict(ray_actor_options or {})
        if use_ray:
            try:
                import ray
            except ImportError as exc:
                raise RuntimeError("RuntimeManager(use_ray=True) requires ray.") from exc
            self._ray = ray
            if not ray.is_initialized():
                ray.init(**dict(ray_init_kwargs or {}))
        try:
            self.plugin_manager.load_modules(tuple(self.cfg.plugin_manager.modules))
            for instance_id, world_cfg in self.cfg.worlds.items():
                self.launch_world(world_cfg, instance_id=instance_id)
        except BaseException as original:
            try:
                self.close()
            except BaseException as cleanup:
                raise BaseExceptionGroup("RuntimeManager initialization failed", [original, cleanup]) from None
            raise

    def configuration_snapshot(self):
        """Return owned effective configs and registration events, without writing files."""
        with self.plugin_manager._registration_lock:
            runtime = deepcopy(config_values(self.cfg))
            snapshot = self.plugin_manager.configuration_snapshot()
        runtime['plugin_manager'] = snapshot['config']
        worlds, registrations = {}, {'global': snapshot['events']}
        for name, cfg in self.world_configs.items():
            values = deepcopy(config_values(cfg))
            plugins = self.world_plugins.get(name)
            if plugins is not None:
                snapshot = plugins.configuration_snapshot()
                values['plugins'] = snapshot['config']['module_options']
                registrations[name] = snapshot['events']
            worlds[name] = values
        if self.use_ray:
            for name in tuple(worlds):
                remote = self._ray.get(self.runtimes[name].configuration_snapshot.remote())
                worlds[name] = remote['worlds'][name]
                registrations[name] = remote['plugin_registrations'].get(name, [])
        return {'runtime': runtime, 'worlds': worlds, 'plugin_registrations': registrations}

    def register_session(self, session: Any, *, session_id: str | None = None,
                         runtime_ids: tuple[str, ...] = ()) -> SessionBinding:
        """Register a logical Session independently from Runtime creation."""
        sid = session_id or getattr(session, "session_id", None) or getattr(session, "id", None)
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError("Session registration requires a non-empty session_id")
        sid = sid.strip()
        if sid in self.sessions:
            raise ValueError(f"Session already exists: {sid!r}")
        binding = SessionBinding(sid, tuple(runtime_ids))
        unknown = set(binding.runtime_ids) - set(self.runtimes)
        if unknown:
            raise KeyError(f"Unknown Runtime(s) in Session binding: {sorted(unknown)}")
        self.sessions[sid] = session
        self.session_bindings[sid] = binding
        return binding

    def bind_session(self, session_id: str, runtime_ids: tuple[str, ...]) -> SessionBinding:
        """Update a Session's Runtime set without exposing Runtime objects to it."""
        if session_id not in self.sessions:
            raise KeyError(f"Unknown Session: {session_id!r}")
        ids = tuple(runtime_ids)
        unknown = set(ids) - set(self.runtimes)
        if unknown:
            raise KeyError(f"Unknown Runtime(s) in Session binding: {sorted(unknown)}")
        binding = SessionBinding(session_id, ids)
        self.session_bindings[session_id] = binding
        return binding

    def session_binding(self, session_id: str) -> SessionBinding:
        try:
            return self.session_bindings[session_id]
        except KeyError as exc:
            raise KeyError(f"Unknown Session: {session_id!r}") from exc

    def destroy_session(self, session_id: str) -> None:
        """Remove a logical Session while leaving all bound Runtimes alive."""
        session = self.sessions.pop(session_id, None)
        self.session_bindings.pop(session_id, None)
        if session is not None and hasattr(session, "close"):
            session.close()

    def create_runtime(
        self,
        instance_id: str,
        *,
        device_id: str = "cuda:0",
        runtime_kwargs: Mapping[str, Any] | None = None,
        actor_options: Mapping[str, Any] | None = None,
    ) -> Runtime | Any:
        if self._closed:
            raise RuntimeError("RuntimeManager is closed")
        if not isinstance(instance_id, str) or not instance_id.strip():
            raise ValueError("instance_id must be a non-empty string.")
        if instance_id in self.runtimes:
            raise ValueError(f"Runtime already exists: {instance_id!r}.")
        options = {**self._ray_actor_options, **(actor_options or {})}
        # A CUDA ordinal is local to its node. Ray enforces the actual GPU
        # reservation even when different nodes both request cuda:0.
        node = next((k for k in options.get("resources", {}) if k.startswith("node:")), None)
        slot = f"{node}/{device_id}" if self.use_ray and node else device_id
        devices = self._devices.setdefault(slot, set())
        if len(devices) >= self.device_capacity:
            raise RuntimeError(f"Device {device_id!r} has reached its Runtime capacity.")

        from roboevolve.runtime.runtime import Runtime
        kwargs = dict(runtime_kwargs or {})
        # Manager-owned identity cannot be shadowed by caller kwargs.
        kwargs["instance_id"] = instance_id
        kwargs["device_id"] = device_id
        if "runtime_cfg" in kwargs and kwargs["runtime_cfg"] != self.cfg:
            raise ValueError("RuntimeManager owns the RuntimeCfg binding")
        kwargs["runtime_cfg"] = self.cfg
        if self.use_ray:
            if "num_gpus" not in options:
                options["num_gpus"] = 1 if str(device_id).startswith("cuda") else 0
            actor_cls = self._ray.remote(**options)(_RayRuntimeWorker)
            runtime: Runtime | Any = actor_cls.remote(kwargs)
        else:
            kwargs.setdefault("action_manager", self.action_manager)
            runtime = (
                self.runtime_factory(instance_id, device_id)
                if self.runtime_factory is not None
                else Runtime(**kwargs)
            )
            if self.runtime_factory is not None and runtime.world is None:
                # Factories used by tests/adapters may construct Runtime
                # themselves.  Bind the manager before their World exists.
                runtime.action_manager = self.action_manager
                runtime._owns_action_manager = False
                runtime.runtime_cfg = self.cfg
        self.runtimes[instance_id] = runtime
        devices.add(instance_id)
        return runtime

    @staticmethod
    def _factory(path):
        module, separator, name = path.partition(":")
        if not separator or not name.isidentifier():
            raise ValueError("Configuration factories must use module:Class")
        return getattr(import_module(module), name)

    def launch_world(self, cfg, *, instance_id=None, configure_task=None, reuse_runtime=False):
        """Resolve a World/Task declaration, start its Runtime and build its scene."""
        if isinstance(cfg, (str, Path)):
            from roboevolve.configs import compose_config
            cfg = compose_config(cfg)
        application = cfg.get("application") if isinstance(cfg, Mapping) else cfg.application
        if application:
            schema = self._factory(application).config_type
        elif isinstance(cfg, Mapping) and "task" in cfg:
            schema = self._factory(self.cfg.runtime_manager.task_session).config_type
        else:
            schema = WorldLaunchCfg
        if is_dataclass(cfg):
            schema = type(cfg)
        resolved = schema.from_config(cfg)
        if hasattr(resolved, "task"):
            from roboevolve.configs.task_runtime import task_runtime_world
            preset = task_runtime_world(resolved.task)
            if preset:
                resolved.sim = OmegaConf.merge(resolved.sim, preset["sim"])
                resolved.decimation = preset["decimation"]
                resolved.render_on_step = preset["render_on_step"]
                resolved.persistence.every_n_steps = preset["persistence"]["every_n_steps"]
                if resolved.task.startswith("lab."):
                    resolved.launch.physics = preset["launch"]["physics"]
        name = instance_id or resolved.instance_id
        resolved.instance_id = name
        if type(resolved.scene.num_envs) is not int or resolved.scene.num_envs < 1:
            raise ValueError("scene.num_envs must be a positive integer")
        if hasattr(resolved, "episode_ids") and hasattr(resolved, "task"):
            session_type = self._factory(self.cfg.runtime_manager.task_session)
            session_type.assign_episode_ids(resolved, self.world_configs.values())
        if resolved.mode not in ("manual", "command"):
            raise ValueError("World mode must be manual or command")
        if reuse_runtime and name in self.runtimes:
            if self.use_ray:
                raise ValueError("Local persistent workers own their Runtime directly")
            runtime = self._get(name)
            if runtime.world is not None or runtime.device_id != resolved.device:
                raise ValueError("Reuse requires an unloaded Runtime on the same device")
            runtime.set_mode(resolved.mode)
        else:
            runtime = self.create_runtime(name, device_id=resolved.device,
                runtime_kwargs={"mode": resolved.mode}, actor_options=config_values(resolved.parallel))
        try:
            self.start_runtime(name, app_config=config_values(resolved.launch))
            if self.use_ray:
                if configure_task is not None:
                    raise TypeError("Ray startup hooks belong in the configured application")
                world_id, env_nums = self._ray.get(runtime.configure_world.remote(resolved))
                self._world_bindings[name] = (world_id, env_nums)
                self.world_configs[name] = resolved
                self.observation_manager.register_remote_world(world_id=world_id, env_nums=env_nums,
                    endpoint=self.observation_endpoint(name))
                self.action_manager.register_remote_world(world_id=world_id, env_nums=env_nums,
                    submitter=lambda command, iid=name: self._submit_remote_action(iid, command),
                    interaction_submitter=lambda interaction, iid=name: self._submit_remote_interaction(iid, interaction))
            else:
                self._configure_world(name, resolved, configure_task=configure_task)
        except BaseException as original:
            try:
                self.destroy_runtime(name)
            except BaseException as cleanup:
                raise BaseExceptionGroup("World launch failed", [original, cleanup]) from None
            raise
        return WorldRun(self, name)

    def _configure_world(self, instance_id, cfg, *, configure_task=None):
        self.world_configs[instance_id] = cfg
        plugin_cfg = OmegaConf.merge(self.cfg.plugin_manager, {"module_options": config_values(cfg.plugins)})
        services = (self.service_manager if self.cfg.runtime_manager.share_world_services
                    else ServiceManager(self.cfg.service_manager))
        self.world_services[instance_id] = services
        plugins = PluginManager(plugin_cfg, service_manager=services)
        self.world_plugins[instance_id] = plugins
        if cfg.application:
            application = self._factory(cfg.application)()
            self.applications[instance_id] = application
            application.build(self, instance_id, cfg, plugins=plugins, configure_task=configure_task)
        elif hasattr(cfg, "task"):
            session_type = self._factory(self.cfg.runtime_manager.task_session)
            task, session = session_type.create(
                self, instance_id, cfg, plugins=plugins, configure_task=configure_task)
            self.applications[instance_id] = session
            self.register_session(session, session_id=instance_id, runtime_ids=(instance_id,))
            self.world_configs[instance_id] = task.cfg
        else:
            from roboevolve.runtime import materialize_world_cfg
            native = materialize_world_cfg(cfg)
            self.create_world(instance_id, native, self._factory(cfg.builder)(),
                              world_id=cfg.world_id or f"{instance_id}:world")
            plugins.load_modules(tuple(cfg.plugins), cfg=cfg.plugins)
        declaration = self.world_configs[instance_id]
        world = self._get(instance_id).world
        for name in ("actor_manager", "robot_manager", "sensor_manager", "background_manager", "layout_manager"):
            manager = getattr(world, name, None)
            if manager is not None:
                declaration[name] = config_values(manager.cfg)
                manager.cfg = declaration[name]

    def execute_world(self, instance_id, **options):
        runtime = self._get(instance_id)
        if self.use_ray:
            return self._ray.get(runtime.execute_world.remote(options))
        cfg = self.world_configs[instance_id]
        application = self.applications.get(instance_id)
        if application is not None and hasattr(application, "execute"):
            if hasattr(application, "task") and hasattr(application, "session"):
                return application.execute(self, instance_id, plugins=self.world_plugins[instance_id], **options)
            return application.execute(self, instance_id, cfg,
                                       plugins=self.world_plugins[instance_id], **options)
        raise RuntimeError(f"Runtime {instance_id!r} has no registered Session")

    def destroy_runtime(self, instance_id):
        """Release one instance and its scoped plugins without closing peers."""
        runtime = self._get(instance_id)
        errors = []
        for session_id, binding in tuple(self.session_bindings.items()):
            if instance_id in binding.runtime_ids:
                remaining = tuple(item for item in binding.runtime_ids if item != instance_id)
                if session_id == instance_id and not remaining:
                    try:
                        self.destroy_session(session_id)
                    except BaseException as exc:
                        errors.append(exc)
                else:
                    self.session_bindings[session_id] = SessionBinding(session_id, remaining)
        client = self._command_clients.pop(instance_id, None)
        plugins = self.world_plugins.pop(instance_id, None)
        services = self.world_services.pop(instance_id, None)
        for resource in (client, plugins, services if services is not self.service_manager else None):
            if resource is not None:
                try:
                    resource.close()
                except BaseException as exc:
                    errors.append(exc)
        try:
            if self.use_ray:
                self._ray.get(runtime.close.remote())
            else:
                runtime.close()
        except BaseException as exc:
            errors.append(exc)
        finally:
            if self.use_ray:
                try:
                    self._ray.kill(runtime, no_restart=True)
                except BaseException as exc:
                    errors.append(exc)
        binding = self._world_bindings.pop(instance_id, None)
        if binding is not None:
            world_id, _ = binding
            for manager in (self.observation_manager, self.action_manager):
                if world_id in manager.world_ids:
                    try:
                        manager.unregister_world(world_id)
                    except BaseException as exc:
                        errors.append(exc)
        self._devices.get(self._device_of(instance_id), set()).discard(instance_id)
        self.runtimes.pop(instance_id, None)
        self.world_configs.pop(instance_id, None)
        self.applications.pop(instance_id, None)
        if errors:
            raise BaseExceptionGroup("Runtime destruction failed", errors)

    def unload_world(self, instance_id):
        """Release a local task while retaining Kit and manager-owned services."""
        if self.use_ray:
            raise ValueError("unload_world must run inside the persistent worker")
        runtime = self._get(instance_id)
        errors = []
        def cleanup(callback, *args):
            try:
                callback(*args)
            except BaseException as exc:
                errors.append(exc)
        for sid, binding in tuple(self.session_bindings.items()):
            if instance_id in binding.runtime_ids:
                cleanup(self.destroy_session, sid)
        client = self._command_clients.pop(instance_id, None)
        plugins = self.world_plugins.pop(instance_id, None)
        services = self.world_services.pop(instance_id, None)
        for resource in (client, plugins, services if services is not self.service_manager else None):
            if resource is not None:
                cleanup(resource.close)
        cleanup(runtime.unload_world)
        binding = self._world_bindings.pop(instance_id, None)
        if binding is not None:
            for manager in (self.observation_manager, self.action_manager):
                if binding[0] in manager.world_ids:
                    cleanup(manager.unregister_world, binding[0])
        self.world_configs.pop(instance_id, None)
        self.applications.pop(instance_id, None)
        if errors:
            runtime.phase = "recovery_required"
            raise BaseExceptionGroup("World unload failed", errors)

    def start_runtime(
        self,
        instance_id: str,
        *,
        app_config: Mapping[str, Any] | None = None,
    ) -> None:
        """Start the selected Runtime's Isaac application.

        RuntimeManager decides which process/actor owns the Runtime.  The
        Runtime then enters Kit inside that process.  World creation is a
        separate phase and requires this method (or an externally supplied
        running ``simulation_app``) to have completed first.
        """
        runtime = self._get(instance_id)
        if self.use_ray:
            self._ray.get(runtime.start.remote(app_config=dict(app_config or {})))
        else:
            runtime.start(app_config=app_config)

    def create_scene(self, instance_id: str, cfg: "WorldCfg", env_builder: "EnvBuilder", **kwargs: Any) -> Any:
        """Create the selected Runtime's scene after start_runtime()."""
        return self.create_world(instance_id, cfg, env_builder, **kwargs)

    def create_world(self, instance_id: str, cfg: "WorldCfg", env_builder: "EnvBuilder", **kwargs: Any) -> Any:
        runtime = self._get(instance_id)
        world_id = str(kwargs.get("world_id", f"{instance_id}:world"))
        if world_id in self.observation_manager.world_ids:
            raise ValueError(f"World {world_id!r} is already registered in RuntimeManager")
        kwargs["world_id"] = world_id
        env_nums = int(cfg.scene.num_envs)
        if self.use_ray:
            result = self._ray.get(runtime.create_world.remote(cfg, env_builder, **kwargs))
        else:
            for key, expected in (
                ("observation_manager", self.observation_manager),
                ("perception_manager", None),
            ):
                if key in kwargs and kwargs[key] is not expected:
                    raise ValueError(f"RuntimeManager owns the {key} binding")
            kwargs.setdefault("observation_manager", self.observation_manager)
            kwargs.setdefault("perception_manager", None)
            kwargs.setdefault("manage_observation", False)
            result = runtime.create_world(cfg, env_builder, **kwargs)
        self._world_bindings[instance_id] = (world_id, env_nums)
        if self.use_ray:
            self.observation_manager.register_remote_world(
                world_id=world_id,
                env_nums=env_nums,
                endpoint=self.observation_endpoint(instance_id),
            )
            self.action_manager.register_remote_world(
                world_id=world_id,
                env_nums=env_nums,
                submitter=lambda command, iid=instance_id: self._submit_remote_action(iid, command),
                interaction_submitter=lambda interaction, iid=instance_id: self._submit_remote_interaction(iid, interaction),
            )
        elif world_id not in self.observation_manager.world_ids:
            # Keep adapter/runtime factories compatible with the central
            # ownership contract even when they do not construct BaseScene.
            world = runtime.world
            self.observation_manager.register_world(
                world_id=world_id,
                world=world,
                components=world.scene,
                env_nums=env_nums,
            )
        return result

    def open_commands(self, instance_id, *, observation_keys, on_frame=None, allowed_interactions=None,
                      on_draw_frames=None, on_state=None, on_idle=None, lazy_observations=False):
        """Open a local command channel and return its initial Observation."""
        if self.use_ray:
            raise NotImplementedError("Command channels currently require a local Runtime")
        runtime = self._get(instance_id)
        world = runtime._require_world()
        published_revision = None

        def publish(command):
            nonlocal published_revision
            if world.revision != published_revision:
                states = {instance_id: world.state}
                self._publish_states(states)
                published_revision = world.revision
            if on_state is not None:
                on_state(command)

        client = runtime.open_commands(
            observation_keys=observation_keys, allowed_interactions=allowed_interactions,
            on_frame=on_frame, on_state=publish, on_draw_frames=on_draw_frames, on_idle=on_idle,
            **({"lazy_observations": True} if lazy_observations else {}))
        self._command_clients[instance_id] = client
        return client.observation

    def submit(self, command, *, instance_id):
        """Submit one Action/Interaction and return the resulting Observation."""
        return self._command_clients[instance_id].submit(command)

    def serve_commands(self, instance_id):
        """Run native command consumption on its owner thread; no Session is accepted."""
        self._get(instance_id).serve_commands()

    def close_commands(self, instance_id):
        """Signal end of input; the producer owns its own lifecycle and result."""
        self._command_clients[instance_id].close()

    def step(self, instance_ids: list[str] | None = None) -> dict[str, "WorldState"]:
        selected = self._select(instance_ids)
        if self.use_ray:
            refs = {instance_id: self._get(instance_id).step.remote() for instance_id in selected}
            values = self._ray.get(list(refs.values()))
            result = dict(zip(refs, values))
        else:
            result = {instance_id: self._get(instance_id).step() for instance_id in selected}
        self._publish_states(result)
        return result

    def reset(self, env_ids: Any = None, instance_ids: list[str] | None = None) -> dict[str, Any]:
        selected = self._select(instance_ids)
        if self.use_ray:
            refs = {instance_id: self._get(instance_id).reset.remote(env_ids) for instance_id in selected}
            result = dict(zip(refs, self._ray.get(list(refs.values()))))
        else:
            result = {instance_id: self._get(instance_id).reset(env_ids) for instance_id in selected}
        state_type = self._world_state_type()
        states = {
            instance_id: value
            for instance_id, value in result.items()
            if state_type is not None and isinstance(value, state_type)
        }
        if states:
            self._publish_states(states)
        return result

    def render(self, instance_ids: list[str] | None = None) -> dict[str, Any]:
        selected = self._select(instance_ids)
        if self.use_ray:
            refs = {instance_id: self._get(instance_id).render.remote() for instance_id in selected}
            result = dict(zip(refs, self._ray.get(list(refs.values()))))
        else:
            result = {instance_id: self._get(instance_id).render() for instance_id in selected}
        state_type = self._world_state_type()
        states = {
            instance_id: value
            for instance_id, value in result.items()
            if state_type is not None and isinstance(value, state_type)
        }
        if states:
            self._publish_states(states)
        return result

    def sync_observations(self, instance_ids: list[str] | None = None) -> dict[str, ObservationPacket]:
        """Fetch one atomic full snapshot per Runtime.

        Real-time consumers should bind an ObservationManager and use its lazy
        ``read``/``read_many`` path; this method remains the explicit recorder
        and checkpoint interface.
        """
        selected = self._select(instance_ids)
        if self.use_ray:
            refs = {instance_id: self._get(instance_id).snapshot.remote() for instance_id in selected}
            packets = self._ray.get(list(refs.values()))
            return {iid: map_packet_values(packet, unpack_ray_value)
                    for iid, packet in zip(refs, packets, strict=True)}
        return {instance_id: self._get(instance_id).snapshot() for instance_id in selected}

    def read_observations(
        self, requests: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Serve one lazy request batch per Runtime owner.

        ``requests`` is keyed by instance id.  Each value is a sequence of
        :class:`ObservationRequest` objects and is sent in one Ray call.
        """
        selected = list(requests)
        for instance_id in selected:
            self._get(instance_id)
        if self.use_ray:
            refs = {
                instance_id: self._get(instance_id).read_observations.remote(tuple(batch))
                for instance_id, batch in requests.items()
            }
            batches = self._ray.get(list(refs.values()))
            return {iid: unpack_ray_responses(batch) for iid, batch in zip(refs, batches, strict=True)}
        return {
            instance_id: self._get(instance_id).read_observations(tuple(batch))
            for instance_id, batch in requests.items()
        }

    def observation_endpoint(self, instance_id: str) -> Any:
        """Return a local or Ray endpoint for ObservationManager binding."""
        runtime = self._get(instance_id)
        return (RayObservationEndpoint(runtime, ray_module=self._ray)
                if self.use_ray else RuntimeObservationEndpoint(runtime))

    def bind_observation_manager(self, manager: Any, *, instance_ids: list[str] | None = None) -> None:
        """Validate the single central ObservationManager binding.

        Older callers could attach an arbitrary list of managers.  A
        RuntimeManager now owns one aggregation manager; remote endpoints are
        registered into that manager instead.
        """
        if manager is not self.observation_manager:
            raise ValueError("RuntimeManager has one global ObservationManager")
        selected = self._select(instance_ids)
        for instance_id in selected:
            try:
                world_id, env_nums = self._world_bindings[instance_id]
            except KeyError as exc:
                raise RuntimeError(
                    f"Runtime {instance_id!r} has no created World; create_world must run first."
                ) from exc
            endpoint = self.observation_endpoint(instance_id)
            runtime = self._get(instance_id)
            if (not self.use_ray and runtime.world.observation_manager is manager):
                # The manager already owns the local native sources; binding an
                # endpoint here would add an unnecessary wrapper call.
                continue
            if world_id in manager.world_ids:
                manager.bind_endpoint(world_id=world_id, endpoint=endpoint)
            else:
                manager.register_remote_world(world_id=world_id, env_nums=env_nums, endpoint=endpoint)

    def _publish_states(self, states: Mapping[str, WorldState]) -> None:
        for instance_id, state in states.items():
            binding = self._world_bindings.get(instance_id)
            if binding is None:
                continue
            world_id, _ = binding
            runtime = self._get(instance_id)
            frame = None
            try:
                # Wire revisions already use the synchronized physics step.
                if not self.use_ray:
                    frame = runtime.observation_frame()
            except (AttributeError, RuntimeError):
                # Minimal runtime fakes may only expose WorldState.  The
                # state revision remains a valid fallback for the manager.
                pass
            self.observation_manager.update_world(world_id=world_id, state=state, frame=frame)

    def _submit_remote_action(self, instance_id: str, command: Any) -> Any:
        runtime = self._get(instance_id)
        if self.use_ray:
            return self._ray.get(runtime.apply_action.remote(command))
        return runtime.apply_action(command)

    def _submit_remote_interaction(self, instance_id: str, interaction: Any) -> Any:
        runtime = self._get(instance_id)
        if self.use_ray:
            return self._ray.get(runtime.apply_interaction.remote(interaction))
        return runtime.apply_interaction(interaction)

    def apply_action(self, command: Any, *, instance_ids: list[str] | None = None) -> dict[str, Any]:
        world = getattr(command, "world", None)
        if isinstance(world, str):
            selected = [instance_id for instance_id, binding in self._world_bindings.items() if binding[0] == world]
            if len(selected) != 1:
                raise KeyError(f"Unknown or ambiguous World {world!r}")
        else:
            selected = self._select(instance_ids)
        if self.use_ray:
            refs = {instance_id: self._get(instance_id).apply_action.remote(command) for instance_id in selected}
            return dict(zip(refs, self._ray.get(list(refs.values()))))
        return {instance_id: self._get(instance_id).apply_action(command) for instance_id in selected}

    def apply_interaction(self, interaction: Any, *, instance_ids: list[str] | None = None) -> dict[str, Any]:
        selected = self._select(instance_ids)
        if self.use_ray:
            refs = {instance_id: self._get(instance_id).apply_interaction.remote(interaction) for instance_id in selected}
            return dict(zip(refs, self._ray.get(list(refs.values()))))
        return {instance_id: self._get(instance_id).apply_interaction(interaction) for instance_id in selected}

    def apply_mutation(self, mutation: Any, *, instance_ids: list[str] | None = None) -> dict[str, Any]:
        selected = self._select(instance_ids)
        if self.use_ray:
            refs = {instance_id: self._get(instance_id).apply_mutation.remote(mutation) for instance_id in selected}
            return dict(zip(refs, self._ray.get(list(refs.values()))))
        return {instance_id: self._get(instance_id).apply_mutation(mutation) for instance_id in selected}

    def close(self) -> None:
        if self._closed:
            return
        errors = []
        for session_id in tuple(self.sessions):
            try:
                self.destroy_session(session_id)
            except BaseException as exc:
                errors.append(exc)
        # Flush stateful tools and stop their services while native handles
        # still exist. Individual destruction keeps shared services alive.
        for instance_id, plugins in tuple(self.world_plugins.items()):
            try:
                plugins.close()
            except BaseException as exc:
                errors.append(exc)
            self.world_plugins.pop(instance_id, None)
        for instance_id, services in tuple(self.world_services.items()):
            try:
                services.close()
            except BaseException as exc:
                errors.append(exc)
            self.world_services.pop(instance_id, None)
        for owned, resource in ((self._owns_managers["plugin"], self.plugin_manager),
                                (self._owns_services, self.service_manager)):
            if owned:
                try:
                    resource.close()
                except BaseException as exc:
                    errors.append(exc)
        for instance_id in tuple(self.runtimes):
            try:
                self.destroy_runtime(instance_id)
            except BaseException as exc:
                errors.append(exc)
        for owned, resource in (
            (self._owns_managers["observation"], self.observation_manager),
            (self._owns_managers["action"], self.action_manager),
        ):
            if owned:
                try:
                    resource.close()
                except BaseException as exc:
                    errors.append(exc)
        self._closed = True
        if errors:
            raise BaseExceptionGroup("RuntimeManager close failed", errors)

    def _select(self, instance_ids: list[str] | None) -> list[str]:
        selected = list(self.runtimes) if instance_ids is None else list(instance_ids)
        for instance_id in selected:
            self._get(instance_id)
        return selected

    def _get(self, instance_id: str) -> Runtime | Any:
        try:
            return self.runtimes[instance_id]
        except KeyError as exc:
            raise KeyError(f"Unknown Runtime: {instance_id!r}") from exc

    def _device_of(self, instance_id: str) -> str:
        for device_id, instance_ids in self._devices.items():
            if instance_id in instance_ids:
                return device_id
        return ""

    @staticmethod
    def _world_state_type() -> type[Any] | None:
        # ``WorldState`` is loaded by Runtime after Kit startup.  Resolve it
        # from that module at the point where a returned value is inspected
        # instead of importing ``base_world`` in the control process.
        from roboevolve.runtime import runtime as runtime_module

        state_type = runtime_module.WorldState
        if state_type is None:
            # Deserializing a Ray result loads the state module, but the
            # driver does not start Kit or populate Runtime's native aliases.
            import sys
            state_type = getattr(sys.modules.get("roboevolve.scene.scene"), "WorldState", None)
        return state_type if isinstance(state_type, type) else None


__all__ = ["RuntimeCfg", "RuntimeManagerCfg", "WorldRun", "SessionBinding", "RuntimeManager", "WorldRegistry", "WorldRegistration", "WorldSelection", "WorldBatchResult", "WorldView"]
