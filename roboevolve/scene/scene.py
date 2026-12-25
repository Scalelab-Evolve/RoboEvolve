"""World orchestration for the Evolve runtime.

``BaseScene`` owns one logical World timeline.  Isaac Sim / Isaac Lab details
are borrowed by ``EngineContext`` from Isaac Lab's ``SimulationContext`` and
``InteractiveScene``. Scene owns orchestration and the engine owns backend
decimation and reset/forward dispatch.

Actor/Robot/Sensor Managers are created and owned by this World inside the
Runtime process. BaseScene owns the render/capture loop; ObservationManager
receives the resulting frame and CheckManager consumes only restricted
Observations. PerceptionManager is owned by ObservationManager.
"""

from __future__ import annotations

from roboevolve.runtime.runtime.runtime_manager import RuntimeCfg

from collections import deque
from copy import deepcopy
from dataclasses import MISSING, dataclass, field, replace
from math import isfinite
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from isaaclab.sim.spawners.shapes.shapes import spawn_geom_from_prim_type
from isaaclab.sim.spawners.shapes.shapes_cfg import ShapeCfg
from isaaclab.sim.utils import clone
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, ArticulationCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, SensorBaseCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils import configclass, validate
from isaaclab.visualizers import VisualizerCfg

from roboevolve.engine import EngineContext
from roboevolve.interface.action import ActionCommand
from roboevolve.interface.action_manager import ActionManager
from roboevolve.scene.actor.actor_manager import ActorManager, ActorManagerCfg
from roboevolve.scene.actor.actors.prim import PrimActorCfg
from roboevolve.scene.actor.actors.base_actor import BaseActorCfg
from roboevolve.scene.actor.actors.rigid_body import RigidBodyCfg
from roboevolve.scene.actor.actors.articulation import ArticulationCfg as ArticulationActorCfg
from roboevolve.observation.observation_manager import ObservationManager
from roboevolve.scene.layout import ResourceKind, ResourceManager, ResourceManagerCfg
from roboevolve.scene.background import BackgroundManager, BackgroundManagerCfg
from roboevolve.scene.layout.utils.spawner import bind_resource_spawner
from roboevolve.scene.robot.robot_manager import RobotManager, RobotManagerCfg
from roboevolve.scene.robot.base_robot import BaseRobot, BaseRobotCfg
from roboevolve.scene.sensor.sensor_manager import SensorManager, SensorManagerCfg
from roboevolve.scene.sensor.sensors.base_sensor import SensorCfg
from roboevolve.utils.indexing import as_tensor, select_env_ids
from roboevolve.utils.pose import Pose


@clone
def spawn_ground_plane(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Create a static Z-up analytic floor using the common USD shape spawner."""
    attributes = {"axis": "Z", "width": 100.0, "length": 100.0}
    return spawn_geom_from_prim_type(
        prim_path, cfg, "Plane", attributes, translation, orientation
    )


@configclass
class AnalyticGroundCfg(ShapeCfg):
    """World ground with an infinite collision surface at local Z = 0."""

    func: Callable = spawn_ground_plane


@configclass
class EvolveSceneCfg(InteractiveSceneCfg):
    """Default scene assets shared by Evolve worlds.

    The ground is authored as a local primitive so headless collection does
    not depend on a Nucleus download of Isaac Lab's checker-grid USD.  The
    light is deliberately explicit because an imported robot USD does not
    carry a scene light.
    """

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        collision_group=-1,
        spawn=sim_utils.CuboidCfg(size=(100.0, 100.0, 0.05),
                                  collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                                  visible=False),
        # Static collider; place its top surface at the world floor z=0.
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.025)),
    )
    dome_light = AssetBaseCfg(
        prim_path="/World/EvolveDomeLight",
        spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.8, 0.8, 0.8)),
    )


@configclass
class NativeWorldCfg(ManagerBasedEnvCfg):
    """Evolve configuration extending Isaac Lab's ManagerBasedEnvCfg."""

    class_type: type | str = "roboevolve.scene.scene:BaseScene"
    seed: int | None = None
    ui_window_class_type: type | str | None = None
    scene: InteractiveSceneCfg = field(default_factory=lambda: EvolveSceneCfg(num_envs=1, env_spacing=2.0))
    observations: object = None
    actions: object = None
    background: str | Path | dict | None = None
    render: dict[str, Any] = field(default_factory=lambda: {"backend": "ovrtx"})
    render_on_step: bool = True
    actor_manager: ActorManagerCfg = field(default_factory=ActorManagerCfg)
    robot_manager: RobotManagerCfg = field(default_factory=RobotManagerCfg)
    sensor_manager: SensorManagerCfg = field(default_factory=SensorManagerCfg)
    background_manager: BackgroundManagerCfg = field(default_factory=BackgroundManagerCfg)
    layout_manager: ResourceManagerCfg = field(default_factory=ResourceManagerCfg)

    def __post_init__(self) -> None:
        # These defaults are only hints for the selected visualizer.  The
        # CLI still decides whether Kit is opened; headless runs ignore them.
        if self.sim.default_visualizer_cfg is None:
            self.sim.default_visualizer_cfg = VisualizerCfg(
                eye=(4.0, -4.0, 2.8),
                lookat=(0.0, 0.0, 0.6),
                background_color=(0.08, 0.10, 0.14),
            )


# Compatibility for low-level callers importing directly from the native module.
# Public roboevolve.scene/runtime.WorldCfg is the pre-startup declaration.
WorldCfg = NativeWorldCfg


def materialize_world_cfg(source):
    """Convert resolved startup data to SDK objects on the native owner thread."""
    from roboevolve.configs import decode_isaaclab_cfg
    from roboevolve.utils.config import config_values, config_node
    from omegaconf import OmegaConf
    values = config_values(source)
    cfg = NativeWorldCfg(seed=values.get("seed"))
    for name in ("scene", "sim"):
        if values.get(name):
            setattr(cfg, name, decode_isaaclab_cfg(values[name], template=getattr(cfg, name)))
    cfg.decimation = values["decimation"] if values.get("decimation") is not None else 1
    cfg.render = deepcopy(values.get("render") or {"backend": "ovrtx"})
    cfg.render_on_step = values.get("render_on_step", True)
    cfg.background = values.get("background")
    for name, schema in (("actor_manager", ActorManagerCfg), ("robot_manager", RobotManagerCfg),
                         ("sensor_manager", SensorManagerCfg), ("background_manager", BackgroundManagerCfg),
                         ("layout_manager", ResourceManagerCfg)):
        # SDK configclass serialization traverses __dict__; DictConfig contains
        # parent links. Keep the SDK boundary as plain schema objects.
        setattr(cfg, name, OmegaConf.to_object(config_node(schema, values.get(name))))
    return cfg



@dataclass(frozen=True)
class WorldState:
    """The only state object returned by :meth:`BaseScene.step`."""

    world_id: str
    physics_step_count: int
    simulation_time: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WorldFrame:
    """One post-render, batched payload sent to cross-process managers."""

    world_id: str
    physics_step_count: int
    simulation_time: float
    topology_generation: int
    actor: Any = None
    robot: Any = None
    sensor: Any = None
    revision: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)


IsaacLabSceneCfgFactory = Callable[[WorldCfg, "EnvBuilder"], InteractiveSceneCfg]
PrimConfigurator = Callable[[Any, Any], None]


class EnvBuilder:
    """Create typed component cfgs and register them with local managers.

    The builder owns no duplicate declaration graph. Each create_* call creates
    one concrete cfg, registers it with the corresponding manager, and returns
    that same cfg for optional task-level customization.
    """

    def __init__(self, architecture: Callable[[], None] | None = None, *, actor_resolver=None, robot_resolver=None, pose_resolver=None) -> None:
        self._actor_cfgs: list[Any] = []
        self._robot_cfgs: list[Any] = []
        self._sensor_cfgs: list[Any] = []
        self._names: set[str] = set()
        self._sealed = False
        self._built = False
        self._architecture = architecture
        self.scene_layout = None
        self._actor_resolver = actor_resolver
        self._robot_resolver = robot_resolver
        self._pose_resolver = pose_resolver
        self._materializing = False
        self._editing = False
        self._layout_manager = None
        self.on_world_created = None
        self.on_resample = None
        self.world = None

    def set_architecture(self, architecture: Callable[[], None] | None) -> None:
        """Attach the owner callback used to declare the prototype scene.

        ``EnvBuilder`` is deliberately a component of an application task.
        Keeping the callback here lets the runtime consume the builder without
        making the task inherit the native builder implementation.
        """
        if self._sealed:
            raise RuntimeError("EnvBuilder is sealed after World initialization.")
        if architecture is not None and not callable(architecture):
            raise TypeError("architecture must be callable or None")
        self._architecture = architecture

    @property
    def actor_cfgs(self) -> tuple[Any, ...]:
        return tuple(self._actor_cfgs)

    @property
    def robot_cfgs(self) -> tuple[Any, ...]:
        return tuple(self._robot_cfgs)

    @property
    def sensor_cfgs(self) -> tuple[Any, ...]:
        return tuple(self._sensor_cfgs)

    @property
    def cfgs(self) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
        return self.actor_cfgs, self.robot_cfgs, self.sensor_cfgs

    def architecture(self) -> None:
        """Create component cfgs in Actor -> Robot -> Sensor dependency order."""

    def build(
        self, actor_manager: ActorManager, robot_manager: RobotManager, sensor_manager: SensorManager
    ) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
        if self._sealed:
            return self.cfgs
        if not self._built:
            self._layout_manager = actor_manager.world.layout_manager
            from roboevolve.scene.layout.view import BuildView
            self.scene_layout = BuildView(self._layout_manager, actor_manager.world.cfg.scene.num_envs,
                                          seed=actor_manager.world.cfg.seed)
            for kind, configs in (("actor", self._actor_cfgs), ("robot", self._robot_cfgs)):
                for cfg in configs:
                    if kind != 'actor' or cfg.actor_type != 'fluid':
                        self.scene_layout.add_native(kind, cfg)
            callback = self._architecture
            (callback if callback is not None else self.architecture)()
            if self.on_resample is not None:
                self.on_resample(self.scene_layout)
            self._resolve_scene_layout(actor_manager.world.cfg)
            for cfg in self._actor_cfgs:
                actor_manager.create(cfg)
            for cfg in self._robot_cfgs:
                robot_manager.create(cfg)
            for cfg in self._sensor_cfgs:
                sensor_manager.create(cfg)

        self._built = True
        self._sealed = True
        return self.cfgs

    def seal(self) -> None:
        self._sealed = True

    def _name(self, name: str) -> str:
        if self._sealed:
            raise RuntimeError("EnvBuilder is sealed after World initialization.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Component name must be a non-empty string.")
        name = name.strip()
        if name in self._names:
            raise ValueError(f"Duplicate component name: {name!r}.")
        self._names.add(name)
        return name

    @staticmethod
    def _asset_native(kind: Any, name: str, reference: Any, parameters: Mapping[str, Any]) -> Any:
        if kind == 'fluid':
            return None
        if isinstance(reference, AssetBaseCfg):
            return deepcopy(reference)
        if not isinstance(reference, (str, Path)):
            raise TypeError(f"{name!r} requires an Isaac Lab AssetBaseCfg or USD path.")
        cfg_types = {"prim": AssetBaseCfg, "cloth": AssetBaseCfg, "static": AssetBaseCfg, "rigid": RigidObjectCfg, "articulation": ArticulationCfg,
                     "aloha": ArticulationCfg, "aloha-agilex": ArticulationCfg, "arx5": ArticulationCfg}
        key = str(kind).strip().lower().replace("_", "-")
        cfg_type = cfg_types.get(key)
        if isinstance(kind, type) and issubclass(kind, AssetBaseCfg):
            cfg_type = kind
        if cfg_type is None:
            raise TypeError(f"Unknown asset cfg kind: {kind!r}.")
        native = cfg_type(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=UsdFileCfg(usd_path=str(reference)))
        if isinstance(native, ArticulationCfg):
            actuators = parameters.get("actuators")
            if actuators is None and key == "articulation":
                from isaaclab.actuators import ImplicitActuatorCfg
                drives = parameters.get("joint_drives", {"passive": {
                    "joint_names_expr": [".*"], "stiffness": 0., "damping": 0.}})
                actuators = {group: ImplicitActuatorCfg(**dict(values)) for group, values in drives.items()}
            if actuators is not None:
                if not isinstance(actuators, Mapping) or not actuators:
                    raise TypeError("Robot actuators must be a non-empty mapping.")
                native.actuators = deepcopy(dict(actuators))
            root_path = parameters.get("articulation_root_prim_path")
            if root_path is not None:
                if not isinstance(root_path, str) or not root_path.startswith("/"):
                    raise ValueError("articulation_root_prim_path must start with '/'.")
                native.articulation_root_prim_path = root_path
            if "fix_root_link" in parameters:
                native.spawn.fix_root_link = bool(parameters["fix_root_link"])
            if "joint_positions" in parameters:
                native.init_state.joint_pos = dict(parameters["joint_positions"])
        return native

    @staticmethod
    def _relative_sensor_cfg(name: str, parent: str | None, value: Any) -> SensorCfg:
        if isinstance(value, SensorCfg):
            return replace(deepcopy(value), name=name, parent=parent or value.parent)
        if not isinstance(value, SensorBaseCfg):
            raise TypeError(f"Sensor {name!r} must be a SensorCfg or SensorBaseCfg.")
        native = deepcopy(value)
        expression = str(native.prim_path or "").strip()
        if expression.startswith("{ENV_REGEX_NS}"):
            expression = expression[len("{ENV_REGEX_NS}"):]
        expression = expression.lstrip("/") or name
        if expression.startswith("World/"):
            raise ValueError("Sensor prim_path must be relative when parent is specified.")
        return SensorCfg(name=name, update_period=float(native.update_period),
                         requires_render=True, native_cfg=native, parent=parent, prim_path=expression)

    def _register_actor(self, cfg: Any) -> Any:
        if self.scene_layout is not None and not self._materializing and cfg.actor_type != 'fluid':
            if self._pose_resolver is not None:
                cfg.pose = self._pose_resolver(self.scene_layout.observation(), cfg.pose)
            self.scene_layout.add_native("actor", cfg)
        self._actor_cfgs.append(cfg)
        return cfg

    def _register_robot(self, cfg: Any, *, declared=False) -> Any:
        if self.scene_layout is not None and not declared:
            self.scene_layout.add_native("robot", cfg)
        self._robot_cfgs.append(cfg)
        for sensor_name, sensor_cfg in cfg.sensors.items():
            sensor = self._relative_sensor_cfg(sensor_name, cfg.name, sensor_cfg)
            self._sensor_cfgs.append(sensor)
        return cfg

    def _register_sensor(self, cfg: SensorCfg) -> SensorCfg:
        self._name(cfg.scene_name)
        self._sensor_cfgs.append(cfg)
        return cfg

    def wrap_sensor(self, name: str, wrapper: Any) -> SensorCfg:
        """Attach a wrapper to a declared sensor before native Scene creation."""
        if self._sealed:
            raise RuntimeError("EnvBuilder is sealed after World initialization.")
        for index, cfg in enumerate(self._sensor_cfgs):
            if cfg.name == name:
                if cfg.wrapper is not None:
                    raise ValueError(f"Sensor {name!r} already has a wrapper")
                wrapped = replace(cfg, wrapper=wrapper)
                self._sensor_cfgs[index] = wrapped
                return wrapped
        raise KeyError(f"Unknown declared sensor: {name!r}")

    def declare_actor(self, *, name: str, actor_type: str, res_path: Any, pose: Any = None,
                      **options: Any):
        if self._sealed or self.scene_layout is None:
            raise RuntimeError("Resource declarations belong inside architecture()")
        if self._actor_resolver is None:
            raise RuntimeError("Inject an actor declaration resolver when constructing EnvBuilder")
        if actor_type == 'cloth':
            actor_type = 'flexible'
            options['physics'] = 'cloth'
        command = self._actor_resolver(self.scene_layout.observation(), self._layout_manager,
            name=name, actor_type=actor_type, res_path=res_path, pose=pose, **options)
        self.scene_layout.execute(command)
        return self.scene_layout.actor(name)

    @property
    def resources(self):
        if self._layout_manager is None:
            raise RuntimeError("Resources are available during scene construction")
        return self._layout_manager

    def configure_actor(self, name, **options):
        self.scene_layout.configure_actor(name, **options)

    def declare_robot(self, *, name: str, res_path: Any, **options: Any):
        if self._layout_manager is None:
            raise RuntimeError("Resource declarations belong inside architecture().")
        if self.scene_layout is None:
            # Runtime materialization consumes an already resolved declaration.
            module = self.resources.load_robot(res_path)
            return self.create_robot(module.make_robot_cfg(name=name, **options))
        if self._robot_resolver is None:
            raise RuntimeError("Inject a robot declaration resolver when constructing EnvBuilder")
        command = self._robot_resolver(self.scene_layout.observation(), self.resources,
                                      name=name, res_path=res_path, **options)
        self.scene_layout.execute(command)
        self._name(name)
        return self._register_robot(self.scene_layout.robot(name), declared=True)

    def _resolve_scene_layout(self, world_cfg):
        declarations = self.scene_layout.freeze()
        # PlaceScene can replace the robot pose after architecture() registered
        # the config. Spawn the prototype at the sampled first root too. CPU
        # PhysX can restore the authored articulation root on its first step.
        for index, cfg in enumerate(self._robot_cfgs):
            poses = self.scene_layout.robot_placements.get(cfg.name)
            if poses is not None:
                self._robot_cfgs[index] = replace(cfg, pose=poses)
        entries = {item.name: tuple(self.resources.load_actor(item.actor_type, path)
                                   for path in item.res_path) for item in declarations}
        poses = {item.name: item.pose for item in declarations}
        self.materialize_actors(entries, poses, declarations=declarations)

    def materialize_actors(self, entries, poses, *, declarations):
        self._materializing = True
        try:
            for declaration in declarations:
                batch = entries[declaration.name]
                if declaration.actor_type == 'prim':
                    unknown = set(declaration.options) - {'frame', 'scale', 'configure_prim'}
                    if unknown:
                        raise ValueError(f'Prim actor does not support options: {sorted(unknown)}')
                metadata = dict(batch[0].metadata) if declaration.actor_type == "prim" else self.resources.read_metadata(batch[0].resource.usd_path)
                if metadata.get("physics") == "articulation" and len({entry.resource.usd_path for entry in batch}) != 1 and not self._editing:
                    from roboevolve.scene.layout.utils.actor_editing import _validate_articulation_resources
                    _validate_articulation_resources(declaration.name, batch, range(len(batch)),
                                                     resources=self._layout_manager, check_point_counts=False)
                options = {"frame": "env", "scale": metadata.get("scale", (1., 1., 1.)),
                           "source_prim_path": batch[0].resource.source_prim_path,
                           **dict(metadata.get("articulation", {})), **declaration.options}
                cfg = self.create_actor(declaration.name, actor_type=declaration.options.get("physics", metadata.get("physics", "rigid")),
                    ref_or_path=batch[0].resource.usd_path, pose=poses[declaration.name], **options)
                cfg.resource_type = declaration.actor_type
                cfg.resource_paths = tuple(entry.resource.usd_path for entry in batch)
                cfg.native_cfg.spawn.scale = tuple(cfg.scale)
                cfg.asset_path = self._layout_manager.prepare_actor(batch[0]).resource.usd_path
                cfg.native_cfg.spawn.usd_path = str(cfg.asset_path)

        finally:
            self._materializing = False

    def create_actor(self, actor_or_name: Any, actor_type: Any = None, ref_or_path: Any = None, pose: Any = None, **parameters: Any) -> Any:
        if isinstance(actor_or_name, BaseActorCfg):
            if actor_type is not None or ref_or_path is not None or pose is not None or parameters:
                raise TypeError("A prebuilt actor cfg cannot be combined with declaration arguments.")
            cfg = deepcopy(actor_or_name)
            self._name(cfg.name)
            return self._register_actor(cfg)
        if "res_path" in parameters or "random_actor" in parameters or "random_pose" in parameters:
            return self.declare_actor(name=actor_or_name, actor_type=actor_type or parameters.pop("type", "rigid"),
                res_path=parameters.pop("res_path", ref_or_path), pose=pose, **parameters)
        name = self._name(actor_or_name)
        kind = actor_type if actor_type is not None else parameters.pop("type", None)
        if kind is None:
            raise TypeError("create_actor requires actor_type.")
        reference = ref_or_path if ref_or_path is not None else parameters.pop("ref", parameters.pop("path", None))
        metadata = dict(parameters.pop("metadata", {}) or {})
        metadata.update(parameters)
        cfg_type = RigidBodyCfg if str(kind).lower() in {"rigid", "static", "rigid_body", "kinematic"} else BaseActorCfg
        if str(kind).lower() == 'prim':
            cfg_type = PrimActorCfg
            unknown = set(metadata) - {'frame', 'scale', 'configure_prim', 'source_prim_path'}
            if unknown:
                raise ValueError(f'Prim actor does not support options: {sorted(unknown)}')
        if str(kind).lower() == 'fluid':
            from roboevolve.scene.actor.actors.fluid import FluidCfg
            cfg_type = FluidCfg
        if str(kind).lower() == 'cloth':
            from roboevolve.scene.actor.actors.cloth import ClothCfg, configure_cloth
            cfg_type = ClothCfg
            metadata['configure_prim'] = configure_cloth
        if str(kind).lower() == "articulation":
            cfg_type = ArticulationActorCfg
            if "mass" in metadata:
                from functools import partial
                from roboevolve.scene.actor.actors.articulation import configure_articulation_prim
                metadata["configure_prim"] = partial(configure_articulation_prim,
                    mass=float(metadata["mass"]), callback=metadata.get("configure_prim"))
        values = {"name": name, "prim_path": f"{{ENV_REGEX_NS}}/{name}", "actor_type": kind,
                  "ref_or_path": reference,
                  "native_cfg": deepcopy(reference) if isinstance(reference, AssetBaseCfg) else self._asset_native(kind, name, reference, metadata),
                  "pose": pose, "asset_path": Path(reference) if isinstance(reference, (str, Path)) else None,
                  "metadata": metadata}
        allowed = cfg_type.__dataclass_fields__
        values.update({key: value for key, value in metadata.items() if key in allowed})
        return self._register_actor(cfg_type(**values))

    def create_robot(self, robot_or_name: Any, robot_type: Any = None, ref_or_path: Any = None, pose: Any = None, **parameters: Any) -> Any:
        if isinstance(robot_or_name, BaseRobotCfg):
            if robot_type is not None or ref_or_path is not None or pose is not None or parameters:
                raise TypeError("A prebuilt robot cfg cannot be combined with declaration arguments.")
            cfg = robot_or_name
            self._name(cfg.name)
            return self._register_robot(cfg)
        name = self._name(robot_or_name)
        embodiment = parameters.pop("embodiment_cfg", parameters.pop("embodiment_config", None))
        kind = robot_type
        if embodiment is not None:
            base_cfg = embodiment.robot
            kind = kind if kind is not None else embodiment.robot_type
            robot_cls = embodiment.robot_type
            sensors = {sensor_name: self._relative_sensor_cfg(sensor_name, name, sensor_cfg)
                       for sensor_name, sensor_cfg in embodiment.sensors.items()}
        else:
            base_cfg = None
            sensors = {}
        reference = ref_or_path if ref_or_path is not None else parameters.pop("ref", parameters.pop("path", None))
        metadata = dict(parameters.pop("metadata", {}) or {})
        metadata.update(parameters)
        native_kind = "articulation" if isinstance(kind, type) and issubclass(kind, BaseRobot) else kind
        if base_cfg is not None:
            cfg = replace(base_cfg, name=name, robot_type=robot_cls, ref_or_path=reference,
                          asset_path=Path(reference) if isinstance(reference, (str, Path)) else base_cfg.asset_path,
                          prim_path=f"{{ENV_REGEX_NS}}/{name}", pose=pose,
                          native_cfg=(deepcopy(reference) if isinstance(reference, AssetBaseCfg)
                                      else self._asset_native(native_kind, name, reference, metadata)),
                          sensor_cfgs={sensor_name: sensor.native_cfg for sensor_name, sensor in sensors.items()},
                          metadata=metadata)
        else:
            names = tuple(parameters.pop("joint_names", parameters.pop("control_joint_names", ())))
            if not names:
                raise ValueError(f"Robot {name!r} requires joint_names or embodiment_cfg.")
            cfg = BaseRobotCfg(name=name, joint_names=names,
                               asset_path=Path(reference) if isinstance(reference, (str, Path)) else None,
                               prim_path=f"{{ENV_REGEX_NS}}/{name}", robot_type=kind,
                               ref_or_path=reference, pose=pose,
                               native_cfg=self._asset_native(native_kind, name, reference, metadata),
                               sensor_cfgs={sensor_name: sensor.native_cfg for sensor_name, sensor in sensors.items()},
                               metadata=metadata)
        return self._register_robot(cfg)

    def create_sensor(self, sensor_or_name: Any, sensor_type: Any = None, ref_or_path: Any = None, *, parent: str | None = None, **parameters: Any) -> SensorCfg:
        if isinstance(sensor_or_name, SensorCfg):
            if sensor_type is not None or ref_or_path is not None or parameters:
                raise TypeError("A prebuilt sensor cfg cannot be combined with declaration arguments.")
            return self._register_sensor(deepcopy(sensor_or_name))
        name = sensor_or_name.strip() if isinstance(sensor_or_name, str) else sensor_or_name
        kind = sensor_type if sensor_type is not None else parameters.pop("type", None)
        reference = ref_or_path if ref_or_path is not None else parameters.pop("ref", parameters.pop("path", None))
        metadata = dict(parameters.pop("metadata", {}) or {})
        metadata.update(parameters)
        native = deepcopy(reference) if isinstance(reference, SensorBaseCfg) else None
        relative = native.prim_path if native is not None else None
        if relative is not None:
            relative = str(relative).replace("{ENV_REGEX_NS}", "").lstrip("/") or name
        cfg = SensorCfg(name=name, sensor_type=kind, native_cfg=native, parent=parent,
                        prim_path=relative or name, metadata=metadata)
        return self._register_sensor(cfg)


def _bind_background_scene(world, env_ids):
    """Author receivers/lights before renderer stage export and sensor initialization."""
    del env_ids
    world.background_manager.bind_scene(world.scene)


def _apply_scene_layout(world, env_ids, *, cfgs):
    """Author a runtime scene-creation transaction, not initial clone allocation."""
    del env_ids
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
    stage = get_current_stage()
    for cfg in cfgs:
        if not cfg.resource_paths:
            continue
        poses = cfg.pose[:]
        first = cfg.resource_paths[0]
        for index, path in enumerate(cfg.resource_paths):
            prim_path = cfg.prim_path.replace("{ENV_REGEX_NS}", world.scene.env_prim_paths[index])
            entry = world.layout_manager.load_actor(cfg.resource_type, path)
            if path != first:
                stage.RemovePrim(prim_path)
                runtime_path = world.layout_manager.prepare_actor(entry).resource.usd_path
                runtime_resource = world.layout_manager.load(runtime_path, name="layout_" + entry.resource.name,
                    source_prim_path=entry.resource.source_prim_path)
                world.layout_manager.create_reference(runtime_resource, prim_path)
                spawn_from_usd_file(prim_path, str(runtime_path), cfg.native_cfg.spawn)
            prim = stage.GetPrimAtPath(prim_path)
            sim_utils.standardize_xform_ops(prim, translation=tuple(poses[index, :3].tolist()),
                orientation=tuple(poses[index, 3:].tolist()), scale=tuple(cfg.scale))


class BaseScene(ManagerBasedEnv):
    """Evolve World built on Isaac Lab's ManagerBasedEnv lifecycle."""

    def __init__(
        self,
        cfg: WorldCfg,
        world_id: str = "world",
        env_builder: EnvBuilder | None = None,
        scene_cfg_factory: Any | None = None,
        simulation_app: Any | None = None,
        device_id: str = "cuda:0",
        *,
        action_manager: ActionManager | None = None,
        observation_manager: Any = None,
        perception_manager: Any = None,
        manage_observation: bool = True,
        runtime_cfg: RuntimeCfg | None = None,
    ) -> None:
        self._validate_cfg(cfg)
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("world_id must be a non-empty string.")
        self.cfg = cfg
        from roboevolve.scene.rendering import apply_world_render
        apply_world_render(cfg.render)
        self.runtime_cfg = runtime_cfg if runtime_cfg is not None else RuntimeCfg().to_config()
        self.env_builder = env_builder if env_builder is not None else EnvBuilder()
        self._scene_cfg_factory = scene_cfg_factory
        self.simulation_app = simulation_app
        self.device_id = device_id
        cfg.sim.device = device_id
        self.world_id = world_id.strip()
        self.layout_manager = ResourceManager(cfg=cfg.layout_manager)
        from roboevolve.scene.layout.view import RuntimeLayoutSource
        self.layout_source = RuntimeLayoutSource(self)
        self.background_manager = BackgroundManager(self.layout_manager, cfg=cfg.background_manager)
        self.actor_manager = ActorManager(cfg.actor_manager, world=self)
        self.robot_manager = RobotManager(cfg.robot_manager, world=self)
        self.sensor_manager = SensorManager(cfg.sensor_manager, world=self)

        # Runtime owns the shared ActionManager and injects it here.  The
        # standalone fallback keeps direct BaseScene construction usable while
        # still using the same Runtime-scoped registration contract.
        self._owns_action_manager = action_manager is None
        self.action_manager = action_manager if action_manager is not None else ActionManager(self.runtime_cfg.action_manager)
        self._action_registered = False
        self.observation_manager = observation_manager if observation_manager is not None else ObservationManager(cfg=self.runtime_cfg.observation_manager)
        self.perception_manager = perception_manager
        # In the normal standalone path the World publishes observations
        # after every physics step. RuntimeManager may take
        # ownership of that boundary so all Worlds publish through one
        # synchronized main-process manager.
        self.manage_observation = bool(manage_observation)

        self._phase = "created"
        self._components: Any = None
        self._sim: Any = None
        self._scene: Any = None
        self._engine: EngineContext | None = None
        self._initial_state: Any = None
        self._initial_static_state = {}
        self._registered_managers: list[Any] = []
        # These managers are created and owned directly by this World and
        # Runtime process. They hold native handles and never cross Ray.
        self.resource_generation = 0
        self._topology_generation = 0
        self._creation_sequence = 0
        self._placement_sequence = 0
        self._physics_step_count = 0
        self._simulation_time = 0.0
        self._pending_mutations: deque[Any] = deque()
        self.obs_buf = {}
        self._last_observation: Any = None
        self._metadata: dict[str, Any] = {}
        self._episode_ids = [0] * cfg.scene.num_envs
        self._revision = 0
        try:
            self.action_manager.register_world(self)
            self._action_registered = True
            self.env_builder.world = self
            if self.env_builder.on_world_created is not None:
                self.env_builder.on_world_created(self)
            super().__init__(cfg)
        except BaseException as original:
            errors: list[BaseException] = []
            self._unregister_managers(errors=errors)
            if self._action_registered:
                try:
                    self.action_manager.unregister_world(self.world_id)
                except BaseException as exc:
                    errors.append(exc)
                self._action_registered = False
            managers = [self.actor_manager, self.robot_manager, self.sensor_manager,
                        self.background_manager, self.layout_manager]
            if self._owns_action_manager:
                managers.insert(0, self.action_manager)
            for manager in managers:
                try:
                    manager.close()
                except BaseException as exc:
                    errors.append(exc)
            self._phase = "recovery_required"
            if errors:
                raise BaseExceptionGroup("World initialization and cleanup failed", [original, *errors]) from None
            raise

    def _init_sim(self) -> None:
        """Build declarations after ManagerBasedEnv has configured the seed."""
        self.env_builder.build(
            self.actor_manager, self.robot_manager, self.sensor_manager
        )
        self.layout_source.areas = list(self.env_builder.scene_layout.areas)
        from roboevolve.scene.layout.utils.newton_topology import validate_resources
        validate_resources(self, self.actor_manager.configs())
        # ``WorldCfg.scene`` is instantiated before this method is entered.
        # Keep that object as the simple scene template.  A custom factory is
        # allowed to replace the template, but it is still evaluated before
        # any component declaration is materialized.
        if self._scene_cfg_factory is not None:
            self.cfg.scene = self._scene_cfg_factory(self.cfg, self.env_builder)
        if not isinstance(self.cfg.scene, InteractiveSceneCfg):
            raise TypeError("WorldCfg.scene must be an InteractiveSceneCfg.")
        # ``scene.num_envs`` is the single environment-count declaration.
        # Scene updates advance sensor clocks; sensor buffers remain lazy until
        # ObservationManager reads a requested field after render.
        self.cfg.scene.lazy_sensor_update = True
        validate(self.cfg.scene)

        # Declare spawners before InteractiveScene creates its clone plan.
        # Isaac Lab must position the source environment before authoring
        # world-attached joints; pre-spawning at the origin makes their
        # anchors stale when the source environment is subsequently moved.
        self.layout_manager.bind_stage(get_current_stage())
        import carb
        self.background_manager.bind_render_settings(carb.settings.get_settings())
        background = None
        if self.cfg.background is not None:
            source = self.cfg.background
            background = self.background_manager.configure(source)
            # An explicit rig replaces the built-in dome, even for an unlit rig.
            self.cfg.scene.dome_light = None
        entities = self.create_env(root_prim="/World/envs/env_0", author_prototype=False)
        from roboevolve.scene.layout.utils.clone_layout import configure_clone_layout
        configure_clone_layout(self, entities)
        validate(self.cfg.scene)
        gaussian_helpers = any(
            entry.kind == "3dgs" and (entry.options["composite_shadows"]["enabled"]
                                     or entry.options["lighting"] is not None)
            for entry in (self.background_manager.get(name) for name in self.background_manager.loaded_names)
        )
        if gaussian_helpers:
            # Isaac Lab forbids prestartup USD edits with shared physics
            # properties. Plain PLY metadata needs neither this hook nor this
            # restriction; only optional receivers/linked lights use it.
            self.cfg.scene.replicate_physics = False
            from isaaclab.managers import EventTermCfg
            if self.cfg.events is None:
                from types import SimpleNamespace
                self.cfg.events = SimpleNamespace()
            if "evolve_background" in vars(self.cfg.events):
                raise ValueError("events.evolve_background is reserved for Gaussian rendering")
            self.cfg.events.evolve_background = EventTermCfg(func=_bind_background_scene,mode="prestartup")
        from roboevolve.engine.physics.physx import PhysXPhysics
        if hasattr(self.cfg.sim.physics, "gpu_max_rigid_patch_count"):
            PhysXPhysics.bind_resources(self.sim, self.layout_manager)
            PhysXPhysics.size_gpu_buffers(
                self.cfg.sim, num_envs=self.cfg.scene.num_envs,
                actors_per_env=len(self.actor_manager.configs()), stage=get_current_stage(),
            )
        super()._init_sim()
        self.background_manager.bind_scene(self.scene)
        if background and background.get("hide_ground", False):
            from pxr import UsdGeom
            ground = self.layout_manager.stage.GetPrimAtPath("/World/defaultGroundPlane")
            if ground.IsValid():
                # Visibility has no effect on the existing physical ground plane.
                UsdGeom.Imageable(ground).MakeInvisible()

    @staticmethod
    def _resolve_root_prim(root_prim: Any) -> str:
        if isinstance(root_prim, str):
            path = root_prim.strip()
        else:
            path = str(root_prim.GetPath())
        if not path or not path.startswith("/"):
            raise ValueError("root_prim must be an absolute USD path or a USD Prim.")
        return path.rstrip("/") or "/"

    @classmethod
    def _expand_env_root(cls, expression: str, root_path: str) -> str:
        value = str(expression)
        if "{ENV_REGEX_NS}" in value:
            return value.replace("{ENV_REGEX_NS}", root_path, 1)
        return value

    def create_env(self, *, root_prim: Any = "/World/envs/env_0",
                   cfgs: Sequence[Any] | None = None,
                   author_prototype: bool = True) -> dict[str, Any]:
        """Bind scene declarations and optionally author a concrete prototype.

        The cfgs are copied only for native scene binding. InteractiveScene
        remains the sole owner of the resulting native views; this World does
        not retain a second entity registry. Startup defers authoring to
        InteractiveScene so its clone plan establishes the source placement
        first. Topology transactions may author into an already placed env.
        """
        root_path = self._resolve_root_prim(root_prim)
        stage = get_current_stage()
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            stage.DefinePrim(root_path, "Xform")

        if cfgs is None:
            cfgs = (
                *self.actor_manager.configs(),
                *self.robot_manager.configs(),
                *self.sensor_manager.configs(),
            )
        cfgs = tuple(cfgs)
        parents = {cfg.name for cfg in (*self.actor_manager.configs(), *self.robot_manager.configs())}
        entities: dict[str, Any] = {}
        for cfg in cfgs:
            name = cfg.scene_name if isinstance(cfg, SensorCfg) else cfg.name
            if name in entities:
                raise ValueError(f"Duplicate scene component name: {name!r}.")
            native_cfg = deepcopy(cfg.native_cfg)
            if native_cfg is None:
                continue
            if isinstance(cfg, SensorCfg):
                if isinstance(native_cfg, CameraCfg):
                    from roboevolve.scene.sensor.isaaclab import bind_camera_path_resolver
                    bind_camera_path_resolver(native_cfg, self.layout_manager)
                parent = cfg.parent
                if parent is not None and parent not in parents:
                    raise ValueError(f"Unknown sensor parent: {parent!r}.")
                relative = str(cfg.prim_path or native_cfg.prim_path or cfg.name).strip()
                if relative.startswith("{ENV_REGEX_NS}"):
                    relative = relative[len("{ENV_REGEX_NS}"):]
                relative = relative.lstrip("/") or name
                if parent is not None:
                    if relative.startswith("World/"):
                        raise ValueError("Sensor prim_path must be relative when parent is specified.")
                    native_cfg.prim_path = f"{{ENV_REGEX_NS}}/{parent}/{relative}"
                else:
                    native_cfg.prim_path = f"{{ENV_REGEX_NS}}/{relative}"
            else:
                native_cfg.prim_path = str(cfg.prim_path or f"{{ENV_REGEX_NS}}/{name}")
                if not native_cfg.prim_path.startswith("{ENV_REGEX_NS}"):
                    native_cfg.prim_path = f"{{ENV_REGEX_NS}}/{name}"
                pose = cfg.pose
                if pose is not None:
                    value = pose if isinstance(pose, Pose) else Pose(pose, device="cpu")
                    if value.p.shape not in ((1, 3), (self.cfg.scene.num_envs, 3)):
                        raise ValueError(f"Component {name!r} requires one pose or one pose per env.")
                    native_cfg.init_state.pos = tuple(value.p[0].tolist())
                    native_cfg.init_state.rot = tuple(value.q[0].tolist())

            asset_path = None if isinstance(cfg, SensorCfg) else cfg.asset_path
            spawn = native_cfg.spawn if isinstance(native_cfg, (AssetBaseCfg, CameraCfg)) else None
            # Robot classes own prototype authoring.  Isaac Lab still owns the
            # ArticulationCfg and calls this function once for env-0.
            if isinstance(cfg, BaseRobotCfg) and isinstance(spawn, UsdFileCfg):
                robot_type = cfg.robot_type
                if not isinstance(robot_type, type):
                    robot_type = self.robot_manager._asset_robot_class(robot_type)
                prototype = robot_type(cfg)

                def robot_spawn(prim_path: str, spawn_cfg: Any, *args: Any,
                                _prototype: Any = prototype, **kwargs: Any) -> Any:
                    del spawn_cfg
                    return _prototype.spawn(
                        prim_path,
                        translation=kwargs.get("translation", args[0] if args else None),
                        orientation=kwargs.get("orientation", args[1] if len(args) > 1 else None),
                    )

                spawn.func = robot_spawn
            elif asset_path is not None and isinstance(spawn, UsdFileCfg):
                resource_kind = ResourceKind.ARTICULATION if isinstance(native_cfg, ArticulationCfg) else (
                    ResourceKind.RIGID_BODY if isinstance(native_cfg, RigidObjectCfg) else ResourceKind.ASSET
                )
                resource = self.layout_manager.load(
                    asset_path,
                    name=name,
                    kind=resource_kind,
                    source_prim_path=cfg.metadata.get("source_prim_path"),
                )
                bind_resource_spawner(
                    spawn,
                    manager=self.layout_manager,
                    resource_path=str(resource.usd_path),
                    resource_name=resource.name,
                    resource_kind=resource.kind,
                    source_prim_path=resource.source_prim_path,
                    passthrough=cfg.actor_type == "prim",
                )

            callback = None if isinstance(cfg, SensorCfg) else cfg.configure_prim
            if callback is None:
                callback = cfg.metadata.get("configure_prim")
            if callback is not None:
                self._apply_spawn_authoring(native_cfg, {"configure_prim": callback})

            if spawn is not None and author_prototype:
                spawn_path = self._expand_env_root(native_cfg.prim_path, root_path)
                spawn.spawn_path = spawn_path
                original = spawn.func
                translation = None
                orientation = None
                if isinstance(native_cfg, AssetBaseCfg):
                    translation = native_cfg.init_state.pos
                    orientation = native_cfg.init_state.rot
                if isinstance(native_cfg, CameraCfg):
                    from isaaclab.utils.math import convert_camera_frame_orientation_convention
                    translation = native_cfg.offset.pos
                    orientation = tuple(convert_camera_frame_orientation_convention(
                        torch.tensor(native_cfg.offset.rot).unsqueeze(0),
                        origin=native_cfg.offset.convention, target="opengl")[0].tolist())
                    if spawn.vertical_aperture is None:
                        spawn.vertical_aperture = spawn.horizontal_aperture * native_cfg.height / native_cfg.width
                prim = original(
                    spawn_path,
                    spawn,
                    translation=translation,
                    orientation=orientation,
                )
                if prim is None or not prim.IsValid():
                    raise RuntimeError(f"Spawner did not create prototype prim for {name!r}.")

                def reuse_existing(path: str, cfg: Any, *args: Any,
                                   _original: Any = original, **kwargs: Any) -> Any:
                    existing = stage.GetPrimAtPath(path)
                    if existing and existing.IsValid():
                        return existing
                    return _original(path, cfg, *args, **kwargs)

                spawn.func = reuse_existing

            if name in vars(self.cfg.scene):
                raise ValueError(f"Scene configuration already contains {name!r}.")
            setattr(self.cfg.scene, name, native_cfg)
            entities[name] = native_cfg
        return entities

    @staticmethod
    def _apply_spawn_authoring(native_cfg: Any, metadata: Mapping[str, Any]) -> None:
        callback = metadata.get("configure_prim")
        if callback is None:
            return
        if not callable(callback):
            raise TypeError("configure_prim must be callable.")
        spawn = native_cfg.spawn
        if spawn is None or not callable(spawn.func):
            raise ValueError("configure_prim requires a callable native spawner.")
        original = spawn.func
        if getattr(original, "_evolve_prim_authoring", False):
            return

        def spawn_with_authoring(prim_path: str, spawn_cfg: Any, *args: Any, **kwargs: Any) -> Any:
            prim = original(prim_path, spawn_cfg, *args, **kwargs)
            callback(prim, prim.GetStage())
            return prim

        setattr(spawn_with_authoring, "_evolve_prim_authoring", True)
        spawn.func = spawn_with_authoring

    @staticmethod
    def _validate_cfg(cfg: WorldCfg) -> None:
        if not isinstance(cfg, WorldCfg):
            raise TypeError("cfg must be a WorldCfg instance.")
        if isinstance(cfg.decimation, type(MISSING)):
            cfg.decimation = 1
        if isinstance(cfg.scene.num_envs, bool) or not isinstance(cfg.scene.num_envs, int) or cfg.scene.num_envs < 1:
            raise ValueError("WorldCfg.scene.num_envs must be an integer >= 1.")
        if not isfinite(cfg.sim.dt) or cfg.sim.dt <= 0:
            raise ValueError("WorldCfg.sim.dt must be finite and > 0.")
        if isinstance(cfg.decimation, bool) or not isinstance(cfg.decimation, int) or cfg.decimation < 1:
            raise ValueError("WorldCfg.decimation must be an integer >= 1.")

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def state(self) -> WorldState:
        metadata = {**self._metadata, "control_dt": float(self.cfg.sim.dt) * self.cfg.decimation,
                    "episode_ids": list(self._episode_ids),
                    "robots": self.robot_manager.descriptions(),
                    "actors": self.actor_manager.descriptions(),
                    "background": self.background_manager.describe(),
                    "collision": self.background_manager.collision_descriptor(),
                    "scene_layout": self.layout_source.metadata()}
        return WorldState(self.world_id, self._physics_step_count, self._simulation_time, metadata)

    @property
    def topology_generation(self) -> int:
        return self._topology_generation

    @property
    def revision(self) -> int:
        """Monotonic observation revision for cross-runtime synchronization."""
        return self._revision

    def export_observation(self) -> Any:
        """Export the last Observation owned by ObservationManager."""
        if self.observation_manager is not None:
            return self.observation_manager.export_world(
                world_id=self.world_id,
                state=self.state,
                revision=self._revision,
            )
        raise RuntimeError("ObservationManager is required to export observations.")

    def initialize(self) -> "BaseScene":
        if self._phase not in {"created", "ready"}:
            raise RuntimeError(f"World {self.world_id!r} cannot initialize from {self._phase!r}.")
        return self

    def load_managers(self) -> None:
        """Register Evolve managers after Isaac Lab has initialized the scene."""
        self.env_builder.seal()
        self._sim = self.sim
        self._scene = self.scene
        self._components = self.scene
        visuals = self.env_builder.scene_layout.visuals
        if visuals:
            from roboevolve.scene.layout.utils.visuals import apply_visuals
            apply_visuals(self.scene.stage, self.scene.env_prim_paths, range(self.cfg.scene.num_envs),
                          visuals, resources=self.layout_manager)
        # Native scene objects and their cross-environment buffers now exist.
        # Managers already hold the cfgs registered by EnvBuilder; initialize
        # only binds those cfgs to the native scene views.
        self._register_managers()
        self._initialize_managers()
        from roboevolve.scene.layout.utils.clone_layout import apply_initial_actor_poses
        apply_initial_actor_poses(self)
        for actor in self.actor_manager.values():
            actor.cfg.metadata['scene_owned_reset'] = True
        self.engine.initialize()
        # The native spawn uses one prototype pose. Apply per-env placements
        # before capturing the reset snapshot, just as we do for dynamic actors.
        placements = self.env_builder.scene_layout.robot_placements
        if placements:
            from roboevolve.scene.layout.utils.scene_creation import place_robots
            ids = torch.arange(self.cfg.scene.num_envs, device=self.device)
            place_robots(self, placements, ids)
            # The native warm-up may have simulated contacts at the prototype
            # pose. Do not bake those joint impulses into the reset snapshot.
            for name in placements:
                robot = self.robot_manager.get(name)
                joints = robot.storage.joint_ids
                robot.set_qpos(robot._joint_field("default_joint_pos").index_select(1, joints),
                               velocity=robot._joint_field("default_joint_vel").index_select(1, joints))
            self.engine.forward()
            self.scene.update(0.)
            self.robot_manager.refresh_origins(placements)
        self._initial_state = self.engine.physics.get_state()
        self._initial_static_state = {actor.name: actor.get_poses(frame='world')[:].clone()
            for actor in self.actor_manager.values() if actor.native is None
            and actor.cfg.actor_type in ('prim', 'static', 'rigid', 'rigid_body')}
        self._phase = "ready"

    @property
    def engine(self) -> EngineContext:
        """Borrow this scene's already initialized Isaac Lab resources."""
        if self._engine is None:
            if self._sim is None or self._scene is None:
                raise RuntimeError("Native scene and simulation must exist before binding engine")
            self._engine = EngineContext.from_isaaclab(
                self._sim, self._scene, physics_dt=float(self.cfg.sim.dt),
                decimation=int(self.cfg.decimation),
            ).initialize()
        return self._engine

    def setup_manager_visualizers(self) -> None:
        """Isaac Lab visualizer manager hooks are owned by Evolve managers."""

    def _register_managers(self) -> None:
        seen: set[int] = set()
        self._registered_managers.clear()
        for manager in (self.observation_manager, self.perception_manager):
            if manager is None or id(manager) in seen:
                continue
            if manager is self.perception_manager and self.world_id in manager.world_ids:
                seen.add(id(manager))
                continue
            seen.add(id(manager))
            manager.register_world(
                world_id=self.world_id,
                world=self,
                components=self._components,
                env_nums=self.cfg.scene.num_envs,
            )
            self._registered_managers.append(manager)

    def _initialize_managers(self) -> None:
        # ActionManager is the cross-World dispatch boundary.  It queues
        # commands and delegates to the local managers; it has no scene
        # buffers to initialize here.
        for manager in (self.actor_manager, self.robot_manager, self.sensor_manager):
            manager.initialize(
                env_nums=self.cfg.scene.num_envs,
                sim=self._sim,
                scene=self._scene,
            )
        for manager in (self.observation_manager, self.perception_manager):
            if manager is not None:
                manager.initialize(
                    world_id=self.world_id,
                    env_nums=self.cfg.scene.num_envs,
                    sim=self._sim,
                    scene=self._scene,
                )
        if self.observation_manager is not None:
            for prefix, source in (
                ("scene", self),
                ("layout", self.layout_source),
                ("actor", self.actor_manager),
                ("robot", self.robot_manager),
                ("sensor", self.sensor_manager),
                ("background", self.background_manager),
            ):
                self.observation_manager.register_source(
                    world_id=self.world_id, prefix=prefix, source=source
                )

    def available_keys(self) -> tuple[str, ...]:
        return ("env_origin/world",)

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        """Environment origins are available from the scene without preparation."""

    def read_observation(self, key: str, *, env_ids: tuple[int, ...] | None = None) -> torch.Tensor:
        if key != "env_origin/world":
            raise KeyError(key)
        origins = as_tensor(self.scene.env_origins)
        return origins if env_ids is None else origins[list(env_ids)]

    def apply_action(self, command: ActionCommand) -> ActionCommand:
        self._require_ready()
        if command.world != self.world_id:
            raise ValueError(f"Action targets World {command.world!r}, expected {self.world_id!r}")
        return self.action_manager.submit(command)

    def apply_interaction(self, interaction: Any) -> Any:
        self._require_ready()
        return self.action_manager.submit_interaction(self.world_id, interaction)

    def place_scene(self, command):
        """Apply collision-checked batched poses without rebuilding native views."""
        self._require_ready()
        from roboevolve.scene.layout.utils.scene_creation import place_scene
        return place_scene(self, command)

    def create_scene(self, command):
        """Runtime-only topology transaction for CreateScene Interaction."""
        self._require_ready()
        from roboevolve.scene.layout.utils.scene_creation import create_scene
        return create_scene(self, command)

    def apply_mutation(self, mutation: Any) -> None:
        self._require_ready()
        self._pending_mutations.append(mutation)

    def update_reset_state(self, env_ids) -> None:
        """Commit an owned snapshot after ordered writes, without advancing time."""
        self._require_ready()
        envs = tuple(self._env_indices(env_ids))
        if not envs:
            return
        if self._pending_mutations:
            raise RuntimeError("Commit topology mutations before updating reset state")
        self.engine.forward()
        current = self.engine.physics.get_state()
        # Build the entire candidate first: a failed capture must not partially
        # change the reset target of other objects or environments.
        baseline = deepcopy(self._initial_state)
        static = deepcopy(getattr(self, '_initial_static_state', {}))
        if getattr(self, 'actor_manager', None) is not None:
            for actor in self.actor_manager.values():
                if actor.native is None and actor.cfg.actor_type in ('prim', 'static', 'rigid', 'rigid_body'):
                    static.setdefault(actor.name, actor.get_poses(frame='world')[:].clone())
        for name, values in static.items():
            current_pose = self.actor_manager.get(name).get_poses(envs, frame='world')[:]
            values[list(envs)] = current_pose.to(values)
        for category, objects in current.items():
            for name, fields in objects.items():
                target = baseline.setdefault(category, {}).setdefault(name, {})
                for field_name, value in fields.items():
                    if not isinstance(value, torch.Tensor):
                        raise TypeError(f"Reset state must contain tensors: {category}/{name}/{field_name}")
                    if value.shape[0] != self.cfg.scene.num_envs:
                        raise ValueError(f"Reset state must have a World env axis: {category}/{name}/{field_name}")
                    if field_name not in target:
                        target[field_name] = value.clone()
                    else:
                        ids = torch.tensor(envs, device=value.device, dtype=torch.long)
                        target[field_name].index_copy_(0, ids, value.index_select(0, ids))
        for system in getattr(self.engine, 'particle_systems', {}).values():
            system.update_reset_state(envs)
        self._initial_state = baseline
        self._initial_static_state = static
        self._revision += 1

    def reset(self, env_ids: Any = None) -> Any:
        self._require_ready()
        full_reset = env_ids is None or (
            isinstance(env_ids, slice)
            and env_ids.start is None
            and env_ids.stop is None
            and env_ids.step is None
        )
        if not full_reset and self._pending_mutations:
            raise RuntimeError("A partial reset cannot split pending topology mutations.")
        # Isaac Lab indexed writes require a device Tensor, not an env tuple.
        # Normalize once at this boundary for scene and manager reset paths.
        env_ids = None if full_reset else torch.tensor(
            self._env_indices(env_ids), device=self.device, dtype=torch.long)
        try:
            # Any borrowed Observation from the previous episode becomes
            # stale before native state is touched. The next render must
            # explicitly publish a new observation for the reset state.
            if full_reset:
                self._pending_mutations.clear()
                if self.action_manager is not None:
                    self.action_manager.reset_world(self.world_id)
            reset_state = self._state_for_env_ids(self._initial_state, env_ids)
            result = self.engine.reset(env_ids, state=reset_state)
            from roboevolve.utils.pose import Pose
            for name, values in self._initial_static_state.items():
                actor = self.actor_manager.get(name)
                selected = actor.present_env_ids if env_ids is None else tuple(
                    env for env in env_ids.tolist() if env in actor.present_env_ids)
                if selected:
                    actor.set_poses(Pose(values[list(selected)]), selected, frame='world')
            for env in range(self.cfg.scene.num_envs) if env_ids is None else env_ids.tolist():
                self._episode_ids[env] += 1
            self.actor_manager.reset(env_ids)
            self.robot_manager.reset(env_ids)
            self.sensor_manager.reset(env_ids)
            if self.observation_manager is not None:
                self.observation_manager.reset_world(world_id=self.world_id, env_ids=env_ids)
            self.engine.render()
            self.sensor_manager.begin_frame(self.state)
            self._update_observation()
            self._revision += 1
            return result if result is not None else self.state
        except BaseException:
            self._phase = "recovery_required"
            raise

    def step(self, *, single: bool = False) -> WorldState:
        """Consume one control frame, advance physics once, then publish state.

        The engine adapter folds or loops physical substeps according to the
        native manager's current handles_decimation() result. Action commands
        are consumed once, while eager actuator writes refresh each substep.
        """
        self._require_ready()
        try:
            if self._pending_mutations:
                mutations = tuple(self._pending_mutations)
                self._apply_mutations(mutations)
                self._pending_mutations.clear()
                self._topology_generation += 1
            self.action_manager.begin_step(self.world_id)
            interactions = self.action_manager.drain_interactions(self.world_id)

            # ActionManager applies all control groups and queued interactions
            # for this control frame before any physics work is submitted.
            self._apply_action(0)
            for interaction in interactions:
                self._apply_interaction(interaction)
            substeps = 1 if single else self.cfg.decimation
            self.robot_manager.pre_physics_step(float(self.cfg.sim.dt) * substeps)
            pre = self.actor_manager.pre_step
            post = self.actor_manager.post_step
            if pre is None and post is None:
                result = self.engine.step(steps=substeps)
                self._physics_step_count += result.physics_steps
                self._simulation_time += result.simulated_dt
            else:
                def publish_step(dt):
                    # An actor reading the scene clock sees this completed solve.
                    self._physics_step_count += 1
                    self._simulation_time += dt
                    if post is not None:
                        post(dt)

                result = self.engine.step(steps=substeps, pre_step=pre, post_step=publish_step)

            if self.cfg.render_on_step:
                self.engine.render()
            control_dt = result.simulated_dt
            self.actor_manager.update(control_dt)
            self.robot_manager.update(control_dt)
            self.sensor_manager.update(control_dt)
            self.action_manager.finish_step(self.world_id, 1)
            self.sensor_manager.begin_frame(self.state)
            if hasattr(self.sensor_manager, "prefetch_rgb"):
                self.sensor_manager.prefetch_rgb()
            self._update_observation()
            self._revision += 1
            return self.state
        except BaseException:
            self._phase = "recovery_required"
            raise

    def render(self) -> Any:
        """Render immediately and publish an Observation for the current state."""
        self._require_ready()
        try:
            self.engine.render()
            self.sensor_manager.begin_frame(self.state)
            self._update_observation()
            self._revision += 1
            return None
        except BaseException:
            self._phase = "recovery_required"
            raise

    def _update_observation(self) -> None:
        if not self.manage_observation:
            self._last_observation = None
            return
        self._last_observation = None
        if self.observation_manager is not None:
            self._last_observation = self.observation_manager.update_world(
                world_id=self.world_id, state=self.state, frame=self._capture_frame()
            )

    def _capture_frame(self) -> WorldFrame:
        """Capture frame metadata without materializing observation fields.

        Actor, robot and sensor values are served by ObservationManager source
        endpoints when a key is requested. Explicit ``snapshot()`` remains the
        owned materialization boundary.
        """
        self._require_ready()
        return WorldFrame(
            world_id=self.world_id,
            physics_step_count=self._physics_step_count,
            simulation_time=self._simulation_time,
            topology_generation=self._topology_generation,
            actor=None,
            robot=None,
            # Component managers are registered as lazy Observation sources.
            # A field read performs the relevant batched request.
            sensor=None,
            revision=self._revision,
            metadata=self.state.metadata,
        )

    def _apply_action(self, substep: int) -> None:
        self.action_manager.apply(world_id=self.world_id, substep=substep)

    def _apply_interaction(self, interaction: Any) -> None:
        self.action_manager.apply_interaction(world_id=self.world_id, interaction=interaction)

    def _apply_mutations(self, mutations: Sequence[Any]) -> None:
        for manager in (self.actor_manager, self.robot_manager, self.sensor_manager):
            manager.apply_mutations(mutations)

    def close(self) -> None:
        if self._phase == "closed":
            return
        errors: list[BaseException] = []
        self._unregister_managers(errors=errors)
        try:
            self.actor_manager.close()
        except BaseException as exc:
            errors.append(exc)
        for manager in (self.robot_manager, self.sensor_manager, self.background_manager):
            try:
                manager.close()
            except BaseException as exc:
                errors.append(exc)
        try:
            self.action_manager.unregister_world(self.world_id)
            self._action_registered = False
            if self._owns_action_manager:
                self.action_manager.close()
        except BaseException as exc:
            errors.append(exc)
        try:
            self.layout_manager.close()
        except BaseException as exc:
            errors.append(exc)
        if self._engine is not None:
            try:
                self._engine.close()
            except BaseException as exc:
                errors.append(exc)
        if self._sim is not None:
            for cleanup in (self._sim.stop, self._sim.clear_instance):
                try:
                    cleanup()
                except BaseException as exc:
                    errors.append(exc)
        self._scene = None
        self._sim = None
        self.scene = None
        self.sim = None
        self.event_manager = None
        if isinstance(self.obs_buf, dict):
            self.obs_buf.clear()
        self._pending_mutations.clear()
        self._is_closed = True
        self._phase = "recovery_required" if errors else "closed"
        if errors:
            raise BaseExceptionGroup(f"Failed to close World {self.world_id!r}", errors)

    def _unregister_managers(self, *, errors: list[BaseException]) -> None:
        remaining: list[Any] = []
        for manager in self._registered_managers:
            try:
                manager.unregister_world(world_id=self.world_id)
            except BaseException as exc:
                remaining.append(manager)
                errors.append(exc)
        self._registered_managers = remaining

    def _require_ready(self) -> None:
        if self._phase != "ready":
            raise RuntimeError(f"World {self.world_id!r} is not ready (phase={self._phase!r}).")

    def _invalidate_revision(self) -> None:
        """Invalidate borrowed Observation slots before mutating native state."""
        self._revision += 1

    def _env_indices(self, env_ids: Any) -> tuple[int, ...]:
        """Normalize reset selections through the shared environment indexer."""
        return select_env_ids(env_ids, self.cfg.scene.num_envs)

    def _state_for_env_ids(self, state: Any, env_ids: Any) -> Any:
        """Select rows using the indices already normalized by reset()."""
        if env_ids is None:
            return state

        def select(value: Any) -> Any:
            if isinstance(value, Mapping):
                return {key: select(item) for key, item in value.items()}
            if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == self.cfg.scene.num_envs:
                return value[env_ids].clone()
            return value

        return select(state)


WorldRuntime = BaseScene

__all__ = [
    "BaseScene",
    "EvolveSceneCfg",
    "EnvBuilder",
    "IsaacLabSceneCfgFactory",
    "WorldCfg",
    "NativeWorldCfg",
    "materialize_world_cfg",
    "WorldRuntime",
    "WorldState",
]
