"""IsaacLab-free EnvBuilder implementation for LambdaSimWorld."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import ast
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import yaml

from roboevolve.scene.actor.actors.base_actor import BaseActorCfg
from roboevolve.scene.actor.actors.rigid_body import RigidBodyCfg
from roboevolve.scene.robot.base_robot import BaseRobotCfg
from roboevolve.scene.sensor.sensors.base_sensor import SensorCfg
from roboevolve.utils.pose import Pose

from roboevolve.scene.layout.view import BuildView

from .cache import cache_root, write_cached
from .robot_loader import NeutralCameraSpec, load_robot_cfg_from_yaml


@dataclass
class ProceduralTableSpec:
    """Fallback tabletop specification when table/desk/0 USD is absent from the asset pack."""

    length: float = 1.2
    width: float = 0.8
    height: float = 0.74
    thickness: float = 0.04
    leg_spacing: float = 0.1
    color: tuple[float, float, float] = (0.72, 0.68, 0.62)


def ensure_procedural_table_asset(spec: ProceduralTableSpec | None = None) -> Path:
    """Create a cached valid metric USD + metadata.json for missing table/desk/0.

    This allows ResourceManager and plugin.randomizer.scene.resolve_place() to treat
    the procedural tabletop identically to a real rigid support asset.
    """
    spec = spec or ProceduralTableSpec()
    hx = 0.5 * float(spec.length)
    hy = 0.5 * float(spec.width)
    hz = float(spec.height)

    # Write a minimal valid ASCII USD (extension .usd is supported by OpenUSD) with exact tabletop bbox [0, height].
    usda = f"""#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "World"
{{
    def Mesh "tabletop" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsCollisionAPI"]
    )
    {{
        int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
        int[] faceVertexIndices = [
            0, 1, 2, 3,
            4, 7, 6, 5,
            0, 4, 5, 1,
            1, 5, 6, 2,
            2, 6, 7, 3,
            3, 7, 4, 0
        ]
        point3f[] points = [
            ({-hx}, {-hy}, 0.0),
            ({hx}, {-hy}, 0.0),
            ({hx}, {hy}, 0.0),
            ({-hx}, {hy}, 0.0),
            ({-hx}, {-hy}, {hz}),
            ({hx}, {-hy}, {hz}),
            ({hx}, {hy}, {hz}),
            ({-hx}, {hy}, {hz})
        ]
        float3[] extent = [({-hx}, {-hy}, 0.0), ({hx}, {hy}, {hz})]
    }}
}}
"""
    metadata = {
        "schema": "roboevolve.asset/1",
        "physics": "rigid",
        "model_name": "table",
        "model_id": "0",
        "source_prim_path": "/World",
        "scale": [1.0, 1.0, 1.0],
        "procedural_table": True,
        "surface": {
            "pose": [0.0, 0.0, hz, 0.0, 0.0, 0.0, 1.0],
            "bounds": [[-hx, -hy], [hx, hy]],
        },
        "points": {},
    }
    description = json.dumps(metadata, indent=2)
    digest = hashlib.sha256((usda + description).encode()).hexdigest()[:12]
    directory = cache_root() / "table_desk_0" / digest
    write_cached(directory / "metadata.json", description)
    return write_cached(directory / "object.usd", usda)


def _authored_layout_metadata(root):
    """Read literal placement metadata without importing IsaacLab native configs.

    This is placement geometry only; USD physics and planner meshes are untouched.
    Never guess a dynamically computed declaration.
    """
    script = root / "robot.py"
    if not script.is_file():
        return None
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name != "make_robot_cfg":
            continue
        for node in ast.walk(function):
            if not isinstance(node, ast.keyword) or node.arg != "metadata" or not isinstance(node.value, ast.Dict):
                continue
            result = {}
            for key, value in zip(node.value.keys, node.value.values):
                if isinstance(key, ast.Constant) and key.value in ("layout_bbox", "layout_collision"):
                    try:
                        result[key.value] = ast.literal_eval(value)
                    except (ValueError, TypeError) as error:
                        raise ValueError(f"{script}: dynamic {key.value} requires a neutral placement declaration") from error
            if result:
                return result
    return None


class _LambdaSimResourceProxy:
    """Extend ResourceManager so missing embodiment robot.py or table/desk/0 degrades cleanly."""

    def __init__(self, base_manager):
        self._base = base_manager

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def load_robot(self, res_path: str | Path) -> Any:
        root = Path(res_path).expanduser()
        if not root.is_absolute():
            root = (self._base.assets_root / "embodiments" / root).resolve()
        elif root.is_file():
            root = root.parent

        class _YamlRobotModule:
            @property
            def ROBOT_CONFIG(self):
                return yaml.safe_load((root / "config.yml").read_text(encoding="utf-8")) or {}

            @staticmethod
            def make_robot_cfg(**kwargs):
                return load_robot_cfg_from_yaml(
                    root,
                    name=kwargs.get("name", "robot"),
                    pose=kwargs.get("pose"),
                    include_sensors=bool(kwargs.get("include_sensors", True)),
                    spawn_cameras=bool(kwargs.get("spawn_cameras", True)),
                    fingertip_offset=kwargs.get("fingertip_offset"),
                    configuration=kwargs.get("configuration"),
                    expert=bool(kwargs.get("expert", False)),
                    gripper_steps=kwargs.get("gripper_steps"),
                    arm_profile=kwargs.get("arm_profile"),
                    camera_settings=kwargs.get("camera_settings"),
                )

        try:
            mod = self._base.load_robot(res_path)
        except FileNotFoundError:
            if not (root / "config.yml").is_file():
                raise
            return _YamlRobotModule()

        # In standalone LambdaSim environments without IsaacLab, embodiment robot.py
        # (which imports isaaclab.assets.ArticulationCfg) must degrade cleanly to config.yml.
        if (root / "config.yml").is_file():
            class _SafeRobotModule:
                def __getattr__(self, name):
                    return getattr(mod, name)

                @staticmethod
                def make_robot_cfg(**kwargs):
                    # LambdaSimWorld always uses NeutralCameraSpec cameras and YAML robot config
                    # so sensors register identically in both standalone and Isaac RTX Mode B.
                    if kwargs.get("configuration") is None:
                        configuration = yaml.safe_load((root / "config.yml").read_text(encoding="utf-8")) or {}
                        configuration.update(deepcopy(mod.ROBOT_CONFIG))
                        kwargs["configuration"] = configuration
                    cfg = _YamlRobotModule.make_robot_cfg(**kwargs)
                    authored = _authored_layout_metadata(root)
                    if authored is not None:
                        metadata = dict(cfg.metadata)
                        metadata.pop("layout_bbox", None)
                        metadata.pop("layout_collision", None)
                        metadata.update(authored)
                        cfg = replace(cfg, metadata=metadata)
                    return cfg

            return _SafeRobotModule()
        return mod

    def resolve_actor_path(self, actor_type: str, res_path: Any) -> Path:
        try:
            return self._base.resolve_actor_path(actor_type, res_path)
        except FileNotFoundError:
            if str(res_path) in ("table/desk/0", "table/desk/0/object.usd"):
                return ensure_procedural_table_asset()
            raise

    def load_actor(self, actor_type: str, res_path: Any) -> Any:
        path = self.resolve_actor_path(actor_type, res_path)
        return self._base.load_actor(actor_type, path)

    def describe_actor(self, actor_type: str, res_path: Any) -> Any:
        # LambdaSim replaces the USD root transform with the spawn pose.  Its
        # layout bounds therefore need the composed root frame, while the
        # shared ResourceManager keeps its canonical source-frame behavior.
        def describe(path):
            resolved = self.resolve_actor_path(actor_type, path)
            entry = self._base.load_actor(actor_type, resolved)
            info = self._base.describe_actor(actor_type, resolved)
            prepared = self._base.prepare_actor(entry)
            info.bbox = self._base.get_bbox(
                prepared.resource, include_root_transform=True,
            )
            return info

        if isinstance(res_path, (list, tuple)):
            from roboevolve.scene.layout.asset_info import AssetInfoBatch
            return AssetInfoBatch(tuple(describe(path) for path in res_path))
        return describe(res_path)


class LambdaSimEnvBuilder:
    """Drop-in EnvBuilder for LambdaSimWorld using RoboEvolve's real LayoutManager & randomizer."""

    # WorkbenchCfg.physics must name a single solver before OmegaConf merges task overrides.
    autobio_physics = "lambdasim"
    supports_random_cloth_pose = True

    def __init__(
        self,
        architecture: Callable[[], None] | None = None,
        *,
        actor_resolver=None,
        robot_resolver=None,
        pose_resolver=None,
    ) -> None:
        self.asset_group_size = 1
        self.pose_samplers = {}
        self._actor_cfgs: list[Any] = []
        self._robot_cfgs: list[Any] = []
        self._sensor_cfgs: list[Any] = []
        self._pending_actors: list[dict[str, Any]] = []
        self._pending_fluids: list[dict[str, Any]] = []
        self._names: set[str] = set()
        self._sealed = False
        self._built = False
        self._architecture = architecture
        self.scene_layout = None
        self._actor_resolver = actor_resolver
        self._robot_resolver = robot_resolver
        self._pose_resolver = pose_resolver
        self._layout_manager = None
        self.on_world_created = None
        self.world = None

    def set_architecture(self, architecture: Callable[[], None] | None) -> None:
        if self._sealed:
            raise RuntimeError("LambdaSimEnvBuilder is sealed after World initialization.")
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

    @property
    def resources(self):
        if self._layout_manager is None:
            raise RuntimeError("Resources are available only while building a World.")
        return _LambdaSimResourceProxy(self._layout_manager)

    def _name(self, name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Component name must be a non-empty string.")
        if name in self._names:
            raise ValueError(f"Duplicate component name: {name!r}")
        self._names.add(name)
        return name

    def declare_actor(self, *, name, actor_type="rigid", res_path=None, pose=None, **options):
        """Use the same construction policy and observation as the IsaacSim builder."""
        if self._sealed or self.scene_layout is None:
            raise RuntimeError("Resource declarations belong inside architecture()")
        if name in self._names:
            raise ValueError(f"Duplicate component name: {name!r}")
        if (options.get("metadata") or {}).get("procedural_box"):
            cfg = self._materialize_actor(name=name, actor_type=actor_type, pose=pose, **options)
            cfg.metadata["layout_bbox"] = cfg.metadata["bbox"]
            self.scene_layout.add_native("actor", cfg)
            return cfg
        if actor_type == "cloth":
            actor_type = "flexible"
            options.setdefault("physics", "cloth")
        command = self._actor_resolver(
            self.scene_layout.observation(), self.resources,
            name=name, actor_type=actor_type, res_path=res_path, pose=pose, asset_group_size=self.asset_group_size,
            pose_samplers=self.pose_samplers, **options)
        self.scene_layout.execute(command)
        return next(p["cfg"] for p in self._pending_actors if p["name"] == name)

    def _materialize_actor(
        self,
        *,
        name: str,
        actor_type: str = "rigid",
        res_path: Any = None,
        pose: Any = None,
        **options: Any,
    ) -> Any:
        self._name(name)
        num_envs = int(self.world.cfg.scene.num_envs)
        opts = dict(options)
        extra_meta = dict(opts.pop("metadata", None) or {})
        extra_points = opts.pop("points", None)
        if extra_meta.get("procedural_box"):
            size = tuple(float(v) for v in extra_meta["size"])
            half = [0.5 * v for v in size]
            default_pose = self._resolve_initial_pose(pose, num_envs)
            meta = dict(extra_meta)
            meta.setdefault("scale", (1.0, 1.0, 1.0))
            if extra_points is not None:
                meta["points"] = extra_points
            meta["bbox"] = [[-half[0], -half[1], -half[2]], [half[0], half[1], half[2]]]
            cfg_obj = RigidBodyCfg(
                name=name,
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                actor_type=str(actor_type),
                ref_or_path=None,
                asset_path=None,
                pose=default_pose,
                scale=(1.0, 1.0, 1.0),
                metadata=meta,
            )
            cfg_obj.res_path = None
            cfg_obj.resource_paths = ()
            cfg_obj.resource_type = str(actor_type)
            cfg_obj.options = opts
            from types import SimpleNamespace
            if getattr(cfg_obj, "native_cfg", None) is None:
                cfg_obj.native_cfg = SimpleNamespace(spawn=SimpleNamespace(scale=(1.0, 1.0, 1.0)))
            self._actor_cfgs.append(cfg_obj)
            self._pending_actors.append(
                {
                    "name": name,
                    "actor_type": str(actor_type),
                    "resolved_paths": (),
                    "entries": (),
                    "cfg": cfg_obj,
                    "options": opts,
                }
            )
            return cfg_obj

        resolved_paths = self._resolve_actor_paths(actor_type, res_path, num_envs)
        entries = [self.resources.load_actor(actor_type, p) for p in resolved_paths]
        default_pose = pose if isinstance(pose, Pose) else self._resolve_initial_pose(pose, num_envs)

        scale = tuple(float(v) for v in opts.get("scale", entries[0].metadata.get("scale", (1.0, 1.0, 1.0))))
        if len(scale) == 1:
            scale = (scale[0], scale[0], scale[0])

        meta = dict(entries[0].metadata)
        meta["scale"] = scale
        if opts.get("fixed") is not None:
            meta["fixed"] = bool(opts["fixed"])
        if str(actor_type).lower() in {"static", "kinematic"}:
            meta["fixed"] = True
        if opts.get("fix_root_link") is not None:
            meta["fix_root_link"] = bool(opts["fix_root_link"])
        # Detect fixed=True from configure_prim=partial(configure_body, fixed=True)
        cfg_prim = opts.get("configure_prim")
        if cfg_prim is not None and not meta.get("fixed"):
            kw = getattr(cfg_prim, "keywords", None)
            if isinstance(kw, dict) and kw.get("fixed") is True:
                meta["fixed"] = True
        if meta.get("procedural_table"):
            meta["fixed"] = True
        mass_opt = opts.get("mass")
        if mass_opt is not None:
            meta["mass"] = float(mass_opt)

        if str(actor_type) in {"cloth", "flexible"}:
            from roboevolve.scene.actor.actors.base_actor import BaseActorCfg

            cfg_obj = BaseActorCfg(
                name=name,
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                num_envs=num_envs,
                actor_type="cloth",
                ref_or_path=resolved_paths[0],
                asset_path=resolved_paths[0],
                pose=default_pose,
                scale=scale,
                metadata=meta,
            )
        else:
            cfg_obj = RigidBodyCfg(
                name=name,
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                actor_type=str(actor_type),
                ref_or_path=resolved_paths[0],
                asset_path=resolved_paths[0],
                pose=default_pose,
                scale=scale,
                mass=float(mass_opt) if mass_opt is not None else None,
                metadata=meta,
            )
        cfg_obj.res_path = [str(p) for p in resolved_paths] if len(set(resolved_paths)) > 1 else str(resolved_paths[0])
        cfg_obj.resource_paths = tuple(resolved_paths)
        cfg_obj.resource_type = str(actor_type)
        cfg_obj.options = opts
        from types import SimpleNamespace
        if getattr(cfg_obj, "native_cfg", None) is None:
            cfg_obj.native_cfg = SimpleNamespace(spawn=SimpleNamespace(scale=scale))
        self._actor_cfgs.append(cfg_obj)
        self._pending_actors.append(
            {
                "name": name,
                "actor_type": str(actor_type),
                "resolved_paths": tuple(resolved_paths),
                "entries": tuple(entries),
                "cfg": cfg_obj,
                "options": opts,
                "raw_pose": pose,
            }
        )
        return cfg_obj

    def configure_actor(self, name: str, **options: Any) -> Any:
        """Update declared actor options/metadata before World spawns native entities."""
        if self._sealed:
            raise RuntimeError("LambdaSimEnvBuilder is sealed after World initialization.")
        pending = next((p for p in self._pending_actors if p["name"] == name), None)
        if pending is None:
            raise KeyError(f"Unknown declared actor: {name!r}")
        cfg_obj = pending["cfg"]
        pending["options"].update(options)
        if hasattr(cfg_obj, "options") and isinstance(cfg_obj.options, dict):
            cfg_obj.options.update(options)
        else:
            cfg_obj.options = dict(pending["options"])
        if "scale" in options and options["scale"] is not None:
            sc = tuple(float(v) for v in options["scale"])
            if len(sc) == 1:
                sc = (sc[0], sc[0], sc[0])
            cfg_obj.scale = sc
            cfg_obj.metadata["scale"] = sc
            if getattr(cfg_obj, "native_cfg", None) is not None and hasattr(cfg_obj.native_cfg, "spawn"):
                cfg_obj.native_cfg.spawn.scale = sc
        if "fixed" in options and options["fixed"] is not None:
            cfg_obj.metadata["fixed"] = bool(options["fixed"])
        if "fix_root_link" in options and options["fix_root_link"] is not None:
            cfg_obj.metadata["fix_root_link"] = bool(options["fix_root_link"])
        if "mass" in options and options["mass"] is not None:
            cfg_obj.mass = float(options["mass"])
            cfg_obj.metadata["mass"] = float(options["mass"])
        if "configure_prim" in options and options["configure_prim"] is not None:
            kw = getattr(options["configure_prim"], "keywords", None)
            if isinstance(kw, dict) and kw.get("fixed") is True:
                cfg_obj.metadata["fixed"] = True
        if self.scene_layout is not None and name in self.scene_layout._actors:
            BuildView.configure_actor(self.scene_layout, name, **options)
        return cfg_obj

    def _resolve_actor_paths(self, actor_type, res_path, num_envs):
        if isinstance(res_path, (list, tuple)):
            if len(res_path) != num_envs:
                raise ValueError("Explicit actor resources require one path per env")
            return [self.resources.resolve_actor_path(actor_type, p) for p in res_path]
        return [self.resources.resolve_actor_path(actor_type, res_path)] * num_envs

    def _resolve_initial_pose(self, target, num_envs):
        if self._pose_resolver is not None:
            target = self._pose_resolver(self.scene_layout.observation(), target)
        if target is None:
            target = Pose.identity(device="cpu")
        values = target[:].detach().cpu().float() if isinstance(target, Pose) else Pose(target, device="cpu")[:]
        if values.shape[0] == 1 and num_envs > 1:
            values = values.repeat(num_envs, 1)
        return Pose(values, device="cpu")

    def declare_robot(self, *, name="robot", res_path=None, pose=None, **options):
        if pose is not None:
            options["pose"] = pose
        command = self._robot_resolver(
            self.scene_layout.observation(), self.resources, name=name, res_path=res_path, **options)
        self.scene_layout.execute(command)
        return next(cfg for cfg in self._robot_cfgs if cfg.name == name)

    def _materialize_robot(self, *, name: str = "robot", res_path: Any = None, pose: Any = None, **options: Any) -> BaseRobotCfg:
        self._name(name)
        mod = self.resources.load_robot(res_path)
        cfg = mod.make_robot_cfg(name=name, pose=pose, **options)
        self._robot_cfgs.append(cfg)
        for cam_name, cam_spec in (cfg.metadata.get("cameras") or {}).items():
            self._sensor_cfgs.append(
                SensorCfg(
                    name=cam_name,
                    update_period=0.0,
                    requires_render=True,
                    native_cfg=cam_spec,
                    parent=name,
                    prim_path=cam_name,
                )
            )
        return cfg

    def create_actor(self, actor_or_name: Any, actor_type: Any = None, ref_or_path: Any = None, pose: Any = None, **parameters: Any) -> Any:
        from roboevolve.scene.actor.actors.fluid import FluidCfg

        if isinstance(actor_or_name, BaseActorCfg):
            self._name(actor_or_name.name)
            cfg = deepcopy(actor_or_name)
            self._actor_cfgs.append(cfg)
            if not isinstance(cfg, FluidCfg) and self.scene_layout is not None:
                self.scene_layout.add_native("actor", cfg)
            if isinstance(cfg, FluidCfg) or str(cfg.actor_type).lower() == "fluid":
                self._pending_fluids.append({"name": cfg.name, "cfg": cfg})
            return cfg
        kind = str(actor_type or parameters.pop("type", "rigid"))
        if kind.lower() == "fluid":
            name = self._name(str(actor_or_name))
            opts = dict(parameters)
            if pose is not None:
                raise ValueError("Fluid placement follows its container; declare a pose on the container")
            metadata = dict(opts.pop("metadata", {}) or {})
            metadata.update(opts)
            values = {
                "name": name,
                "prim_path": f"{{ENV_REGEX_NS}}/{name}",
                "actor_type": "fluid",
                "num_envs": int(self.world.cfg.scene.num_envs),
                "metadata": metadata,
            }
            allowed = FluidCfg.__dataclass_fields__
            values.update({k: v for k, v in metadata.items() if k in allowed})
            cfg = FluidCfg(**values)
            self._actor_cfgs.append(cfg)
            self._pending_fluids.append({"name": name, "cfg": cfg})
            return cfg
        # Match EnvBuilder.create_actor: explicit native references bypass
        # declaration randomization; only resource/random declarations resolve placement.
        if not any(key in parameters for key in ("res_path", "random_actor", "random_pose")):
            reference = ref_or_path if ref_or_path is not None else parameters.pop("ref", parameters.pop("path", None))
            cfg = self._materialize_actor(name=str(actor_or_name), actor_type=kind,
                                          res_path=reference, pose=pose, **parameters)
            if self.scene_layout is not None:
                self.scene_layout.add_native("actor", cfg)
            return cfg
        return self.declare_actor(
            name=str(actor_or_name),
            actor_type=kind,
            res_path=parameters.pop("res_path", ref_or_path),
            pose=pose,
            **parameters,
        )

    def create_robot(self, robot_or_name: Any, robot_type: Any = None, ref_or_path: Any = None, pose: Any = None, **parameters: Any) -> Any:
        if isinstance(robot_or_name, BaseRobotCfg):
            self._name(robot_or_name.name)
            self._robot_cfgs.append(deepcopy(robot_or_name))
            if self.scene_layout is not None:
                self.scene_layout.add_native("robot", self._robot_cfgs[-1])
            return self._robot_cfgs[-1]
        return self.declare_robot(
            name=str(robot_or_name),
            res_path=parameters.pop("res_path", ref_or_path),
            pose=pose,
            **parameters,
        )

    def create_sensor(self, cfg: SensorCfg) -> SensorCfg:
        self._sensor_cfgs.append(cfg)
        return cfg

    def wrap_sensor(self, name: str, wrapper: Any) -> SensorCfg:
        for i, cfg in enumerate(self._sensor_cfgs):
            if cfg.name == name:
                wrapped = replace(cfg, wrapper=wrapper)
                self._sensor_cfgs[i] = wrapped
                return wrapped
        raise KeyError(f"Unknown declared sensor: {name!r}")

    def build(self, world) -> tuple[tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
        if self._sealed:
            return self.cfgs
        if not self._built:
            self.world = world
            self._layout_manager = world.layout_manager
            self.scene_layout = _BuildLayoutShim(self)
            callback = self._architecture
            if callback is not None:
                callback()
            self._built = True
        return self.cfgs

    def configure_collection_cameras(
        self,
        *,
        task: Any,
        camera_options: dict[str, Any],
        third_view: dict[str, Any],
        eye: Any,
        target: Any,
        fov: float,
        use_3dgs: bool = False,
    ) -> None:
        """Apply collector width/height overrides, optional third_view camera, and 3DGS wrapper."""
        if third_view.get("enabled", False) and any(
            isinstance(s.native_cfg, NeutralCameraSpec) for s in self._sensor_cfgs
        ):
            width = camera_options.get("width") or 320
            height = camera_options.get("height") or 240
            fwd = tuple(float(t - e) for e, t in zip(eye, target))
            up = (0.0, 0.0, 1.0)
            left = (
                up[1] * fwd[2] - up[2] * fwd[1],
                up[2] * fwd[0] - up[0] * fwd[2],
                up[0] * fwd[1] - up[1] * fwd[0],
            )
            spec = NeutralCameraSpec(
                name="third_view_camera",
                kind="static",
                width=width,
                height=height,
                vfov_deg=float(fov),
                position=tuple(float(v) for v in eye),
                forward=fwd,
                left=left,
                data_types=("rgb", "distance_to_image_plane"),
                clipping_range=(0.01, 30.0),
            )
            existing = next((s for s in self._sensor_cfgs if s.name == "third_view_camera"), None)
            if existing is None:
                task.create_sensor(SensorCfg("third_view_camera", requires_render=True, native_cfg=spec))
            else:
                existing.native_cfg = spec
        mounted_fov = camera_options.get("vertical_fov")
        for sensor in list(self._sensor_cfgs):
            camera = sensor.native_cfg
            if isinstance(camera, NeutralCameraSpec):
                camera.width = camera_options.get("width") or camera.width
                camera.height = camera_options.get("height") or camera.height
                # Mirror script/_collection/scene.py: apply calibrated mounted-camera vertical FOV
                # (e.g., 40 deg from config/world/sensor/aloha.yml instead of NeutralCameraSpec's 58 deg default).
                if mounted_fov is not None and sensor.name in ("head_camera", "left_camera", "right_camera"):
                    camera.vfov_deg = float(mounted_fov)
                if use_3dgs:
                    from roboevolve.scene.sensor import CameraMix3DGSCfg, RendererCfg

                    options = deepcopy(camera_options.get("mix_3dgs") or {})
                    options.setdefault(
                        "depth_field",
                        "depth" if "depth" in camera.data_types else "distance_to_image_plane",
                    )
                    options["renderer"] = RendererCfg(**options.get("renderer", {}))
                    if sensor.name == "third_view_camera":
                        options.update(depth_occlusion=False)
                    self.wrap_sensor(sensor.name, CameraMix3DGSCfg(**options))

    def seal(self) -> None:
        self._sealed = True


class _BuildLayoutShim(BuildView):
    """Authoritative shared graph, with LambdaSim cfg materialization only."""

    def __init__(self, builder):
        self._builder = builder
        super().__init__(builder.resources, int(builder.world.cfg.scene.num_envs),
                         seed=builder.world.cfg.seed)

    def configure_actor(self, name, **options):
        return self._builder.configure_actor(name, **options)

    def execute(self, command, *, actor_poses=None):
        from roboevolve.interface import CreateScene, ReplaceScene
        if isinstance(command, ReplaceScene):
            raise NotImplementedError("Build-time replacement is not supported by LambdaSim")
        result = super().execute(command, actor_poses=actor_poses)
        if isinstance(command, CreateScene):
            for item in command.actors:
                self._builder._materialize_actor(name=item.name, actor_type=item.actor_type,
                    res_path=item.res_path, pose=item.pose, **item.options)
            for item in command.robots:
                self._builder._materialize_robot(**item)
        # PlaceScene and companion recovery can move an existing declaration.
        for pending in self._builder._pending_actors:
            if pending["name"] in self._actors:
                pending["cfg"].pose = self._actors[pending["name"]].pose
        for cfg in self._builder._robot_cfgs:
            if cfg.name in self._robots:
                cfg.pose = self._robots[cfg.name].pose
        return result
