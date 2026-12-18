"""World-local HDR, USD backgrounds and explicit USD lighting rigs.

Authoring runs on the Runtime's native owner thread, outside step/render. The
LayoutManager owns source assets; this manager owns only its scene subtrees.
"""
from __future__ import annotations


from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import isfinite, sqrt
from pathlib import Path
from typing import Any, Mapping
import warnings

from roboevolve.configs.loader import CONFIG_ROOT, DEFAULT_BACKGROUND_CONFIG, read_config
from roboevolve.scene.layout import LayoutManager
from roboevolve.scene.background.collision_source import BackgroundCollisionSource

_LIGHTS = {"hdr", "dome", "distant", "rect", "disk", "sphere", "cylinder"}
_COMMON = {"intensity", "exposure", "color", "color_temperature", "normalize", "diffuse", "specular"}
_SPECIFIC = {"hdr": {"texture_format"}, "dome": set(), "distant": {"angle"},
             "rect": {"width", "height"}, "disk": {"radius"}, "sphere": {"radius"},
             "cylinder": {"radius", "length"}}


def _vector(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} must contain {size} numbers")
    result = tuple(float(x) for x in value)
    if not all(isfinite(x) for x in result):
        raise ValueError(f"{name} must be finite")
    return result


@dataclass(frozen=True)
class BackgroundCfg:
    name: str
    kind: str = "usd"
    asset_path: Path | None = None
    # All public poses follow Evolve's meters / xyzw convention.
    pose: tuple = (0., 0., 0., 0., 0., 0., 1.)
    scale: tuple = (1., 1., 1.)
    options: dict[str, Any] = field(default_factory=dict)

    collision: dict[str, Any] = field(default_factory=dict)
    scope: str | None = None

    def __post_init__(self):
        scope = self.scope if self.scope is not None else ('env' if self.kind == '3dgs' else 'world')
        if scope not in {'world', 'env'}:
            raise ValueError('Background scope must be world or env')
        if self.kind in _LIGHTS and scope != 'world':
            raise ValueError('Native lights, including HDR, are World-shared')
        object.__setattr__(self, 'scope', scope)
        if not isinstance(self.name, str) or not self.name.isidentifier() or not self.name.isascii():
            raise ValueError("Background name must be an ASCII identifier")
        if self.kind not in _LIGHTS | {"usd", "3dgs"}:
            raise ValueError(f"Unknown background kind: {self.kind!r}")
        if (self.kind in {"hdr", "usd", "3dgs"}) != (self.asset_path is not None):
            raise ValueError(f"{self.kind} requires an asset only for hdr/usd/3dgs")
        pose = _vector(self.pose, 7, "pose")
        norm = sqrt(sum(x*x for x in pose[3:]))
        if abs(norm - 1.) > 1e-4:
            raise ValueError("Background pose requires a normalized xyzw quaternion")
        scale = _vector(self.scale, 3, "scale")
        if min(scale) <= 0:
            raise ValueError("Background scale must be positive")
        collision = deepcopy(dict(self.collision))
        if set(collision) - {'resolution', 'opacity_threshold', 'boxes', 'points_path', 'exclusion_boxes'}:
            raise ValueError('Unknown background collision options')
        if not isfinite(float(collision.get('resolution', .05))) or float(collision.get('resolution', .05)) <= 0:
            raise ValueError('collision resolution must be positive')
        if not 0 <= float(collision.get('opacity_threshold', .5)) <= 1:
            raise ValueError('collision opacity_threshold must be within [0,1]')
        if 'boxes' in collision and 'points_path' in collision:
            raise ValueError('Specify collision boxes or points_path, not both')
        for box in collision.get('exclusion_boxes', ()):
            if set(box) - {"center", "size", "yaw_degrees"} or not {"center", "size"} <= set(box):
                raise ValueError("collision exclusion_boxes require center, size and optional yaw_degrees")
            _vector(box["center"], 3, "collision exclusion box center")
            size = _vector(box["size"], 3, "collision exclusion box size")
            if min(size) <= 0 or not isfinite(box.get("yaw_degrees", 0.)):
                raise ValueError("Invalid collision exclusion box size/yaw")
        object.__setattr__(self, 'collision', collision)
        options = deepcopy(dict(self.options))
        if self.kind == "3dgs":
            from roboevolve.scene.sensor.sensors.utils.pipeline import render_options
            options = render_options(options)
            if max(scale)-min(scale) > 1e-8:
                raise ValueError("Gaussian placement requires uniform scale")
        allowed = _COMMON | _SPECIFIC[self.kind] if self.kind in _LIGHTS else set()
        if self.kind == "3dgs":
            allowed = set(options)
        if unknown := set(options) - allowed:
            raise ValueError(f"Unknown {self.kind} options: {sorted(unknown)}")
        for name, value in options.items():
            if self.kind == "3dgs":
                continue
            if name == "color":
                options[name] = _vector(value, 3, name)
                if min(options[name]) < 0:
                    raise ValueError("Light color must be non-negative")
            elif name == "normalize":
                if type(value) is not bool:
                    raise ValueError("normalize must be boolean")
            elif name == "texture_format":
                if value not in {"latlong", "mirroredBall", "angular", "cubeMapVerticalCross", "automatic"}:
                    raise ValueError("Unknown dome texture_format")
            else:
                value = float(value)
                if not isfinite(value) or (name != "exposure" and value < 0):
                    raise ValueError(f"Invalid light {name}")
                if name in {"width", "height", "radius", "length", "color_temperature"} and value <= 0:
                    raise ValueError(f"Light {name} must be positive")
                options[name] = value
        object.__setattr__(self, "pose", pose)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "options", options)
        if self.asset_path is not None:
            object.__setattr__(self, "asset_path", Path(self.asset_path))


def load_background_catalog(path=None, *, assets_root=None):
    """Combine runtime settings with scene metadata owned by the asset directory.

    Relative catalog paths are asset-root relative, never working-directory relative.
    Inline v2 catalogs remain readable for existing external files and snapshots.
    """
    value = (deepcopy(dict(path)) if isinstance(path, dict)
             else read_config(path or DEFAULT_BACKGROUND_CONFIG))
    if 'scenes' not in value:
        catalog = Path(value.get('catalog', 'background/3DGS/scenes.yml')).expanduser()
        if not catalog.is_absolute():
            catalog = Path(assets_root or CONFIG_ROOT.parent / 'assets') / catalog
        asset = read_config(catalog)
        if asset.get('version') != 2 or not isinstance(asset.get('scenes'), dict):
            raise ValueError(f'Invalid 3DGS asset catalog: {catalog}')
        value['scenes'] = asset['scenes']
    if value.get("version") != 2 or not isinstance(value.get("settings"), dict) or not isinstance(value.get("scenes"), dict):
        raise ValueError("3DGS catalog requires version: 2, settings and scenes mappings")
    if value.get("default_scene") not in value["scenes"]:
        raise ValueError("default_scene must reference an existing 3DGS scene")
    return value


def scene_background(settings, scene):
    """Apply a scene calibration over common settings, preserving uncalibrated HDR."""
    from omegaconf import OmegaConf

    result = OmegaConf.to_container(OmegaConf.merge(settings, {"3dgs": scene["3dgs"]}), resolve=True)
    if "collision" in scene["3dgs"]:
        result["3dgs"]["collision"] = deepcopy(scene["3dgs"]["collision"])
    result["3dgs"]["enabled"] = True
    if scene.get("hdr") is not None:
        result["hdr"] = {**result.get("hdr", {}), **deepcopy(scene["hdr"])}
    if scene.get("light") is not None:
        result.pop("hdr", None)
        result["lights"] = []
        result.update(deepcopy(scene["light"]))
    return result


def load_background_config(source, *, assets_root=None):
    """Compile catalog settings or read an existing flat background description.

    A selector mapping accepts mode (hdr/3dgs), scene_id and optional config.
    Full catalog mappings are accepted when mounted through collect.yml defaults.
    Explicit flat mappings keep the existing BackgroundManager contract.
    """
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser().resolve()
        value = read_config(path)
    else:
        value = deepcopy(dict(source))
    if "settings" not in value and not set(value).intersection({"mode", "scene_id", "config"}):
        return value
    document = value if "settings" in value else read_config(value.get("config") or DEFAULT_BACKGROUND_CONFIG)
    mode = value.get("mode", "3dgs")
    if mode not in ("hdr", "3dgs"):
        raise ValueError("Background mode must be hdr or 3dgs")
    result = deepcopy(document["settings"])
    if mode == "3dgs":
        document = load_background_catalog(document, assets_root=assets_root)
        name = value.get("scene_id", document["default_scene"])
        if name not in document["scenes"]:
            raise ValueError(f"Unknown 3DGS scene: {name!r}")
        result = scene_background(result, document["scenes"][name])
    else:
        result.pop("3dgs", None)
    # Support existing dot overrides and saved flat background snapshots.
    from omegaconf import OmegaConf
    overrides = {key: value[key] for key in ("hdr", "usd", "3dgs", "lights", "hide_ground") if key in value}
    return OmegaConf.to_container(OmegaConf.merge(result, overrides), resolve=True)


def read_background_config(source: str | Path | Mapping, *, assets_root=None) -> dict:
    """Read one explicit config; relative asset IDs always use LayoutManager."""
    value = load_background_config(source, assets_root=assets_root)
    if not isinstance(value, dict) or set(value) - {"hdr", "usd", "3dgs", "lights", "hide_ground"}:
        raise ValueError("Background config accepts hdr, usd, 3dgs, lights, hide_ground")
    if type(value.get("hide_ground", False)) is not bool:
        raise ValueError("hide_ground must be boolean")
    return value


def _config_entries(config):
    entries = []
    for kind in ("hdr", "usd", "3dgs"):
        values = dict(config.get(kind) or {})
        enabled = values.pop("enabled", False)
        if type(enabled) is not bool:
            raise ValueError(f"{kind}.enabled must be boolean")
        if enabled:
            entries.append(_entry("gaussian" if kind == "3dgs" else kind, kind, values))
    lights = config.get("lights", [])
    if not isinstance(lights, list):
        raise ValueError("lights must be a list")
    for item in lights:
        values = dict(item)
        enabled = values.pop("enabled", True)
        if type(enabled) is not bool:
            raise ValueError("light.enabled must be boolean")
        if enabled:
            name, kind = values.pop("name"), values.pop("type")
            if kind not in _LIGHTS - {"hdr"}:
                raise ValueError(f"Unknown light type: {kind}")
            entries.append(_entry(name, kind, values))
    if len({entry.name for entry in entries}) != len(entries):
        raise ValueError("Background/light names must be unique")
    return entries


def _entry(name, kind, values):
    asset = values.pop("asset", None)
    pose = values.pop("pose", (0, 0, 0, 0, 0, 0, 1))
    scale = values.pop("scale", (1, 1, 1))
    collision = values.pop("collision", {})
    scope = values.pop('scope', None)
    return BackgroundCfg(name, kind, asset, pose, scale, values, collision, scope)


@dataclass(frozen=True)
class BackgroundInfo:
    """Uniform, detached metadata for HDR, USD, lights and camera-composited PLY.

    Poses use meters / xyzw. 3DGS poses are env-local; native USD/light poses
    are world-local. prim_path identifies only an actually authored subtree.
    """
    name: str
    kind: str
    asset_path: str | None
    pose: tuple
    scale: tuple
    options: dict
    loaded: bool
    prim_path: str | None
    coordinate_frame: str
    revision: int
    scope: str = 'world'


@dataclass(frozen=True)
class EnvBackgroundInfo:
    """An env's existing foreground root and its background input metadata."""
    env_id: int
    env_prim_path: str
    env_origin: tuple
    backgrounds: tuple[BackgroundInfo, ...]


@dataclass(frozen=True)
class GaussianBackgroundState:
    """Detached camera input descriptor; no USD/Fabric/GPU handles."""
    name: str
    ply_path: str
    pose: tuple
    scale: float
    options: dict
    revision: int


@dataclass
class BackgroundManagerCfg:
    root_path: str = "/World/Background"


class BackgroundManager(BackgroundCollisionSource):
    """Share one visual/lighting rig across the envs of this World.

    Operations must execute at the Runtime's scene-edit boundary. No method
    steps physics, renders, changes camera buffers, or closes borrowed resources.
    """
    def __init__(self, layout_manager: LayoutManager, *, cfg: BackgroundManagerCfg | None = None, root_path=None):
        if cfg is not None and root_path is not None:
            raise TypeError("Pass BackgroundManagerCfg or root_path, not both")
        self.cfg = cfg if cfg is not None else BackgroundManagerCfg(**({"root_path": root_path} if root_path is not None else {}))
        root_path = self.cfg.root_path
        from pxr import Sdf
        path = Sdf.Path(root_path)
        if not path.IsAbsolutePath() or not path.IsPrimPath() or path == Sdf.Path.absoluteRootPath:
            raise ValueError("Background root must be an absolute non-root prim path")
        self.resources = layout_manager
        self.root_path = str(path)
        self._configs = {}
        self._assets = {}
        self._loaded = {}
        self._env_backgrounds = {}
        self._owns_root = False
        self._closed = False
        self._revision = 0
        self._init_collision()
        self._scene = None
        self._render_settings = None
        self._saved_settings = {}
        self._latched_settings = {}
        self._closing = False

    @property
    def revision(self):
        return self._revision

    def resolve_gaussian(self, name: str | None = None) -> GaussianBackgroundState | None:
        """Read the active PLY descriptor. None means the scene is deactivated."""
        self._check_open()
        if name is not None and name not in self._configs:
            raise KeyError(f"Unknown Gaussian background: {name}")
        if name is not None and self._configs[name].kind != "3dgs":
            raise ValueError("CameraMix3DGS requires a 3dgs background")
        names = [n for n in self._loaded if self._configs[n].kind == "3dgs"
                 and (name is None or name == n)]
        if not names:
            return None
        if len(names) != 1:
            raise ValueError("Select exactly one Gaussian background")
        info = self.get_info(names[0])
        return GaussianBackgroundState(info.name, info.asset_path, info.pose,
                                       info.scale[0], info.options, info.revision)

    def get_info(self, name: str) -> BackgroundInfo:
        """Resolve metadata through one API regardless of the background kind.

        No scene edits, asset decoding, rendering or native handle exposure.
        Registered but unloaded entries are queryable with loaded=False.
        """
        self._check_open()
        cfg = self._configs[name]
        asset = self._assets[name]
        prim = self._loaded.get(name)
        return BackgroundInfo(name, cfg.kind, str(asset.path) if asset else None,
                              cfg.pose, cfg.scale, deepcopy(cfg.options), name in self._loaded,
                              str(prim.GetPath()) if prim is not None else None,
                              "env" if cfg.kind == "3dgs" else "world", self._revision, cfg.scope)

    def get_env_info(self, env_ids=None) -> tuple[EnvBackgroundInfo, ...]:
        """Return active background metadata aligned with the requested env order.

        Foreground assets remain owned by their existing env roots. A shared
        PLY resource is interpreted in each env's local frame by the camera;
        this query never creates a Gaussian prim or copies the foreground.
        """
        self._check_open()
        if self._scene is None:
            raise RuntimeError("Bind the Scene before querying backgrounds by env")
        from roboevolve.utils.indexing import select_env_ids
        origins = self._scene.env_origins
        ids = select_env_ids(env_ids, len(origins))
        paths = self._scene.env_prim_paths
        return tuple(EnvBackgroundInfo(
            env_id, paths[env_id],
            tuple(origins[env_id].tolist()), tuple(self._env_backgrounds.get(env_id, {}).get(name, self.get_info(name))
                                                  for name in self._loaded))
            for env_id in ids)

    def replace_selected(self, source, env_ids):
        """Apply supported background changes; shared/unsupported edits warn.

        Per-env visual Gaussian descriptors are already consumed by the camera
        compositor. Native lights and collision clouds cannot be split by env.
        """
        self._check_open()
        if self._scene is None:
            raise RuntimeError('Bind the Scene before editing backgrounds')
        from roboevolve.utils.indexing import select_env_ids
        ids = select_env_ids(env_ids, len(self._scene.env_origins))
        full = set(ids) == set(range(len(self._scene.env_origins)))
        entries = _config_entries(read_background_config(source, assets_root=self.resources.assets_root))
        # A catalog scene's PLY and dome must switch together. The composited
        # PLY can vary per env, but a native DomeLight serves the whole World.
        dome = next((cfg for cfg in entries if cfg.kind == 'hdr'), None)
        if (not full and dome is not None and any(cfg.kind == '3dgs' for cfg in entries)
                and (dome != self._configs.get(dome.name) or dome.name not in self._loaded)):
            warnings.warn('Scene retained: switching its World-shared HDR requires all environments',
                          RuntimeWarning, stacklevel=2)
            return ()
        changes = []
        removals = []
        requested = {cfg.name for cfg in entries}
        for name in self._loaded:
            if name in requested:
                continue
            old = self._configs[name]
            if not full and (old.scope == 'world' or old.kind != '3dgs'
                    or old.collision != {'boxes': []} or old.options['lighting'] is not None
                    or old.options['composite_shadows']['enabled']):
                warnings.warn(f'Background {name!r} retained: deactivation requires World-wide editing',
                              RuntimeWarning, stacklevel=2)
            else:
                removals.append(name)
        for cfg in entries:
            old = self._configs.get(cfg.name)
            if old == cfg and cfg.name in self._loaded and not any(cfg.name in self._env_backgrounds.get(env, {}) for env in ids):
                continue
            reason = None
            if cfg.scope == 'world' and not full:
                reason = 'background is World-shared'
            elif not full and (cfg.kind != '3dgs' or old is None or old.kind != '3dgs'):
                reason = 'this background requires World-wide native scene editing'
            elif not full and any(value.collision != {'boxes': []} for value in (cfg, old)):
                reason = 'the active collision publication is World-shared'
            elif not full and (cfg.options['lighting'] is not None or cfg.options['composite_shadows']['enabled']):
                reason = 'native Gaussian lighting/shadow helpers require World-wide editing'
            if reason:
                warnings.warn(f'Background {cfg.name!r} retained: {reason}', RuntimeWarning, stacklevel=2)
                continue
            if old is not None and old.kind == cfg.kind == '3dgs' and (
                    old.options['composite_supersampling'] != cfg.options['composite_supersampling']):
                warnings.warn(f'Background {cfg.name!r} retained: composite_supersampling requires camera rebuild',
                              RuntimeWarning, stacklevel=2)
                continue
            asset = self.resources.load_background(cfg.kind, cfg.asset_path) if cfg.asset_path is not None else None
            changes.append((cfg, asset))
        for name in removals:
            if full:
                self.unload(name)
                for values in self._env_backgrounds.values():
                    values.pop(name, None)
            else:
                from dataclasses import replace
                inactive = replace(self.get_info(name), loaded=False, revision=self._revision + 1)
                for env in ids:
                    self._env_backgrounds.setdefault(env, {})[name] = inactive
        for cfg, asset in changes:
            if full:
                if cfg.name in self._configs:
                    self.unload(cfg.name)
                self._configs[cfg.name], self._assets[cfg.name] = deepcopy(cfg), asset
                self.load(cfg.name)
                for values in self._env_backgrounds.values():
                    values.pop(cfg.name, None)
            else:
                info = BackgroundInfo(cfg.name, cfg.kind, str(asset.path), cfg.pose, cfg.scale,
                    deepcopy(cfg.options), True, None, 'env', self._revision + 1, cfg.scope)
                for env in ids:
                    self._env_backgrounds.setdefault(env, {})[cfg.name] = info
        if changes or removals:
            self._revision += 1
        return tuple(removals) + tuple(cfg.name for cfg, _ in changes)

    def bind_render_settings(self, settings):
        """Borrow Kit settings before Scene creation; restore changed values on close."""
        self._render_settings = settings
        self._refresh_render_settings()

    def bind_scene(self, scene):
        """Author finite receivers after env replication, before camera capture."""
        self._scene = scene
        for name in self._loaded:
            if self._configs[name].kind == "3dgs":
                self._prepare_gaussian(self._configs[name], self._loaded[name])

    def _prepare_gaussian(self, cfg, root):
        if self._scene is None:
            return
        if cfg.options["composite_shadows"]["enabled"]:
            from roboevolve.scene.sensor.sensors.utils.shadow_receiver import create_receivers
            create_receivers(self.resources.stage, str(root.GetPath()), self._scene.env_origins,
                             cfg.options["receiver"], cfg.options["composite_shadows"])
        if cfg.options["lighting"] is not None:
            from roboevolve.scene.sensor.sensors.utils.lighting import create_lighting
            create_lighting(self.resources.stage, str(root.GetPath()), cfg, self._scene.env_origins,self._scene.env_prim_paths)

    def _refresh_render_settings(self):
        if self._render_settings is None:
            return
        from roboevolve.scene.sensor.sensors.utils.pipeline import shadow_render_settings
        desired = {}
        for name in self._loaded:
            cfg = self._configs[name]
            if cfg.kind == "3dgs" and cfg.options["lighting"] is not None:
                from roboevolve.scene.sensor.sensors.utils.lighting import LINK_SETTINGS
                desired.update(LINK_SETTINGS)
            if cfg.kind == "3dgs" and cfg.options["composite_shadows"]["enabled"]:
                desired.update(shadow_render_settings(cfg.options["composite_shadows"]))
                desired["/rtx/rendermode"] = "PathTracing"
        # Recreating RTX's renderer between camera reads can invalidate live
        # render buffers. Keep the selected renderer settings until World close.
        if not self._closing:
            self._latched_settings.update(desired)
            desired = dict(self._latched_settings)
        for key in tuple(self._saved_settings):
            if key not in desired:
                previous = self._saved_settings.pop(key)
                if previous is None:
                    self._render_settings.destroy_item(key)
                else:
                    self._render_settings.set(key, previous)
        for key, value in desired.items():
            if key not in self._saved_settings:
                self._saved_settings[key] = self._render_settings.get(key)
            self._render_settings.set(key, value)

    def _check_open(self):
        if self._closed:
            raise RuntimeError("BackgroundManager is closed")

    def register(self, cfg: BackgroundCfg) -> None:
        self._check_open()
        if cfg.name in self._configs:
            if self._configs[cfg.name] != cfg:
                raise ValueError(f"Background already registered: {cfg.name}")
            return
        asset = self.resources.load_background(cfg.kind, cfg.asset_path) if cfg.asset_path is not None else None
        self._configs[cfg.name] = deepcopy(cfg)
        self._assets[cfg.name] = asset

    def configure(self, source: str | Path | Mapping) -> dict:
        """Initial transactional registration/load of a YAML or mapping lighting rig."""
        self._check_open()
        if self._configs:
            raise RuntimeError("configure is initial-only; use register/activate for switching")
        config = read_background_config(source, assets_root=self.resources.assets_root)
        entries = _config_entries(config)
        try:
            for cfg in entries:
                self.register(cfg)
            self.activate([cfg.name for cfg in entries])
        except BaseException:
            self._configs.clear()
            self._assets.clear()
            raise
        return config

    def get(self, name: str) -> BackgroundCfg:
        self._check_open()
        return deepcopy(self._configs[name])

    def names(self) -> tuple[str, ...]:
        return tuple(self._configs)

    @property
    def loaded_names(self) -> tuple[str, ...]:
        return tuple(self._loaded)

    def load(self, name: str) -> Any:
        self._check_open()
        if name in self._loaded:
            return self._loaded[name] if self._loaded[name] is not None else self.get_info(name)
        cfg = self._configs[name]
        # The camera renderer consumes PLY metadata. Do not create even a
        # placeholder prim unless optional native light/shadow helpers need it.
        if cfg.kind == "3dgs" and not cfg.options["composite_shadows"]["enabled"] and cfg.options["lighting"] is None:
            self._loaded[name] = None
            self._revision += 1
            return self.get_info(name)
        stage = self.resources.stage
        if stage is None:
            raise RuntimeError("Bind LayoutManager to a Stage before loading backgrounds")
        from pxr import UsdGeom
        path = f"{self.root_path}/{name}"
        if stage.GetPrimAtPath(path).IsValid():
            raise ValueError(f"Background path is already occupied: {path}")
        try:
            if not stage.GetPrimAtPath(self.root_path).IsValid():
                self._owns_root = True
            root = UsdGeom.Xform.Define(stage, path)
            self._set_transform(root, cfg)
            asset = self._assets[name]
            if cfg.kind == "3dgs":
                self._prepare_gaussian(cfg, root.GetPrim())
            elif cfg.kind in _LIGHTS:
                self._create_light(cfg, path + "/Light", asset)
            else:
                self.resources.create_reference(asset.resource, path + "/Asset")
            self._loaded[name] = root.GetPrim()
            self._revision += 1
            self._refresh_render_settings()
            return root.GetPrim()
        except BaseException:
            self._loaded.pop(name,None)
            stage.RemovePrim(path)
            self._remove_empty_root()
            raise

    @staticmethod
    def _set_transform(root, cfg):
        from pxr import Gf
        root.ClearXformOpOrder()
        root.AddTranslateOp().Set(Gf.Vec3d(*cfg.pose[:3]))
        root.AddOrientOp().Set(Gf.Quatf(cfg.pose[6], Gf.Vec3f(*cfg.pose[3:6])))
        root.AddScaleOp().Set(Gf.Vec3f(*cfg.scale))

    def _create_light(self, cfg, path, asset):
        from pxr import Gf, Sdf, UsdLux
        classes = {"hdr": UsdLux.DomeLight, "dome": UsdLux.DomeLight,
                   "distant": UsdLux.DistantLight, "rect": UsdLux.RectLight,
                   "disk": UsdLux.DiskLight, "sphere": UsdLux.SphereLight,
                   "cylinder": UsdLux.CylinderLight}
        light = classes[cfg.kind].Define(self.resources.stage, path)
        values = {"intensity": 500., "color": (1., 1., 1.), **cfg.options}
        setters = {"intensity": "CreateIntensityAttr", "exposure": "CreateExposureAttr",
                   "color": "CreateColorAttr", "color_temperature": "CreateColorTemperatureAttr",
                   "normalize": "CreateNormalizeAttr", "diffuse": "CreateDiffuseAttr",
                   "specular": "CreateSpecularAttr", "angle": "CreateAngleAttr",
                   "width": "CreateWidthAttr", "height": "CreateHeightAttr",
                   "radius": "CreateRadiusAttr", "length": "CreateLengthAttr",
                   "texture_format": "CreateTextureFormatAttr"}
        for key, value in values.items():
            getattr(light, setters[key])(Gf.Vec3f(*value) if key == "color" else value)
        if "color_temperature" in values:
            light.CreateEnableColorTemperatureAttr(True)
        if cfg.kind == "hdr":
            light.CreateTextureFileAttr(Sdf.AssetPath(str(asset.path)))
            light.CreateTextureFormatAttr(values.get("texture_format", "latlong"))

    def activate(self, names) -> None:
        """Switch rigs; failed new loads leave the old active rig untouched."""
        self._check_open()
        names = tuple(names)
        if len(names) != len(set(names)):
            raise ValueError("Duplicate active background names")
        for name in names:
            if name not in self._configs:
                raise KeyError(name)
        if sum(self._configs[n].kind == "3dgs" for n in names) > 1:
            raise ValueError("Activate only one Gaussian scene per World")
        previous = set(self._loaded)
        try:
            for name in names:
                self.load(name)
        except BaseException:
            for name in tuple(self._loaded):
                if name not in previous:
                    self.unload(name)
            raise
        for name in tuple(self._loaded):
            if name not in names:
                self.unload(name)

    def set_pose(self, name, pose, *, scale=None):
        """Place an existing background; source USD transforms remain intact."""
        cfg = self.get(name)
        cfg = replace(cfg, pose=pose, scale=cfg.scale if scale is None else scale)
        if self._loaded.get(name) is not None:
            from pxr import UsdGeom
            self._set_transform(UsdGeom.Xform(self._loaded[name]), cfg)
            if cfg.kind == "3dgs":
                self._prepare_gaussian(cfg,self._loaded[name])
        self._configs[name] = cfg
        self._revision += 1

    def unload(self, name: str) -> None:
        self._check_open()
        if name not in self._configs:
            raise KeyError(name)
        if name in self._loaded:
            if self._loaded[name] is not None:
                from pxr import Sdf
                self.resources.stage.RemovePrim(Sdf.Path(str(self._loaded[name].GetPath())))
            del self._loaded[name]
            if self.resources.stage is not None:
                self._remove_empty_root()
            self._revision += 1
            self._refresh_render_settings()

    def _remove_empty_root(self):
        stage = self.resources.stage
        root = stage.GetPrimAtPath(self.root_path)
        if self._owns_root and root.IsValid() and not root.GetAllChildren():
            from pxr import Sdf
            stage.RemovePrim(Sdf.Path(str(root.GetPath())))
            self._owns_root = False

    def describe(self) -> dict:
        """Serializable configuration only; no native handles in World metadata."""
        return {name: {"kind": cfg.kind, "asset": str(self._assets[name].path) if self._assets[name] else None,
                       "pose": list(cfg.pose), "scale": list(cfg.scale), "options": deepcopy(cfg.options),
                       "collision": deepcopy(cfg.collision), 'scope': cfg.scope,
                       'env_overrides': {str(env): {'asset': info.asset_path, 'pose': list(info.pose),
                           'scale': list(info.scale), 'options': deepcopy(info.options), 'loaded': info.loaded}
                           for env, values in self._env_backgrounds.items() if (info := values.get(name)) is not None}}
                for name in self._loaded for cfg in (self._configs[name],)}

    def close(self) -> None:
        if self._closed:
            return
        self._closing = True
        for name in tuple(self._loaded):
            self.unload(name)
        self._configs.clear()
        self._assets.clear()
        self._env_backgrounds.clear()
        self._collision_cloud = self._collision_override = None
        self._refresh_render_settings()
        self._latched_settings.clear()
        self._closed = True
