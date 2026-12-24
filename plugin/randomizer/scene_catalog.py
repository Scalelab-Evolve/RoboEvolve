"""Application task catalogs and reviewed scene/desk references."""
from copy import deepcopy
from functools import cache
from math import isfinite
from os import getenv
from pathlib import Path

from roboevolve.configs import CONFIG_ROOT, read_config
from roboevolve.configs.task_runtime import task_key
from roboevolve.scene.background.background_manager import load_background_catalog

TASK_CATEGORIES = ("mobile", "tabletop", "laboratory", "kitchen", "autobio")
DEFAULT_TASK_CONFIG = CONFIG_ROOT / "world/task_config"


def is_task_category(name):
    """Accept built-in categories and project-specific scene catalogs."""
    return name in TASK_CATEGORIES or (
        isinstance(name, str) and name.isidentifier() and (DEFAULT_TASK_CONFIG / f"{name}.yml").is_file()
    )


@cache
def _legacy_modules(directory):
    """Index old scene keys once, without importing any simulator modules."""
    modules = {}
    for path in directory.glob("*.yml"):
        for key in read_config(path)["tasks"]:
            if "." in key:
                continue
            group, stem = path.stem, key
            if group == "autobio":
                if key.endswith("_demo"):
                    group = "demo"
                else:
                    stem = key.removeprefix("autobio_")
            modules[key] = f"{group}.{stem}"
    return modules


def task_module(name):
    """Qualified IDs already identify a module. Only old commands use scene keys."""
    if "." in name:
        return name
    try:
        return _legacy_modules(DEFAULT_TASK_CONFIG)[name]
    except KeyError:
        raise ValueError(f"Unknown task: {name!r}") from None


def _vector(value, count, path):
    if (not isinstance(value, (list, tuple)) or len(value) != count
            or any(type(x) not in (int, float) or not isfinite(x) for x in value)):
        raise ValueError(f"{path} must contain {count} finite numbers")


def validate_catalog(value):
    """Check references and geometry before opening assets or starting a World."""
    if value.get("version") != 2:
        raise ValueError("Only v2 task catalogs are supported")
    spacing = value.get("env_spacing", 4.)
    if type(spacing) not in (int, float) or not isfinite(spacing) or spacing <= 0:
        raise ValueError("env_spacing must be finite and positive")
    for section in ("scenes", "desks", "tasks"):
        if not isinstance(value.get(section), dict):
            raise ValueError(f"Catalog {section} must be a mapping")
    for name, desk in value["desks"].items():
        if not isinstance(desk, dict) or not isinstance(desk.get("path"), str) or not desk["path"]:
            raise ValueError(f"desks.{name}.path must be a nonempty asset path")
    for name, scene in value["scenes"].items():
        gaussian = scene.get("3dgs", {})
        if not isinstance(gaussian, dict) or not isinstance(gaussian.get("asset"), str) or not gaussian["asset"]:
            raise ValueError(f"scenes.{name}.3dgs.asset must be a nonempty path")
        _vector(gaussian.get("pose"), 7, f"scenes.{name}.3dgs.pose")
        if abs(sum(x*x for x in gaussian["pose"][3:]) - 1.) > 2e-4:
            raise ValueError(f"scenes.{name}.3dgs.pose requires a normalized xyzw quaternion")
        scale = gaussian.get("scale", [1., 1., 1.])
        _vector(scale, 3, f"scenes.{name}.3dgs.scale")
        if min(scale) <= 0 or max(scale)-min(scale) > 1e-8:
            raise ValueError(f"scenes.{name}.3dgs.scale must be positive and uniform")
        if "mobile" in scene:
            mobile = scene["mobile"]
            if not isinstance(mobile, dict) or set(mobile) - {"chassis_goal", "collision", "depth_composite", "calibration"}:
                raise ValueError(f"scenes.{name}.mobile only accepts chassis_goal, collision, depth_composite and calibration")
            _vector(mobile.get("chassis_goal"), 3, f"scenes.{name}.mobile.chassis_goal")
            if not isinstance(mobile.get("calibration"), str) or not mobile["calibration"].strip():
                raise ValueError(f"scenes.{name}.mobile.calibration must be a nonempty string")
            if "collision" in mobile:
                collision = mobile["collision"]
                if not isinstance(collision, dict) or set(collision) - {"resolution", "opacity_threshold", "boxes", "points_path", "exclusion_boxes"}:
                    raise ValueError(f"scenes.{name}.mobile.collision contains unknown options")
                resolution = float(collision.get("resolution", .05))
                if not isfinite(resolution) or resolution <= 0:
                    raise ValueError(f"scenes.{name}.mobile.collision resolution must be positive")
                if not 0 <= float(collision.get("opacity_threshold", .5)) <= 1:
                    raise ValueError(f"scenes.{name}.mobile.collision opacity_threshold must be within [0,1]")
                if "boxes" in collision and "points_path" in collision:
                    raise ValueError(f"scenes.{name}.mobile.collision requires boxes or points_path, not both")
                boxes = collision.get("exclusion_boxes", [])
                if not isinstance(boxes, list):
                    raise ValueError(f"scenes.{name}.mobile.collision.exclusion_boxes must be a list")
                for box in boxes:
                    path = f"scenes.{name}.mobile.collision.exclusion_boxes"
                    if (not isinstance(box, dict) or set(box) - {"center", "size", "yaw_degrees"}
                            or not {"center", "size"} <= set(box)):
                        raise ValueError(f"{path} requires center, size and optional yaw_degrees")
                    _vector(box["center"], 3, path + ".center")
                    _vector(box["size"], 3, path + ".size")
                    angle = box.get("yaw_degrees", 0.)
                    if min(box["size"]) <= 0 or type(angle) not in (int, float) or not isfinite(angle):
                        raise ValueError(f"{path} requires positive size and finite yaw_degrees")
            if "depth_composite" in mobile and not isinstance(mobile["depth_composite"], dict):
                raise ValueError(f"scenes.{name}.mobile.depth_composite must be a mapping")
        light = scene.get("light")
        if light is not None and (not isinstance(light, dict) or set(light) - {"hdr", "lights"}):
            raise ValueError(f"scenes.{name}.light must be null or a hdr/lights mapping")
    for name, task in value["tasks"].items():
        choices = task.get("scenes")
        if not isinstance(choices, dict):
            raise ValueError(f"tasks.{name}.scenes must be a mapping")
        station = task.get("station")
        if station is not None and (task.get("category") != "mobile" or
                                    not value["scenes"].get(station, {}).get("mobile")):
            raise ValueError(f"tasks.{name}.station requires a calibrated mobile scene")
        for scene, match in choices.items():
            if scene not in value["scenes"]:
                raise ValueError(f"tasks.{name}.scenes references unknown scene {scene!r}")
            desks = match.get("desks") if isinstance(match, dict) else None
            if not isinstance(desks, list) or not desks or any(desk not in value["desks"] for desk in desks):
                raise ValueError(f"tasks.{name}.scenes.{scene}.desks contains missing or unknown desks")
            if "xy" in match:
                if station is None:
                    raise ValueError(f"tasks.{name}.scenes.{scene}.xy requires a mobile station")
                _vector(match["xy"], 2, f"tasks.{name}.scenes.{scene}.xy")
        bounds = task.get("required_surface_bounds")
        if bounds is not None:
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f"tasks.{name}.required_surface_bounds must be two XY corners")
            for corner in bounds:
                _vector(corner, 2, f"tasks.{name}.required_surface_bounds")
            if any(lo >= hi for lo, hi in zip(*bounds)):
                raise ValueError(f"tasks.{name}.required_surface_bounds requires lower < upper")
        for asset in task.get("assets", []):
            if (not all(isinstance(asset.get(key), str) and asset[key] for key in ("option", "kind", "category"))
                    or not isinstance(asset.get("ids"), list) or not asset["ids"]):
                raise ValueError(f"tasks.{name}.assets requires option, kind, category and nonempty ids")
    return value


def load_scene_catalog(path=DEFAULT_TASK_CONFIG):
    """Combine task categories with the common background catalog.

    Task files contain reviewed scene IDs and desk IDs. Desk paths use the
    published objects/rigid/desk/<ID> convention; geometry comes from assets.
    Runtime loading accepts v2 only; legacy conversion belongs to the offline generator.
    """
    path = DEFAULT_TASK_CONFIG if str(path) == "default" else Path(path).expanduser().resolve()
    overrides = {}
    if not path.is_dir():
        document = read_config(path)
        if document.get("version", 2) != 2:
            raise ValueError("Only v2 task catalogs are supported")
        if "scenes" in document:
            value = deepcopy(document)
            if "settings" not in value:
                value["settings"] = load_background_catalog(assets_root=getenv("ROBOEVOLVE_ASSETS"))["settings"]
            return validate_catalog(value)
        if document.get("extends") == "default":
            overrides = document["tasks"]
            path = DEFAULT_TASK_CONFIG
    if path.is_dir():
        files = sorted(path.glob("*.yml"))
        if not files:
            raise ValueError(f"No task category .yml files in {path}")
        documents = [(file.stem, read_config(file)) for file in files]
        background_path = path.parent / "background/3dgs.yml"
    else:
        documents = [(path.stem, document)]
        background_path = path.parent.parent / "background/3dgs.yml"
    background = load_background_catalog(background_path, assets_root=getenv("ROBOEVOLVE_ASSETS"))
    value = {"version": 2, "env_spacing": 4., "default_scene": background["default_scene"], "settings": background["settings"],
             "scenes": background["scenes"], "tasks": {}, "desks": {}}
    for category, document in documents:
        tasks = document.get("tasks")
        if not isinstance(tasks, dict):
            raise ValueError("Task category files require a tasks mapping")
        duplicate = value["tasks"].keys() & tasks.keys()
        if duplicate:
            raise ValueError(f"Tasks occur in multiple categories: {sorted(duplicate)}")
        value["tasks"].update({name: {"env_spacing": document.get("env_spacing", 4.), **task, "category": category}
                               for name, task in tasks.items()})
    # Replace room maps before deriving desk paths. Other task profiles stay intact.
    for name, patch in overrides.items():
        if name not in value["tasks"]:
            raise ValueError(f"Unknown task in catalog overrides: {name}")
        value["tasks"][name].update(patch)
    for task in value["tasks"].values():
        for match in task.get("scenes", {}).values():
            for desk in match.get("desks", []):
                if not isinstance(desk, str) or not desk:
                    raise ValueError("Desk IDs must be nonempty strings")
                value["desks"][desk] = {"path": desk if "/" in desk else f"objects/rigid/desk/{desk}"}
    return validate_catalog(value)


def task_scene(catalog, task, room):
    """Apply the task's driving calibration without mutating a shared point cloud."""
    scene = catalog["scenes"][room]
    task = task_key(task)
    profile = catalog["tasks"][task]
    if "station" not in profile:
        return scene
    scene = deepcopy(scene)
    scene["mobile"] = deepcopy(catalog["scenes"][profile["station"]]["mobile"])
    match = profile["scenes"][room]
    if "xy" in match:
        scene["3dgs"]["pose"][:2] = match["xy"]
        scene["mobile"]["calibration"] = f"ALOHA {task}, measured route in {room}"
    return scene


def load_task_profile(name, path=DEFAULT_TASK_CONFIG):
    catalog = load_scene_catalog(path)
    try:
        return deepcopy(catalog["tasks"][task_key(name)])
    except KeyError:
        raise ValueError(f"No reviewed scene pool for task {name!r}") from None
