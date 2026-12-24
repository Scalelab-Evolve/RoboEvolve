"""Application task catalogs and reviewed scene/desk references."""
from copy import deepcopy
from math import isfinite
from pathlib import Path

from roboevolve.configs import CONFIG_ROOT, read_config
from roboevolve.scene.background.background_manager import load_background_catalog

TASK_CATEGORIES = ("mobile", "tabletop", "laboratory", "kitchen")
DEFAULT_TASK_CONFIG = CONFIG_ROOT / "world/task_config"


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
        for scene, match in choices.items():
            if scene not in value["scenes"]:
                raise ValueError(f"tasks.{name}.scenes references unknown scene {scene!r}")
            desks = match.get("desks") if isinstance(match, dict) else None
            if not isinstance(desks, list) or not desks or any(desk not in value["desks"] for desk in desks):
                raise ValueError(f"tasks.{name}.scenes.{scene}.desks contains missing or unknown desks")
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
    if path.is_dir():
        files = [path / f"{category}.yml" for category in TASK_CATEGORIES]
        # Releases can ship a subset of the categories. Explicit catalogs remain complete.
        documents = [(file.stem, read_config(file)) for file in files
                     if path != DEFAULT_TASK_CONFIG or file.is_file()]
        background_path = path.parent / "background/3dgs.yml"
    else:
        document = read_config(path)
        if document.get("version", 2) != 2:
            raise ValueError("Only v2 task catalogs are supported")
        if "scenes" in document:
            value = deepcopy(document)
            value.setdefault("settings", load_background_catalog()["settings"])
            return validate_catalog(value)
        documents = [(path.stem, document)]
        background_path = path.parent.parent / "background/3dgs.yml"
    background = load_background_catalog(background_path)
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
        return deepcopy(catalog["tasks"][name])
    except KeyError:
        raise ValueError(f"No reviewed scene pool for task {name!r}") from None
