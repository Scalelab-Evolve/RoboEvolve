"""Select reviewed task/background/table combinations before World creation."""
from copy import deepcopy
from pathlib import Path
import random

from roboevolve.configs.task_runtime import task_key
from roboevolve.scene.background.background_manager import scene_background
from .scene_catalog import DEFAULT_TASK_CONFIG, load_scene_catalog, task_scene


# desk/0 rear y=-0.40 minus the ALOHA layout front y=-0.45: 5 cm.
TABLE_ROBOT_GAP = .05
TABLE_ROBOT_BOX = ((-.32, -1.05), (.32, -.45))


def _select_scene(task_name, *, resources, seed, task_options=None, pool_path=DEFAULT_TASK_CONFIG,
                  scene_id=None, random_task_assets=False, num_envs=1, background_settings=None, episode_ids=None):
    """One background per World, independently sampled tables/objects per env.

    Model IDs are explicit per-env assignments, shared by matching bowl and
    shoe sets. Articulation batches must pass the asset topology contract.
    Explicit task options always take priority over catalog defaults.
    """
    from . import RandomBackground

    assets = resources.assets_root
    pool = load_scene_catalog(pool_path)
    if task_name not in pool["tasks"]:
        raise ValueError(f"No reviewed scene pool for task {task_name!r}")
    profile = pool["tasks"][task_name]
    excluded_desks = profile.get("excluded_desks", ())
    available = {name: [desk for desk in match["desks"] if desk not in excluded_desks]
                 for name, match in profile["scenes"].items()}
    if not available:
        raise ValueError(f"Task {task_name!r} has no predefined scenes; provide an explicit background")
    if scene_id is not None and scene_id not in available:
        raise ValueError(f"Scene {scene_id!r} is not in the {task_name} pool")
    options = deepcopy(task_options or {})
    table = {**deepcopy(profile.get("table_options", {})), **options.get("table", {})}
    options["table"] = table
    explicit_table = bool({"res_path", "random_actor"}.intersection(table))
    ready, excluded = {}, {}
    if not explicit_table:
        # Catalog entries may await asset-side calibration. Read current metadata
        # before sampling so a repaired surface is usable on the next launch.
        required = profile.get("required_surface_bounds")
        for name in dict.fromkeys(name for names in available.values() for name in names):
            path = (assets / pool["desks"][name]["path"]).resolve()
            metadata = path / "metadata.json" if path.is_dir() else path.with_name("metadata.json")
            surface = resources.read_metadata(path).get("surface") if metadata.is_file() else None
            if not surface or "pose" not in surface or "bounds" not in surface:
                excluded[name] = "missing_surface_metadata"
            elif required and not (all(a <= b for a, b in zip(surface["bounds"][0], required[0]))
                                   and all(a >= b for a, b in zip(surface["bounds"][1], required[1]))):
                excluded[name] = "insufficient_surface_bounds"
            else:
                ready[name] = path
        available = {scene: [name for name in names if name in ready]
                     for scene, names in available.items() if any(name in ready for name in names)}
        if not available or (scene_id is not None and scene_id not in available):
            raise ValueError(f"{task_name}: no calibrated compatible tables for scene {scene_id!r}; "
                             "complete asset metadata.surface or provide an explicit table")
    if scene_id is None:
        scene_id = RandomBackground(tuple(available)).resolve(seed=seed)
    scene = task_scene(pool, task_name, scene_id)
    mobile = scene.get("mobile") if profile.get("category") == "mobile" else None
    if mobile:
        options.setdefault("chassis_goal", list(mobile["chassis_goal"]))
    gaussian = scene["3dgs"]
    # The reviewed catalog can reference the full cloud asset mirror while a
    # local checkout only contains a subset.  Keep the sampled table/task
    # deterministic and fall back to the calibrated HDR rig instead of
    # aborting the entire batch before Kit starts.
    try:
        ply = resources.load_background("3dgs", gaussian["asset"]).path
        has_gaussian = True
    except FileNotFoundError:
        ply = None
        has_gaussian = False
    if not explicit_table:
        tables = [str(ready[name]) for name in available[scene_id]]
        placement = {} if 'pose' in table else {"random_pose": {
            "x": 0., "y": 0., "separate_y": TABLE_ROBOT_BOX, "separation_gap": TABLE_ROBOT_GAP}}
        options["table"] = {"res_path": tables[0], "random_actor": tables, **placement, **table}
    rng = random.Random(f"{seed}:{task_name}:objects")
    from .catalog import ModelSelection
    from .slots import episode_ids_for_world, episode_rng

    # Keep category selection on the World stream. A keyed row must replay even
    # when the same episode is built alone or moved to another batch position.
    rows = [rng] * num_envs
    if episode_ids is not None:
        ids = episode_ids_for_world(None, num_envs, assigned=episode_ids)
        rows = [episode_rng(task_name, eid) for eid in ids]
    for spec in profile["assets"]:
        name = spec["option"]
        if name == "bottle":
            bottle = options.setdefault("bottle", {})
            if not {"res_path", "random_actor"}.intersection(bottle):
                bottle["random_actor"] = [str((assets / "objects" / spec["kind"] / spec["category"] / str(i)).resolve(strict=True))
                                           for i in spec["ids"]]
        elif random_task_assets and name not in options:
            options[name] = ModelSelection([row.choice(spec["ids"]) for row in rows], spec["ids"])
    if random_task_assets and profile.get("objects") and "object_category" not in options and "object_id" not in options:
        obj = rng.choice(profile["objects"])
        ids = [entry["id"] for entry in profile["objects"] if entry["category"] == obj["category"]]
        # One actor cannot mix rigid and articulated object families. Choose
        # its category per World, then its model independently for each env.
        models = [obj['id']] if num_envs == 1 and episode_ids is None else [row.choice(ids) for row in rows]
        options.update(object_category=obj["category"], object_id=ModelSelection(models, ids))
    background = scene_background(pool["settings"] if background_settings is None else background_settings, scene)
    if mobile:
        if "collision" in mobile:
            background["3dgs"]["collision"] = deepcopy(mobile["collision"])
        background["3dgs"]["depth_composite"] = {
            **background["3dgs"].get("depth_composite", {}), **deepcopy(mobile.get("depth_composite", {}))}
    background["3dgs"].update(enabled=has_gaussian, seed=seed or 0)
    if has_gaussian:
        background["3dgs"]["asset"] = str(ply)
    else:
        background["3dgs"].pop("asset", None)
    hdr = background.get("hdr")
    if hdr and hdr.get("asset") and hdr.get("enabled", True):
        if "default_hdr" in profile and scene.get("light") is None:
            default = assets / profile["default_hdr"]
            hdr["asset"] = str(default.parent / (scene.get("hdr") or {}).get("asset", default.name))
        try:
            hdr["asset"] = str(resources.load_background("hdr", hdr["asset"]).path)
        except FileNotFoundError:
            # Keep the analytic lights when a scene-specific HDR is absent.
            hdr["enabled"] = False
    record = {"pool": str(Path(pool_path).resolve()), "task": task_name, "seed": seed,
              "scene_id": scene_id, "background_pose": gaussian["pose"],
              "catalog_version": pool["version"], "lighting_calibrated": scene.get("light") is not None,
              "table_candidates": list(available[scene_id]), "table_override": explicit_table,
              "excluded_table_candidates": excluded,
              "task_asset_mode": "per_env" if random_task_assets else "task_defaults",
              "bottle_asset_mode": "per_env" if any(spec["option"] == "bottle" for spec in profile["assets"]) else None,
              "task_options": deepcopy(options), "mobile_calibrated": bool(mobile)}
    return options, background, profile.get("env_spacing", pool["env_spacing"]), record


def select_scene(task_name, *, seed, task_options=None, pool_path=DEFAULT_TASK_CONFIG,
                 assets_root=None, scene_id=None, random_task_assets=False, num_envs=1, resources=None,
                 background_settings=None, episode_ids=None):
    """Entry-point composition may own a catalog; application callers can share one."""
    if resources is None:
        from roboevolve.scene.layout import ResourceManager
        with ResourceManager(assets_root=assets_root) as resources:
            return select_scene(task_name, seed=seed, task_options=task_options, pool_path=pool_path,
                scene_id=scene_id, random_task_assets=random_task_assets, num_envs=num_envs, resources=resources,
                background_settings=background_settings, episode_ids=episode_ids)
    return _select_scene(task_key(task_name), resources=resources, seed=seed, task_options=task_options,
        pool_path=pool_path, scene_id=scene_id, random_task_assets=random_task_assets, num_envs=num_envs,
        background_settings=background_settings, episode_ids=episode_ids)
