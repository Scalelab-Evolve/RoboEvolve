"""Run task Sessions and collect observations through RuntimeManager commands."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from concurrent.futures import Future
from functools import partial
from dataclasses import asdict
from importlib import import_module
from inspect import iscoroutinefunction, signature
from itertools import compress
from operator import itemgetter
from queue import SimpleQueue
from threading import Event, Thread

ALOHA_EXPERT = "script.collect_data:run_expert"


def _parse_visualizer(value):
    """Parse the small launcher-compatible visualizer CSV without importing Kit."""
    if value in (None, "", "none"):
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _add_launcher_args(parser):
    """Register Kit launcher flags while keeping the config entrypoint Kit-free.

    Importing ``isaaclab.app`` resolves the IsaacLab launcher and Newton/USD native
    bindings.  That import must happen after the RuntimeManager starts Kit, so the
    entrypoint only mirrors the launcher CLI surface here.
    """
    parser.add_argument("--livestream", type=int, default=-1, choices=(0, 1, 2))
    parser.add_argument("--xr", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--visualizer", "--viz", type=_parse_visualizer, default=[])
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--experience", type=str, default="")
    parser.add_argument("--deterministic", action="store_true", default=False)
    parser.add_argument("--kit_args", type=str, default="")
    parser.add_argument("--anim_recording_enabled", action="store_true")
    parser.add_argument("--anim_recording_start_time", type=float, default=0)
    parser.add_argument("--anim_recording_stop_time", type=float, default=10)
    parser.add_argument("--max_visible_envs", type=int, default=argparse.SUPPRESS)


def json_options(value):
    try:
        options = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not isinstance(options, dict):
        raise argparse.ArgumentTypeError("options must be a JSON object")
    return options


def build_parser():
    from script._collection.config import COLLECTION_PHYSICS, add_camera_mode

    parser = argparse.ArgumentParser(description=__doc__)
    add_camera_mode(parser)
    parser.add_argument("--diverse-assets", action="store_true",
                        help="Sample objects and desks from the selected task catalog")
    parser.add_argument("--renderer", choices=("isaac_rtx", "ovrtx", "lambdasim", "mujoco", "newton"))
    parser.add_argument("--config", type=Path, help="Runtime or collection YAML (default: the selected task category profile)")
    parser.add_argument("--dataset", help="Override dataset@data (base, hdf5, lerobo, or a custom variant)")
    parser.add_argument("--background", help="Override background@background (hdr or 3dgs)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override a nested config value")
    parser.add_argument("--task", help="Registered task name, e.g. supermarket.A_get_drink")
    parser.add_argument("--program", metavar="MODULE:FUNCTION",
                        help="Local controller called as function(task, session, **session_options). "
                             "The ten ALOHA tasks run their experts by default.")
    parser.add_argument("--task-options", type=json_options, default={})
    parser.add_argument("--session-options", type=json_options, default={})
    parser.add_argument("--debug", action="store_true", help="Pause at task checkpoints")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--env-spacing", type=float, help="Distance in meters between replicated env origins")
    parser.add_argument("--task-config", nargs="?", const="default",
                        help="Task/scene catalog (default or YAML path)")
    parser.add_argument("--num-scenes", type=int, default=argparse.SUPPRESS, help="Limit the number of ALOHA scene worlds")
    parser.add_argument("--scene-id", help="Choose one background ID within the task's scene pool")
    parser.add_argument("--random-task-assets", action="store_true", help="Sample object models per env; articulated models must share topology")
    parser.add_argument("--scheduling", choices=("sync", "async"), default=None,
                        help="Command barrier mode (default: TaskCfg.scheduling)")
    parser.add_argument("--planner-timeout", type=float, default=120.)
    parser.add_argument("--planner-backend", choices=("curobo_v2", "pink"))
    parser.add_argument("--planner-python", type=Path)
    parser.add_argument("--planner-batch-size", type=int,
                        help="Override the shared native IK/motion batch size")
    parser.add_argument("--planner-ik-batch-size", type=int,
                        help="Legacy alias when batch_size is absent; prefer --planner-batch-size")
    parser.add_argument("--trajectory-dir", type=Path)
    parser.add_argument("--record-through-completion", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep recording until the Session ends, including motion after an absorbing success check")
    parser.add_argument("--report", type=Path, help="Write task results and final state to JSON")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--physics", choices=COLLECTION_PHYSICS, default="physx")
    parser.add_argument("--physics-options", type=json_options, default={}, help="Selected backend configuration overrides")
    _add_launcher_args(parser)
    return parser


def _same_physics(left, right):
    from roboevolve.engine.physics import physics_backends
    return left == right or physics_backends.resolve(left) is physics_backends.resolve(right)


def parse_collection_args(argv=None):
    """Resolve YAML defaults, launcher defaults, CLI flags, then dot overrides."""
    from roboevolve.configs import CONFIG_ROOT, DEFAULT_COLLECT_CONFIG, compose_config, resolve_config
    from roboevolve.scene.background.background_manager import load_background_config
    from roboevolve.configs.task_runtime import ALOHA_SUITE, aloha_tasks, task_key, task_runtime_profile
    from omegaconf import OmegaConf

    parser = build_parser()
    baseline = vars(parser.parse_args([]))
    if root := os.getenv("ROBOEVOLVE_ASSETS"):
        baseline["layout_manager"] = {"assets_root": root}
    for action in parser._actions:
        action.default = argparse.SUPPRESS
    parser._defaults.clear()
    explicit = vars(parser.parse_args(argv))
    program = explicit.pop("program", None)
    baseline.pop("program")
    if program is not None:
        module, _, function = program.partition(":")
        if not all(part.isidentifier() for part in module.split(".")) or not function.isidentifier():
            parser.error("--program must be MODULE:FUNCTION")
    path = explicit.pop("config", None) or DEFAULT_COLLECT_CONFIG
    from script._collection.config import camera_size_overrides, collection_renderer, use_catalog_assets
    baseline.pop("camera_mode")
    baseline.pop("diverse_assets")
    diverse_assets = explicit.pop("diverse_assets", False)
    dotlist = camera_size_overrides(explicit.pop("camera_mode", None)) + explicit.pop("set", [])
    dataset = explicit.pop("dataset", None)
    background = explicit.pop("background", None)
    groups = {"dataset@data": dataset} if dataset is not None else {}
    if background is not None:
        groups["background@background"] = "3dgs" if background in ("hdr", "3dgs") else background
        groups["../../world/background@background"] = groups["background@background"]
        explicit["background"] = {"mode": "hdr" if background == "hdr" else "3dgs"}
    baseline.pop("config", None)
    baseline.pop("set", None)
    baseline.pop("dataset", None)
    baseline.pop("background", None)
    explicit = {key: str(value) if isinstance(value, Path) else value for key, value in explicit.items()}

    overrides = OmegaConf.merge(explicit, OmegaConf.from_dotlist(dotlist))
    task_name = overrides.get("task")
    path = Path(path).expanduser().resolve()
    suite = ALOHA_SUITE
    experts = aloha_tasks()
    # Support the pre-release CLI paths without shipping duplicate profiles.
    if path == suite.with_name("aloha-10tasks-v1.yml"):
        path = suite
    if path.parent in (suite.with_suffix(""), suite.with_name("aloha-10tasks-v1")):
        task_name = task_name or path.stem
        path = suite
    elif path == DEFAULT_COLLECT_CONFIG and task_key(task_name) in experts:
        path = suite
    if path == suite:
        # Keep the suite's HDF5 stream list when --dataset hdf5 is explicit.
        if dataset == "hdf5":
            groups.pop("dataset@data")
        config = compose_config(suite, base=baseline, group_overrides=groups)
        task_name = task_name or config.task
        key = task_key(task_name)
        if key not in experts or task_name not in (key, experts[key]):
            parser.error(f"{task_name} is not part of {suite.stem}")
        selected = compose_config(suite.with_suffix("") / f"{key}.yml", base=config)
        # Task-specific stream lists and video options apply only to HDF5.
        if config.data.datasets.frames.type != "hdf5":
            selected.data.datasets = config.data.datasets
        if dataset == "lerobo":
            sdk = CONFIG_ROOT.parent / ".cache/lerobot-env/bin/python"
            if sdk.is_file():
                selected.data.datasets.frames.options.python = str(sdk)
        physics = overrides.get("physics", selected.physics)
        if not _same_physics(physics, selected.physics):
            selected.pop("physics_options", None)
        # LambdaSim owns its particles. Other rigid backends use the Newton subsolvers.
        if selected.physics == "lambdasim" and physics != "lambdasim":
            options = selected.task_options
            if options.get("fluid_solver") == "lambdasim_df_sph":
                options.fluid_solver = "newton_implicit_mpm"
            if options.get("cloth_solver") == "verafiber_xpbd":
                options.cloth_solver = "newton_vbd"
                options.pop("solver_options", None)
                selected.pop("sim", None)
                selected.capture = config.capture
            if _same_physics(physics, "newton_mjwarp"):
                # Match the contact capacity of the rigid ALOHA scenes.
                selected.physics_options = {"solver_cfg": {"nconmax": 1024}}
                if options.get("cloth_solver") == "newton_vbd":
                    # Only the simulation mesh has static topology on all garments.
                    selected.physics_options.load_visual_shapes = False
    else:
        config = compose_config(DEFAULT_COLLECT_CONFIG, base=baseline, group_overrides=groups)
        if path == DEFAULT_COLLECT_CONFIG:
            profile = task_runtime_profile(task_name)
            selected = compose_config(CONFIG_ROOT / "runtime" / f"{profile}.yml") if profile else config
        else:
            selected = compose_config(path, base=config, group_overrides=groups)
    if "worlds" in selected:
        runtime = {key: selected[key] for key in ("worlds", "plugin_manager") if key in selected}
        selected = OmegaConf.merge(config, collection_options_from_runtime(
            resolve_config(runtime), use_datasets=dataset is None))
    if dataset == "lerobo" and selected.data.datasets.frames.type != "lerobot":
        from script._collection.config import use_lerobot_writer
        use_lerobot_writer(selected, task_name or selected.task)
    render_override = any(item.startswith("render.backend=") for item in dotlist)
    if path == suite:
        backend = overrides.get("renderer")
        if not backend and "render" in overrides:
            backend = OmegaConf.select(OmegaConf.merge(selected, overrides), "render.backend")
        if backend in ("ovrtx", "mujoco"):
            # Replace the Isaac RTX preset before applying backend-specific options.
            selected.render = compose_config(CONFIG_ROOT / f"world/render/{backend}.yml")
            if backend == "mujoco":
                selected.render.usd_textures = True
            render_override = True
    resolved = resolve_config(selected, explicit, dotlist)
    if diverse_assets:
        use_catalog_assets(resolved)
    if resolved.get("physics") == "lambdasim" and not resolved.get("renderer") and not render_override:
        resolved["renderer"] = "auto"
    resolved["renderer"] = collection_renderer(resolved)
    expert = experts.get(task_key(resolved["task"]))
    if expert and expert.startswith("mobile."):
        for dataset_cfg in resolved["data"]["datasets"].values():
            if dataset_cfg["type"] == "lerobot":
                options = dataset_cfg["options"]
                options["robot_type"] = resolved["task_options"]["robot_name"]
                dataset_cfg["keys"].extend(["robot/robot/chassis/command", "robot/robot/chassis/pose",
                                            "robot/robot/chassis/velocity"])
                options["feature_map"]["robot/robot/chassis/command"] = "action.chassis"
    apply_collection_cadence(resolved)
    background_source = resolved["background"]
    resolved["background"] = load_background_config(
        background_source, assets_root=resolved.get("layout_manager", {}).get("assets_root")
    )
    if resolved["trajectory_dir"] is not None:
        resolved["data"].update(enabled=True, path=resolved["trajectory_dir"])
    if resolved["headless"] and not resolved["visualizer"]:
        resolved["visualizer"] = "none"
    args = argparse.Namespace(**resolved)
    args.program = program or (ALOHA_EXPERT if expert else None)
    args.background_source = background_source
    for name in ("planner_python", "trajectory_dir", "report"):
        if getattr(args, name) is not None:
            setattr(args, name, Path(getattr(args, name)))
    args.resolved_config = resolved
    return args


def collection_options_from_runtime(config, *, use_datasets):
    """Use a single Runtime world as a collection profile."""
    world, = config["worlds"].values()
    planner = world.get("plugins", {}).get("tool.planner", {})
    options = {
        **world.get("launch", {}),
        **{key: world[key] for key in ("task", "seed", "episode_ids", "device", "task_options",
                                      "session_options", "background", "sensor", "render") if key in world},
        "num_envs": world["scene"]["num_envs"],
        "env_spacing": world["scene"]["env_spacing"],
        "planner_backend_options": planner.get("backend_options", {}),
    }
    if planner.get("backend"):
        options["planner_backend"] = planner["backend"]
    if planner.get("python"):
        options["planner_python"] = planner["python"]
    if use_datasets:
        datasets = config.get("plugin_manager", {}).get("module_options", {}).get("plugin.dataset", {}).get("datasets")
        if datasets:
            for spec in datasets.values():
                spec.get("options", {}).update(task="${task}")
            options["data"] = {"datasets": datasets}
    return options


def apply_collection_cadence(config):
    from roboevolve.configs.task_runtime import task_runtime_world

    task = config.get("task")
    world = task_runtime_world(task)
    if world:
        capture = config.setdefault("capture", {})
        data = config.setdefault("data", {})
        capture.update(physics_dt=world["sim"]["dt"], decimation=world["decimation"])
        capture["render_on_step"] = world["render_on_step"]
        data["every_n_steps"] = world["persistence"]["every_n_steps"]
        rate = 1 / (capture["physics_dt"] * capture["decimation"] * data["every_n_steps"])
        for spec in data.get("datasets", {}).values():
            if spec["type"] == "lerobot":
                spec.setdefault("options", {}).update(fps=round(rate))
            elif spec["type"] == "hdf5":
                spec.setdefault("options", {}).update(video_fps=rate)


def camera_backend_selection(physics, renderer, fast):
    if fast:
        if physics not in (None, "physx") or renderer not in (None, "mujoco"):
            raise ValueError("--fast requires --physics physx and --renderer mujoco")
        return "physx", "mujoco"
    return physics, renderer


def configs_from_yaml(config, *, instance_id, sensor=None, background=None):
    """Create RuntimeCfg/TaskCfg after YAML composition and CLI overrides."""
    from task.base_task import TaskCfg
    from roboevolve.runtime.runtime.runtime_manager import RuntimeCfg

    from copy import deepcopy

    values = deepcopy(dict(config))
    from script._collection.config import collection_renderer

    apply_collection_cadence(values)
    if values.get("renderer") == "auto":
        values["renderer"] = collection_renderer(values)
    launch = {key: value for key, value in values.items()
              if key not in {"resolved_config", "background_source", "data", "sensor", "background", "episode_ids"}}
    launch = {key: str(value) if isinstance(value, Path) else value for key, value in launch.items()}
    physics, renderer = camera_backend_selection(launch.get("physics"), launch.pop("renderer", None),
                                               launch.pop("fast", False))
    if physics is not None:
        launch["physics"] = physics
    if renderer is not None:
        launch["renderer"] = renderer
    if physics == "lambdasim":
        launch.pop("physics_options", None)
    backend_options = dict(values.get("planner_backend_options", {}))
    backend_options["options"] = {
        **dict(backend_options.get("options", {})),
        **{name: values[key] for name, key in (("batch_size", "planner_batch_size"),
            ("ik_batch_size", "planner_ik_batch_size")) if values.get(key) is not None},
    }
    planner = {"python": str(values["planner_python"]) if values.get("planner_python") else None,
               "timeout": values.get("planner_timeout", 120.), "backend_options": backend_options}
    if values.get("planner_backend"):
        planner["backend"] = values["planner_backend"]
    world = TaskCfg(instance_id=instance_id, task=values.get("task"), device=values.get("device") or "cuda:0",
                    seed=values.get("seed", 1234), episode_ids=values.get("episode_ids"), launch=launch, task_options=dict(values.get("task_options", {})),
                    session_options=dict(values.get("session_options", {})), debug=values.get("debug", False),
                    actor_manager=dict(values.get("actor_manager", {})),
                    layout_manager=dict(values.get("layout_manager", {})),
                    sensor_manager=dict(values.get("sensor_manager", {})),
                    sensor=sensor if sensor is not None else values.get("sensor", {}),
                    background=background if background is not None else values.get("background_source", values.get("background")),
                    task_config=values.get("task_config"), scene_id=values.get("scene_id"),
                    random_task_assets=values.get("random_task_assets", False),
                    plugins={"tool.planner": planner},
                    extras={"env_spacing": values.get("env_spacing"), "placement": values.get("placement"), "capture": values.get("capture", {})})
    world.scene["num_envs"] = values.get("num_envs", 1)
    if values.get("env_spacing") is not None:
        world.scene["env_spacing"] = values["env_spacing"]
    if values.get("scheduling") is not None:
        world.scheduling = values["scheduling"]
    if physics == "lambdasim":
        from roboevolve.engine.physics.lambdasim import LambdaSimPhysics
        world.sim.update(LambdaSimPhysics.simulation_options(values.get("sim"), values.get("physics_options") or {}))
    capture = values.get("capture", {})
    if capture.get("physics_dt") is not None:
        world.sim["dt"] = capture["physics_dt"]
    if capture.get("decimation") is not None:
        world.decimation = capture["decimation"]
        world.sim["render_interval"] = capture["decimation"]
    world.render = dict(values.get("render") or {"backend": "ovrtx"})
    if renderer is not None:
        if world.render.get("backend") == "ovrtx" and renderer != "ovrtx":
            world.render = {}
        world.render["backend"] = renderer
    world.render_on_step = capture.get("render_on_step", True)
    world.persistence = {
        'keys': list(dict.fromkeys(key for spec in values.get('data', {}).get('datasets', {}).values()
                                  for key in spec.get('keys', ()))),
        'every_n_steps': values.get('data', {}).get('every_n_steps', 1),
    }
    runtime = RuntimeCfg()
    # A resident collector can reuse the same RuntimeManager across task worlds.
    # Keep world services shared so planner/plugin service instances survive
    # world unload/reload within that manager.
    runtime.runtime_manager.share_world_services = True
    runtime.runtime_manager.device_capacity = max(1, int(values.get('runtime_capacity', 2)))
    runtime.plugin_manager.module_options['plugin.dataset'] = {
        'datasets': values.get('data', {}).get('datasets', {})}
    runtime.observation_manager.transfer = dict(values.get("data", {}).get("transfer", {}))
    return RuntimeCfg.from_config(runtime.to_config()), TaskCfg.from_config(world)


def prepare_session(manager, instance_id, task_name, cfg, *, task_options=None,
                    session_options=None, planner_options=None, sensor_config=None, background_config=None,
                    env_spacing=None, task_config=None, scene_id=None,
                    random_task_assets=False, physics_backend=None, configure_task=None,
                    task_cfg=None, plugin_manager=None):
    """Discover the task and register its declared dependencies after Kit startup."""
    from roboevolve.configs.task_runtime import aloha_tasks
    from task.registry import load_task, task_category

    if "." not in task_name:
        task_name = aloha_tasks().get(task_name, task_name)
    if task_config is None and task_category(task_name) == "autobio":
        task_config = "default"
    task = load_task(task_name, **(task_options or {}))
    plugins = plugin_manager if plugin_manager is not None else manager.plugin_manager
    if task_cfg is not None:
        from omegaconf import OmegaConf
        from roboevolve.utils.config import config_values
        from task.base_task import TaskCfg
        overrides = config_values(task_cfg)
        # Concrete tasks retain their tool/observation defaults unless the
        # startup declaration overrides the base TaskCfg defaults.
        defaults = config_values(TaskCfg())
        for name in ("tools", "observation_keys", "scheduling"):
            if overrides.get(name) == defaults[name]:
                overrides.pop(name, None)
        if overrides.get("decimation") is None:
            overrides.pop("decimation", None)
        task.cfg = OmegaConf.merge(task.cfg, overrides)
    from plugin.randomizer.architecture import SceneRecipe
    task.scene_selection = None
    task.scene_recipe = SceneRecipe(task_name, dict(task_options or {}),
        shared_table=physics_backend in ("mujoco-autobio", "mujoco_autobio"),
        catalog=str(task_config) if task_config is not None else None,
        scene_id=scene_id, random_task_assets=random_task_assets,
        background=dict(background_config) if background_config is not None else None,
        placement=config_values(task_cfg.extras.get('placement')) if task_cfg is not None and task_cfg.extras.get('placement') is not None else None,
        capture=config_values(task_cfg.extras.get('capture', {})) if task_cfg is not None else {})
    required = getattr(task.cfg, "physics", "physx")
    if physics_backend is not None:
        if required and required != "physx" and not _same_physics(physics_backend, required):
            raise ValueError(f"{task_name} requires --physics {required}; received {physics_backend}")
        task.cfg.launch["physics"] = physics_backend
    task.configure_world(cfg)
    if task_cfg is not None:
        from roboevolve.configs import decode_isaaclab_cfg
        if task_cfg.sim:
            cfg.sim = decode_isaaclab_cfg(config_values(task_cfg.sim), template=cfg.sim)
        if task_cfg.decimation is not None:
            cfg.decimation = task_cfg.decimation
            if "render_interval" not in task_cfg.sim:
                cfg.sim.render_interval = cfg.decimation
        if hasattr(task.cfg, "physics_dt"):
            task.cfg.physics_dt = float(cfg.sim.dt)
        task.cfg.decimation = cfg.decimation
    if env_spacing is not None:
        import math
        if not math.isfinite(env_spacing) or env_spacing <= 0:
            raise ValueError("env_spacing must be a finite positive distance in meters")
        cfg.scene.env_spacing = env_spacing
    from script.collection_scene import configure_collection_scene
    configure_collection_scene(task, cfg, sensor_config=sensor_config, background_config=background_config)
    # Runtime presets are applied before this final, owner-local recording choice.
    if (getattr(cfg, "render", {}).get("backend") == "ovrtx" and cfg.render.get("pipeline", True)
            and task_cfg is not None and task_cfg.launch.get("headless", False)):
        cfg.render_on_step = False
    if configure_task is not None:
        configure_task(task, cfg)
    bound = []
    def bind_session(world):
        bound.append(task.create_session(world, **(session_options or {})))
    task.env_builder.on_world_created = bind_session
    task._explicit_env_spacing = env_spacing is not None
    world = manager.create_world(instance_id, cfg, task, **(
        {"world_id": task_cfg.world_id} if task_cfg is not None and task_cfg.world_id else {}))
    if task.scene_selection is not None:
        task.scene_selection['env_spacing'] = cfg.scene.env_spacing
        task.scene_selection['actors'] = {actor.name: [str(p) for p in actor.resource_paths]
                                         for actor in task.actor_cfgs if actor.resource_paths}
    task.register_check(plugins, world_id=world.world_id, env_nums=cfg.scene.num_envs)
    session = bound[0]
    task.bind_observations(session, world)
    if session.world_id != world.world_id or not session.observation_keys:
        raise ValueError("Task Session must select its World and explicit observation fields")
    from omegaconf import OmegaConf
    module_cfg = OmegaConf.merge(getattr(task.cfg, "plugins", {}),
        {"tool.planner": dict(planner_options)} if planner_options is not None else {})
    plugins.load_modules(task.cfg.tools, cfg=module_cfg)
    if task_cfg is not None:
        plugins.load_modules(tuple(module_cfg), cfg=module_cfg)
    return task, session


def check_step_callback(manager, instance_id, *, plugin_manager=None, final_env_ids=None):
    """Application-owned check progression after each published simulation state."""
    from plugin.check import CheckManager
    from roboevolve.interface import Reset, Wait

    plugins = plugin_manager if plugin_manager is not None else manager.plugin_manager
    checks = CheckManager.load(plugins)
    world = manager.runtimes[instance_id].world

    def step_checks(command):
        if world.world_id not in checks.world_ids:
            return
        # A reset publishes a new world revision without advancing other environments.
        args = {"world_id": world.world_id}
        if isinstance(command, Reset):
            selected = command.selected_env_ids
            if selected == ():
                return
            args["env_ids"] = selected
        observations = manager.observation_manager
        observation = observations.create_observation(world_ids=(world.world_id,))
        observation = observations.restricted_observation(
            world_id=world.world_id, consumer="check", observation=observation)
        observation = observation.with_metadata({
            "world_id": world.world_id, "revision": observations.revision(world.world_id),
            "physics_step": world.state.physics_step_count})
        # A shared control frame can contain both active and submitting lanes.
        # Each row uses exactly one check path for this revision.
        finishing = final_env_ids() if final_env_ids and not isinstance(command, Reset) else ()
        if finishing:
            active = tuple(i for i in range(world.cfg.scene.num_envs) if i not in finishing)
            if active:
                plugins.invoke("check.step", {**args, "env_ids": active}, observation)
            plugins.invoke("check.finish_step", {**args, "env_ids": finishing}, observation)
        else:
            operation = "check.finish_step" if isinstance(command, Wait) and command.final else "check.step"
            plugins.invoke(operation, args, observation)

    return step_checks


def run_expert(task, session, **options):
    """Run the selected task's expert through the collector program interface."""
    return task.run_episode(session, **options)


def execute_session(manager, instance_id, task, session, *, on_frame=None, on_motion=None, allowed_interactions=None,
                    program=None, stop_event=None, batch=False, scheduled=None, on_suspended=None, on_idle=None,
                    on_state=None, terminate_failed_envs=False, on_env_failed=None, on_env_completed=None, result_context=None,
                    plugin_manager=None, shuffle=False, lazy_observations=False, final_hold=False):
    """Own the interpreter and Session worker; Kit consumes commands on this thread."""
    from roboevolve.runtime.session import SessionInterpreter
    from plugin.skill.debug_frames import FrameRenderer

    from plugin.randomizer import RandomPose
    plugins = plugin_manager if plugin_manager is not None else manager.plugin_manager
    # Navigation streams one target per control tick until measured arrival.
    navigating = set()

    def action(command):
        if command.duration == 1 and "chassis" in command.control_groups:
            for env in command.envs:
                if env not in navigating:
                    on_motion(env, 1)
                    navigating.add(env)
        else:
            for env in command.envs:
                on_motion(env, 1)
                on_motion(env, command.duration)

    def tool_end(envs):
        for env in navigating.intersection(envs):
            navigating.remove(env)
            notify(env, motion_end=True)

    interpreter = SessionInterpreter(plugins, placement_types=(RandomPose,),
        on_action=action if on_motion else None, on_tool_end=tool_end if on_motion else None)
    if scheduled is None and program is None:
        scheduled = True
    # The expert runs on the interpreter thread. Read its exact final camera and
    # joint state on the Kit thread before allowing a peer to advance physics.
    finishes = SimpleQueue()
    owner_closed = Event()

    def notify(env, *, motion_end=False):
        reply = Future()
        finishes.put((env, motion_end, reply))
        if not owner_closed.is_set():
            reply.result()

    def service_finishes():
        while not finishes.empty():
            env, motion_end, reply = finishes.get()
            if owner_closed.is_set():
                reply.cancel()
            else:
                try:
                    if motion_end:
                        on_motion(env, 0)
                    else:
                        on_env_completed(env)
                except BaseException as exc:
                    reply.set_exception(exc)
                    raise
                reply.set_result(None)

    def idle():
        service_finishes()
        if on_idle is not None:
            on_idle()

    if on_env_completed is not None:
        expert = program
        if iscoroutinefunction(expert):
            async def program(env_session, **options):
                result = await expert(env_session, **options)
                notify(env_session.env_id)
                return result
        else:
            def program(env_session, **options):
                result = expert(env_session, **options)
                notify(env_session.env_id)
                return result
    frames = FrameRenderer(on_state if on_state is not None else check_step_callback(manager, instance_id, plugin_manager=plugins))
    observation = manager.open_commands(instance_id,
                                        observation_keys=session.observation_patterns or session.observation_keys,
                                        on_frame=on_frame, allowed_interactions=allowed_interactions,
                                        on_draw_frames=frames, on_idle=idle if on_env_completed or on_motion else on_idle,
                                        on_state=frames.state_changed,
                                        **({"lazy_observations": True} if lazy_observations else {}))
    completed = Future()

    def interpret_session():
        try:
            result = interpreter.execute(
                session, observation=observation,
                submit=partial(manager.submit, instance_id=instance_id),
                initialize=partial(task.execute_reset_session, shuffle=True) if shuffle else task.execute_reset_session,
                program=task.run_episode if program is None else program,
                batch=batch and program is not None,
                scheduled=scheduled, on_suspended=on_suspended,
                terminate_failed_envs=terminate_failed_envs, on_env_failed=on_env_failed)
            if final_hold and result.get("status") == "completed":
                from roboevolve.interface import Wait

                states = result.get("env_states", {})
                if not states or "completed" in states.values():
                    # The scheduler has joined all controllers. Hold their targets once
                    # for the whole world, keeping failed rows out of the recording.
                    cfg = manager.runtimes[instance_id].world.cfg
                    steps = round(1 / (float(cfg.sim.dt) * int(cfg.decimation)))
                    result["observation"] = manager.submit(Wait(steps, final=True), instance_id=instance_id)
                    result["final_check_steps"] = steps
            completed.set_result(result)
        except BaseException as exc:
            completed.set_exception(exc)
        finally:
            manager.close_commands(instance_id)

    worker = Thread(target=interpret_session, name="session-interpreter", daemon=True)
    worker.start()
    try:
        manager.serve_commands(instance_id)
        result = completed.result()
        if result_context is not None:
            result_context.update(result)
        return result
    except BaseException as exc:
        # Snapshot the scheduler itself: native WorldBatchError can wrap the
        # original signal before the worker has unwound or annotated it.
        context = (interpreter.scheduler.snapshot(interrupted=True)
                   if interpreter.scheduler is not None else interpreter.session_result)
        exc.session_result = context
        if result_context is not None:
            result_context.update(context)
        raise
    finally:
        if stop_event is not None:
            stop_event.set()
        manager.close_commands(instance_id)
        owner_closed.set()
        service_finishes()
        worker.join(timeout=1.)


def episode_outcomes(rows, session, *, result=None, checks=None, error=None, cancelled=False, checks_available=True):
    """Associate final task results with saved identities, not batch positions."""
    result, checks = result or {}, checks or {}
    positions = {env: index for index, env in enumerate(session.env_ids)}
    outcomes = []
    for row in rows:
        if row["world_id"] != session.world_id or row["env_id"] not in positions:
            continue
        index = positions[row["env_id"]]
        env = row["env_id"]
        states, errors = result.get("env_states", {}), result.get("env_errors", {})
        fallback = "incomplete" if error is not None or cancelled else result.get("status", "incomplete")
        state = states.get(env, states.get(str(env), fallback))
        env_error = errors.get(env, errors.get(str(env)))
        passed = checks_available and all(bool(check.success[index]) for check in checks.values())
        success = env_error is None and state == "completed" and passed
        if env_error is not None or state in ("failed", "error"):
            outcome = "error"
        elif state == "completed":
            outcome = "success" if success else "failed" if checks_available else "unknown"
        elif state == "suspended":
            outcome = "suspended"
        elif cancelled:
            outcome = "cancelled"
        elif error is not None or state == "interrupted":
            outcome = "interrupted"
        else:
            outcome = state
        label = {**row, "success": success, "outcome": outcome, "session_state": state,
                 "checks": {name: {"state": check.task_state[index], "success": bool(check.success[index]),
                                   "progress": float(check.progress[index])}
                            for name, check in checks.items()}}
        if outcome == "error":
            label["error"] = env_error.get("message", str(env_error)) if isinstance(env_error, dict) else str(env_error or error or "Environment failed")
        elif outcome in ("interrupted", "cancelled") and error is not None:
            label["interruption_reason"] = error
        outcomes.append(label)
    return outcomes


def run(args, *, owner=None):
    from script.collection_worlds import scene_args
    from script.session_recording import atomic_write
    from plugin.perception.perception_manager import PerceptionManager
    from roboevolve.runtime import RuntimeManager

    worlds = scene_args(args)
    if len(worlds) == 1:
        return _record_world(worlds[0], owner=owner)

    root = Path(args.trajectory_dir or args.data['path'])
    summary = dict(task=args.task, num_envs=args.num_envs, scenes={}, episodes=[], success=False)
    own = owner is None
    if own:
        cfg, _ = configs_from_yaml(args.resolved_config, instance_id='collector')
        owner = RuntimeManager(cfg=cfg, perception_manager=PerceptionManager())
    try:
        for child in worlds:
            _record_world(child, owner=owner)
            path = child.trajectory_dir / 'metadata.json'
            record = json.loads(path.read_text())
            room = child.scene_id
            summary['scenes'][room] = dict(num_envs=child.num_envs, seed=child.seed,
                success=record['success'], metadata=str(path.relative_to(root)))
            summary['episodes'].extend(dict(row, scene_id=room) for row in record['episodes'])
            summary['success'] = len(summary['scenes']) == len(worlds) and all(
                scene['success'] for scene in summary['scenes'].values())
            data = json.dumps(summary, ensure_ascii=False, indent=2).encode()
            atomic_write(root / 'metadata.json', data)
            if args.report:
                atomic_write(args.report, data)
    finally:
        if own:
            owner.close()


def _record_world(args, *, owner=None):
    from script.session_recording import SessionRecording
    recorder = SessionRecording(args.trajectory_dir or args.data['path'],
                                max_pending=args.data.get('max_pending', 4))
    try:
        with recorder.logging():
            try:
                return _run(args, recorder, owner=owner)
            except BaseException as exc:
                import traceback
                traceback.print_exc()
                recorder.metadata.setdefault('error', str(exc))
                recorder.metadata['status'] = 'cancelled' if isinstance(exc, KeyboardInterrupt) else 'error'
                recorder.write_metadata()
                raise
    finally:
        recorder.close()


def _rtx_settings():
    # A standalone LambdaSim renderer does not load Kit.
    try:
        import carb
    except ImportError:
        return {}
    settings = carb.settings.get_settings()
    return {key: settings.get(key) for key in (
        "/rtx/rendermode", "/rtx/post/aa/op", "/rtx/post/dlss/execMode",
        "/rtx/directLighting/sampledLighting/samplesPerPixel", "/rtx-transient/dldenoiser/enabled")}


def _run(args, recorder, *, owner=None):
    from plugin.perception.perception_manager import PerceptionManager
    from roboevolve.runtime import RuntimeManager, RuntimeCancelled
    from script.collection_worlds import episode_context
    from roboevolve.utils.config import config_values

    instance_id = getattr(args, "resolved_config", vars(args)).get("runtime_instance_id", "collector")
    runtime_cfg, world_cfg = configs_from_yaml(getattr(args, "resolved_config", vars(args)), instance_id=instance_id)
    world_cfg.persistence.every_n_steps = args.data['every_n_steps']
    recorder.configure(runtime_cfg, {'collector': world_cfg})
    owns_owner = owner is None
    owner = owner if owner is not None else RuntimeManager(cfg=runtime_cfg, perception_manager=PerceptionManager())
    manager = owner
    save_data = False
    result, checks = None, {}
    result_context, terminal_episodes = {}, {}
    failed_envs = set()
    task, session = None, None
    history = []
    report = {"task": args.task, "success": False, "num_envs": args.num_envs}
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate(signum, frame):
        # Use the existing interruption/finalization path instead of the OS's
        # default immediate exit, which leaves MP4 containers without an index.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        report.update(cancelled=True, error="SIGTERM")
        raise KeyboardInterrupt("SIGTERM")

    signal.signal(signal.SIGTERM, terminate)
    try:
        world_cfg.instance_id = instance_id
        manager = (owner.launch_world(world_cfg) if owns_owner else
                   owner.launch_world(world_cfg, reuse_runtime=True))
        session = (manager.sessions[instance_id] if hasattr(manager, "sessions")
                  else manager.application.session)
        task = getattr(session, "task", getattr(getattr(manager, "application", None), "task", None))
        world = manager.runtimes[instance_id].world
        cfg = world.cfg
        capture = args.resolved_config.get("capture", {})
        command_options = {}
        if capture.get('allowed_interactions') is not None:
            from roboevolve import interface
            names = capture['allowed_interactions']
            if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
                raise ValueError('capture.allowed_interactions must list Interaction class names')
            allowed = tuple(getattr(interface, name) for name in names)
            if not all(isinstance(cls, type) and issubclass(cls, interface.Interaction) for cls in allowed):
                raise ValueError('Capture permissions must name Interaction classes')
            command_options['allowed_interactions'] = allowed
        if args.scheduling is not None:
            session.scheduling = args.scheduling
        report["env_spacing"] = cfg.scene.env_spacing
        report.update(episode_context(task, args.seed))
        if hasattr(task, "episode_ids"):
            report["layout_episode_ids"] = list(task.episode_ids)
        if task.scene_selection is not None:
            report["scene_selection"] = task.scene_selection
        # Load user code only after the simulator has initialized its bindings.
        expert = args.program == ALOHA_EXPERT
        program = task.run_episode
        if args.program and not expert:
            module, function = args.program.split(":")
            program = partial(getattr(import_module(module), function), task)
        arguments = signature(program).bind(session, **session.arguments)
        arguments.apply_defaults()
        if args.data["enabled"]:
            import torch
            config = dict(args.resolved_config)
            config["scheduling"] = session.scheduling
            if task.scene_selection is not None:
                config["scene_selection"] = task.scene_selection
            config["effective"] = {
                "world_id": session.world_id,
                "env_spacing": cfg.scene.env_spacing,
                "control_dt": float(world.cfg.sim.dt) * int(world.cfg.decimation),
                "device": str(world.device),
                "physics_backend": type(world.cfg.sim.physics).__module__ + "." + type(world.cfg.sim.physics).__name__,
                "physics_solver": type(getattr(world.cfg.sim.physics, "solver_cfg", world.cfg.sim.physics)).__name__,
                "rtx_settings": _rtx_settings(),
                "session_observation_keys": list(session.observation_keys),
                "session_arguments": {key: value for key, value in arguments.arguments.items() if value is not session},
                "task": config_values(task.cfg),
            }
            from plugin.dataset.aloha_validation import TRAINING_ROBOTS
            from plugin.dataset.common.loading import dataset_class
            import math
            from copy import deepcopy
            specs = deepcopy(config['data']['datasets'])
            for spec in specs.values():
                if expert and spec["type"] == "hdf5" and task.robot_name in TRAINING_ROBOTS:
                    spec.setdefault("options", {})["training_robot"] = task.robot_name
                spec['options'] = dataset_class(spec['type']).resolve_options(spec.get('options', {}))
                if 'directory' in spec['options']:
                    spec['options']['directory'] = '.'
                if 'video_fps' in spec['options']:
                    spec['options']['video_fps'] = 1 / (config['effective']['control_dt'] * world_cfg.persistence.every_n_steps)
                if 'fps' in spec['options']:
                    rate = 1 / (config['effective']['control_dt'] * world_cfg.persistence.every_n_steps)
                    fps = spec['options']['fps'] or round(rate)
                    if not math.isclose(fps, rate, rel_tol=1e-6):
                        raise ValueError('Dataset fps must match WorldCfg persistence cadence')
                    spec['options']['fps'] = fps
            runtime_cfg.plugin_manager.module_options['plugin.dataset'] = {'datasets': specs}
            # Configuration is runtime data; only this script owns persistence.
            owner.cfg.plugin_manager.module_options['plugin.dataset'] = {'datasets': specs}
            actual_world = getattr(owner, 'world_configs', {}).get(instance_id, world_cfg)
            actual_world.persistence = world_cfg.persistence
            recorder.configure(runtime_cfg, {'collector': actual_world})
            recorder.prepare(available_keys={'collector': manager.observation_manager.available_keys(world_ids=(session.world_id,))},
                             dataset_specs=specs, save_depth=args.data.get('save_depth', not expert),
                             control_dt={'collector': config['effective']['control_dt']})
            actual_world.persistence = recorder.worlds['collector']['persistence']
            if hasattr(owner, 'configuration_snapshot'):
                recorder.sync(owner)
            save_data = True
            if hasattr(getattr(world, "sensor_manager", None), "submit_rgb") and hasattr(recorder, "camera_sources"):
                recorder.camera_sources[session.world_id] = world.sensor_manager
                if cfg.render.get("backend") == "ovrtx" and cfg.render.get("pipeline", True):
                    command_options["lazy_observations"] = True
            observation = manager.observation_manager.create_observation(world_ids=(session.world_id,))
            recording_mask = torch.ones(cfg.scene.num_envs, dtype=torch.bool)
            recorded_episodes = torch.full((cfg.scene.num_envs,), -1, dtype=torch.long)
            last_saved = torch.full_like(recorded_episodes, -1)
            successful = torch.zeros_like(recording_mask)
            check_failed = torch.zeros_like(recording_mask)
            early_failure_states = getattr(task, "early_failure_states", ()) if expert else ()
            checked_envs = torch.as_tensor(session.env_ids, dtype=torch.long)
        rows = manager.observation_manager.frame_metadata(world_ids=(session.world_id,))["rows"]

        def fail_episode(env, context):
            failed_envs.add(env)
            failure = context["failures"].get(env)
            detail = {**context["env_context"][env],
                      "planning_failures": list(failure.failures) if failure is not None else []}
            error = context.get("env_errors", {}).get(env)
            if error is not None:
                detail["error"] = error
            if task.check is not None:
                checked = manager.plugin_manager.invoke("check.result", {
                    "world_id": session.world_id, "env_ids": session.env_ids, "name": task.check.name})
                detail["task_stage"] = checked.task_state[session.env_ids.index(env)]
            for row in rows:
                if row["env_id"] == env and (row["world_id"], env, row["episode_id"]) not in terminal_episodes:
                    label = {**row, "success": False, "outcome": "failed", "session_state": "failed",
                             "failure": detail}
                    terminal_episodes[(row["world_id"], env, row["episode_id"])] = label
                    if save_data:
                        recorder.record_outcomes([label])

        language_by_episode = {}

        def save_rows(selected, metadata, label):
            selected = [dict(row) for row in selected]
            for row in selected:
                env = row["env_id"]
                if expert:
                    identity = (row["world_id"], env, row["episode_id"])
                    if identity not in language_by_episode:
                        choices = task.episode_descriptions(args.seed, env, row["episode_id"])
                        language_by_episode[identity] = choices
                        row["instructions"] = list(choices)
                    row["instruction"] = language_by_episode[identity][0]
                elif hasattr(task, "instruction"):
                    row["instruction"] = task.instruction(env)
                if hasattr(task, "episode_ids"):
                    row["layout_episode_id"] = task.episode_ids[env]
            recorder.save(observation, metadata={**metadata, 'rows': selected, 'label': label},
                          bindings={session.world_id: 'collector'})
            return selected

        through_completion = getattr(args, "record_through_completion", True)
        motion_frames = {}

        def motion(env, offset):
            if offset:
                motion_frames.setdefault(len(history) + offset, set()).add(env)
                return
            # Closed-loop navigation has no known duration. Its last tick is
            # still the current observation while the scheduler is at the barrier.
            if recording_mask[env] and env not in failed_envs and last_saved[env] != len(history):
                metadata = manager.observation_manager.frame_metadata(world_ids=(session.world_id,))
                row = next(row for row in metadata["rows"] if row["env_id"] == env)
                save_rows([row], metadata, "navigation_end")
                last_saved[env] = len(history)

        def finish_episode(env):
            metadata = manager.observation_manager.frame_metadata(world_ids=(session.world_id,))
            row = next(row for row in metadata['rows'] if row['env_id'] == env)
            if (row['world_id'], env, row['episode_id']) in terminal_episodes:
                return
            checks = {} if task.check is None else {task.check.name: manager.plugin_manager.invoke(
                'check.result', {'world_id': session.world_id, 'env_ids': session.env_ids, 'name': task.check.name})}
            if last_saved[env] != len(history) or recorded_episodes[env] != row['episode_id']:
                save_rows([row], metadata, 'expert_completed')
            recorded_episodes[env], recording_mask[env] = row['episode_id'], False
            label, = episode_outcomes([row], session, result={'env_states': {env: 'completed'}}, checks=checks)
            terminal_episodes[(row['world_id'], env, row['episode_id'])] = label
            recorder.record_outcomes([label])

        def record(label):
            nonlocal rows
            # Kit callbacks can catch the signal's exception; cancel again at
            # the collector boundary before accepting another published frame.
            if report.get("cancelled"):
                raise KeyboardInterrupt(report["error"])
            # Manager/Runtime invoke this on the native owner thread after publication.
            history.append(label)
            if save_data:
                metadata = manager.observation_manager.frame_metadata(world_ids=(session.world_id,))
                rows = metadata["rows"]
                env_ids = torch.tensor(tuple(map(itemgetter("env_id"), rows)), dtype=torch.long)
                episodes = torch.tensor(tuple(map(itemgetter("episode_id"), rows)), dtype=torch.long)
                active = (recording_mask[env_ids] | recorded_episodes[env_ids].ne(episodes))
                active &= ~torch.isin(env_ids, torch.tensor(tuple(failed_envs), dtype=torch.long))
                track_check = task.check is not None and (expert or not through_completion)
                if track_check:
                    checked = manager.plugin_manager.invoke("check.result", {
                        "world_id": session.world_id, "env_ids": session.env_ids, "name": task.check.name})
                    terminated = torch.as_tensor(checked.terminated, dtype=torch.bool, device="cpu")
                    successful[checked_envs] = torch.as_tensor(checked.success, device="cpu") & terminated
                    if early_failure_states:
                        check_failed[checked_envs] = terminated & torch.tensor([
                            failed and stage in early_failure_states for failed, stage in zip(checked.failure, checked.task_state)
                        ], dtype=torch.bool, device="cpu")
                if hasattr(owner, 'configuration_snapshot'):
                    recorder.sync(owner)
                recorder.progress(checks=({task.check.name: asdict(checked)} if track_check else {}),
                                  rows=rows, states=metadata['worlds'], check_env_ids=session.env_ids)
                # Always retain the first terminal failure frame, even between normal samples.
                sample_due = (len(history)-1) % args.data["every_n_steps"] == 0
                terminal = check_failed[env_ids] | (successful[env_ids] & (not through_completion))
                boundary = motion_frames.pop(len(history), ())
                save_mask = active & (sample_due | terminal)
                if boundary:
                    save_mask |= active & torch.isin(env_ids, torch.tensor(tuple(boundary)))
                recording_mask[env_ids] = active & ~terminal
                recorded_episodes[env_ids] = episodes
                if not save_mask.any():
                    return
                selected = save_rows(list(compress(rows, save_mask.tolist())), metadata, label)
                last_saved[env_ids[save_mask]] = len(history)
                if (active & terminal).any():
                    outcomes = []
                    for row in selected:
                        env = row['env_id']
                        if check_failed[env]:
                            outcome = {**row, 'success': False, 'outcome': 'failed', 'session_state': 'failed',
                                       'failure': {'task_stage': checked.task_state[session.env_ids.index(env)]}}
                            terminal_episodes[(row['world_id'], env, row['episode_id'])] = outcome
                            outcomes.append(outcome)
                        elif successful[env] and not through_completion:
                            outcomes.append({**row, 'success': True, 'outcome': 'success', 'session_state': 'completed'})
                    recorder.record_outcomes(outcomes)

        execution_options = dict(
            on_frame=record,
            program=program,
            scheduled=True,
            terminate_failed_envs=True,
            on_env_failed=fail_episode,
            result_context=result_context,
            on_motion=motion if save_data and expert else None,
            on_env_completed=finish_episode if save_data and expert and through_completion else None,
            final_hold=task.check is not None and through_completion and not expert,
            **command_options,
        )
        result = manager.execute_world(instance_id, **execution_options)
        if "final_check_steps" in result:
            report["final_check_steps"] = result["final_check_steps"]
        completed = result.get("status") == "completed"
        check = task.check
        checks = {} if check is None else {
            check.name: manager.plugin_manager.invoke("check.result", {
                "world_id": session.world_id, "env_ids": session.env_ids, "name": check.name})}
        task_success = all(all(value.success) for value in checks.values()) if checks else None
        report.update(success=completed and task_success is not False and not failed_envs,
                      session_completed=completed, task_success=task_success,
                      checks={name: asdict(value) for name, value in checks.items()}, steps=result["steps"],
                      env_states=result.get("env_states", {}),
                      planning_failures={str(env): list(failure.failures)
                          for env, failure in result.get('failures', {}).items()})
        if args.report:
            from roboevolve.observation.utils.storage import is_storable_key
            # Camera buffers belong in the dataset. Keep the numerical state
            # and camera calibration fields in the report.
            camera_buffers = {
                f"sensor/{name}/{field}"
                for name, sensor in world.sensor_manager.items()
                for field in (getattr(sensor.cfg, "data_types", None) or ())
                if field != "raw_intrinsic_matrices"
            }
            report_keys = tuple(key for key in session.observation_keys
                                if key not in camera_buffers and is_storable_key(key))
            # The command channel has closed. Read the final world on its owner thread.
            final = result["observation"]
            if command_options.get("lazy_observations"):
                final = manager.observation_manager.create_observation(
                    world_ids=(session.world_id,), allowed_keys=report_keys, admin=False)
            report["final_observation"] = {
                key: value.cpu().tolist()
                for key, value in final.read_many(report_keys).items()
            }
        print(f"[collect-data] task={args.task} {result.get('status', 'completed')} {result['steps']} calls", flush=True)
    except RuntimeCancelled as exc:
        report.update(cancelled=True, error=str(exc))
        print(f"[collect-data] cancelled: {exc}", flush=True)
    except KeyboardInterrupt as exc:
        report.update(cancelled=True, error=str(exc) or "KeyboardInterrupt")
        print(f"[collect-data] cancelled: {report['error']}; finalizing saved data", flush=True)
        raise
    except Exception as exc:
        report.setdefault("error", str(exc))
        raise
    finally:
        # A second TERM (or one arriving during normal finalization) must not
        # interrupt the writer queue, MP4 trailer, or report. SIGKILL still can.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            try:
                # A failed interpreter has no normal return. Read the last
                # published checks without advancing their state machines.
                if session is not None and task.check is not None and not checks:
                    try:
                        name = task.check.name
                        checks = {name: manager.plugin_manager.invoke("check.result", {
                            "world_id": session.world_id, "env_ids": session.env_ids, "name": name})}
                    except Exception as exc:
                        report["check_error"] = str(exc)
                report["checks"] = {name: asdict(value) for name, value in checks.items()}
                result = result or result_context
                if result:
                    report.update(steps=result["steps"], env_states=result.get("env_states", {}),
                        env_states_before_error=result.get("env_states_before_error", {}),
                        env_context=result.get("env_context", {}),
                        error_env_ids=result.get("error_env_ids", ()), env_errors=result.get("env_errors", {}),
                        planning_failures={str(env): list(failure.failures)
                            for env, failure in result.get("failures", {}).items()})
                if save_data:
                    rows = manager.observation_manager.frame_metadata(world_ids=(session.world_id,))["rows"]
                    report["episodes"] = episode_outcomes(rows, session, result=result, checks=checks,
                        error=report.get("error"), cancelled=report.get("cancelled", False),
                        checks_available="check_error" not in report)
                    report["episodes"] = [
                        {**row, **terminal_episodes.get((row["world_id"], row["env_id"], row["episode_id"]), {})}
                        for row in report["episodes"]]
                if hasattr(owner, 'configuration_snapshot'):
                    recorder.sync(owner)
                recorder.finish(report)
            except Exception as exc:
                report.update(success=False, export_error=str(exc))
                recorder.metadata.update(status='error', export_error=str(exc))
                recorder.write_metadata()
                raise
            finally:
                if args.report:
                    args.report.parent.mkdir(parents=True, exist_ok=True)
                    report["history"] = history
                    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        finally:
            try:
                try:
                    recorder.capture_service_logs(owner)
                finally:
                    if owns_owner:
                        owner.close()
                    elif instance_id in owner.runtimes:
                        owner.unload_world(instance_id)
            finally:
                signal.signal(signal.SIGTERM, previous_sigterm)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("batch", "parallel"):
        from script._collection.batch import main as run_batch
        return run_batch(argv[1:], parallel=argv[0] == "parallel")
    args = parse_collection_args(argv[1:] if argv[:1] == ["run"] else argv)
    for name in ("num_envs", "planner_timeout", "planner_batch_size", "planner_ik_batch_size"):
        if getattr(args, name) is not None and getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.headless:
        if args.visualizer not in (None, "none", []):
            raise ValueError("--headless cannot be combined with a GUI visualizer")
        args.visualizer = "none"
    elif args.visualizer is None:
        args.visualizer = "kit"
    if args.debug:
        if args.headless or "kit" not in args.visualizer:
            raise ValueError("debugging requires the kit visualizer")
    args.resolved_config["visualizer"] = args.visualizer
    run(args)


if __name__ == "__main__":
    raise SystemExit(main())
