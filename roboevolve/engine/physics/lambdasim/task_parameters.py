"""Resolve LambdaSim-only world parameters once, after architecture and before compilation."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
import math
import re

from roboevolve.configs import read_config

from .config import load_lambdasim_defaults


_ROOT = Path(__file__).resolve().parent
_ROBOT_FIELDS = {
    "base_mass", "base_inertia_diag", "disable_gravity", "self_collision",
    "disabled_collision_links", "joint_stiffness", "joint_damping", "joint_max_force",
    "joint_armature", "joint_passive_damping", "gripper_stiffness", "gripper_damping",
    "gripper_max_force", "gripper_armature", "gripper_passive_damping",
    "chassis_deadband",
}
_CONTACT_FIELDS = {"condim", "friction", "contact_ke", "contact_kd", "solref", "solimp"}
_ACTOR_DRIVE_FIELDS = {"stiffness", "damping", "friction", "dynamic_friction", "effort_limit", "effort_limit_sim"}
_SECTIONS = {"solver_cfg", "robot_overrides", "actor_joint_overrides", "contact_cfg", "contact_rules",
             "ground_plane", "apply_rigid_mass", "joint_stop_calibration", "timing_override"}


def _check_keys(values, allowed, path):
    if not isinstance(values, Mapping):
        raise TypeError(f"{path} must be a mapping")
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown {path} fields: {sorted(unknown)}")


def _merge(*layers):
    """Mappings merge by leaf. Lists and scalars (including zero and False) replace."""
    result = {}
    for layer in layers:
        for key, value in layer.items():
            if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
                result[key] = _merge(result[key], value)
            else:
                result[key] = deepcopy(value)
    return result


def _file(section, name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name):
        raise ValueError(f"Invalid LambdaSim {section} name: {name!r}")
    return _ROOT / section / f"{name}.yml"


def _task_patch(cfg):
    sim = cfg.sim
    enabled = sim.use_task_defaults
    profile = sim.task_profile
    if enabled is not None and type(enabled) is not bool:
        raise TypeError("sim.use_task_defaults must be a boolean")
    if enabled is False:
        return {}, {}, None
    path = _file("tasks", cfg.task_name) if cfg.task_name else None
    if path is None or not path.is_file():
        if enabled or profile:
            raise FileNotFoundError(f"No LambdaSim task defaults for {cfg.task_name!r}")
        return {}, {}, None
    doc = read_config(path)
    _check_keys(doc, {"enabled_by_default", "when", "sim", "profiles", "legacy_profiles"}, str(path))
    # Legacy launchers selected physics experiments through contact_cfg keys.
    # Resolve them only against the current task's declared aliases.
    if not profile:
        for key, aliases in doc.get("legacy_profiles", {}).items():
            value = sim.contact_cfg.get(key)
            if value:
                profile = aliases.get(str(value).lower())
                if not profile:
                    raise ValueError(f"{path}: unknown {key} value {value!r}")
                break
    if type(doc.get("enabled_by_default", True)) is not bool:
        raise TypeError(f"{path}: enabled_by_default must be a boolean")
    if not (profile or enabled or doc.get("enabled_by_default", True)):
        return {}, {}, None
    if profile and profile != "default":
        if profile not in doc.get("profiles", {}):
            raise ValueError(f"{path}: unknown task_profile {profile!r}")
        patch = doc["profiles"][profile]
    else:
        patch = doc["sim"]
    _check_keys(patch, _SECTIONS, f"{path}: sim")
    return patch, doc.get("when", {}), f"{path.name}:{profile or 'default'}"


def _resolve_robots(robots, when, task, explicit):
    _check_keys(when, {"robot", "robot_count"}, "when")
    if "robot_count" in when and len(robots) != when["robot_count"]:
        raise ValueError(f"Expected {when['robot_count']} robots, got {len(robots)}")
    if "robot" in when:
        guard = when["robot"]
        _check_keys(guard, {"name", "embodiment"}, "when.robot")
        if robots.get(guard["name"]) != guard["embodiment"]:
            raise ValueError(f"Expected robot {guard['name']!r} with embodiment {guard['embodiment']!r}")
    _check_keys(task, set(robots) | set(robots.values()), "sim.robot_overrides")
    for key, robot in task.items():
        _check_keys(robot, _ROBOT_FIELDS, f"sim.robot_overrides.{key}")
    if not task:
        return deepcopy(explicit)
    # Apply instance specificity *within* each layer so an explicit embodiment
    # setting can override a lower-priority instance default.
    return {
        name: _merge(task.get(kind, {}), task.get(name, {}), explicit.get(kind, {}), explicit.get(name, {}))
        for name, kind in robots.items()
    }


def _solver_flags(options):
    names = options.get("disableflags")
    if isinstance(names, list):
        import mujoco

        mask = 0
        for name in names:
            try:
                mask |= int(mujoco.mjtDisableBit.__members__[name])
            except (KeyError, TypeError) as error:
                raise ValueError(f"Unknown solver_cfg.disableflags value {name!r}") from error
        options["disableflags"] = mask


def resolve_task_parameters(cfg, robot_cfgs):
    """Resolve into the world's private copy. Never mutate a task, asset or cached YAML."""
    from lambdasim import MujocoBuildConfig, MujocoPhysicsOptions

    sim = cfg.sim
    defaults = load_lambdasim_defaults()
    patch, when, source = _task_patch(cfg)
    robots = {r.name: (r.metadata or {}).get("embodiment", "") for r in robot_cfgs}
    explicit = {key: getattr(sim, key) for key in sorted(_SECTIONS) if getattr(sim, key) not in ({}, None)}
    sim.robot_overrides = _resolve_robots(robots, when, patch.get("robot_overrides", {}), sim.robot_overrides)
    solver_keys = {f.name for cls in (MujocoBuildConfig, MujocoPhysicsOptions) for f in fields(cls)}
    for layer in (patch.get("solver_cfg", {}), sim.solver_cfg):
        _check_keys(layer, solver_keys | {"use_graph", "substep_count"}, "sim.solver_cfg")
    _check_keys(patch.get("contact_cfg", {}), _CONTACT_FIELDS, "sim.contact_cfg")
    sim.solver_cfg = _merge(defaults.get("solver", {}), patch.get("solver_cfg", {}), sim.solver_cfg)
    _solver_flags(sim.solver_cfg)
    substeps = sim.solver_cfg.get("substep_count", 1)
    if type(substeps) is not int or substeps <= 0:
        raise ValueError("sim.solver_cfg.substep_count must be a positive integer")
    if type(sim.solver_cfg.get("use_graph", True)) is not bool:
        raise TypeError("sim.solver_cfg.use_graph must be a boolean")
    sim.contact_cfg = _merge(defaults.get("contact", {}), patch.get("contact_cfg", {}), sim.contact_cfg)
    sim.contact_rules = _merge(patch.get("contact_rules", {}), sim.contact_rules)
    sim.actor_joint_overrides = _merge(patch.get("actor_joint_overrides", {}), sim.actor_joint_overrides)
    if sim.actor_joint_overrides:
        if not isinstance(sim.actor_joint_overrides, Mapping):
            raise TypeError("sim.actor_joint_overrides must be a mapping")
        for actor_name, drives in sim.actor_joint_overrides.items():
            if not isinstance(drives, Mapping):
                raise TypeError(f"sim.actor_joint_overrides.{actor_name} must be a mapping")
            for drv_name, drv_vals in drives.items():
                _check_keys(drv_vals, _ACTOR_DRIVE_FIELDS, f"sim.actor_joint_overrides.{actor_name}.{drv_name}")
    if sim.ground_plane is None:
        sim.ground_plane = patch.get("ground_plane", False)
    if type(sim.ground_plane) is not bool:
        raise TypeError("sim.ground_plane must be a boolean")
    if sim.apply_rigid_mass is None:
        sim.apply_rigid_mass = patch.get("apply_rigid_mass", False)
    if type(sim.apply_rigid_mass) is not bool:
        raise TypeError("sim.apply_rigid_mass must be a boolean")
    sim.timing_override = _merge(patch.get("timing_override", {}), sim.timing_override)
    _check_keys(sim.timing_override, {"dt", "decimation"}, "sim.timing_override")
    if sim.timing_override:
        dt = sim.timing_override.get("dt", sim.dt)
        n = sim.timing_override.get("decimation", cfg.decimation)
        if type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0 or type(n) is not int or n <= 0:
            raise ValueError("timing_override requires positive dt and integer decimation")
        sim.dt, cfg.decimation, sim.render_interval = float(dt), n, n

    calibration = sim.joint_stop_calibration or patch.get("joint_stop_calibration")
    stops = {}
    if calibration:
        values = read_config(_file("calibrations", calibration))
        name = values["robot"]
        if robots.get(name) != values["embodiment"] or not math.isclose(sim.dt, values["dt"]):
            raise ValueError(f"{calibration}: incompatible robot or dt (expected {values['dt']})")
        stops = {name: values["solref"]}
        sim.joint_stop_calibration = calibration
    return source, explicit, stops


def parameter_report(world, solver, rules):
    """Report once per world, never on an action or reset; do not serialize launch options."""
    from dataclasses import asdict
    import logging
    import os
    import yaml

    sim = world.cfg.sim
    report = {
        "task": world.cfg.task_name,
        "task_defaults": world._parameter_source,
        "explicit": world._explicit_parameters,
        "dt": sim.dt, "decimation": world.cfg.decimation, "render_interval": sim.render_interval,
        "solver_cfg": {
            **{k: v for k, v in asdict(solver.physics_options).items() if v is not None},
            **asdict(solver.build_config),
            "use_graph": solver.use_graph, "substep_count": solver.substep_count,
        },
        "contact_cfg": solver.contact,
        "robot_overrides": sim.robot_overrides,
        "actor_joint_overrides": sim.actor_joint_overrides,
        "joint_stop_calibration": sim.joint_stop_calibration,
        "contact_rules": sim.contact_rules,
        "matched_geoms_by_composition": rules.counts,
        "ground_plane": bool(sim.ground_plane or any(r.is_mobile for r in world.robot_manager.values())),
        "apply_rigid_mass": bool(sim.apply_rigid_mass),
    }
    logging.getLogger(__name__).info("LambdaSim parameters: %s", report)
    # A shared run can have multiple simulation workers. Never let one overwrite another.
    directory = sim.parameter_report_dir or os.environ.get("ROBOEVOLVE_RUN_DIR")
    if directory:
        import tempfile

        try:
            root = Path(directory) / "lambdasim-parameters"
            root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", dir=root, prefix=f"resolved-{os.getpid()}-", suffix=".yml", delete=False
            ) as stream:
                yaml.safe_dump(report, stream, sort_keys=False)
        except (OSError, yaml.YAMLError) as exc:
            logging.getLogger(__name__).warning("Could not save LambdaSim parameters: %s", exc)
    return report
