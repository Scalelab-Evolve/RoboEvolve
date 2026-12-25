"""Pure-Python WorldCfg materialization and WorldState/WorldFrame for LambdaSim."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Mapping

import yaml

from .ektro_utils import default_device
from roboevolve.scene.actor.actor_manager import ActorManagerCfg
from roboevolve.scene.background import BackgroundManagerCfg
from roboevolve.scene.layout import ResourceManagerCfg
from roboevolve.scene.robot.robot_manager import RobotManagerCfg
from roboevolve.scene.sensor.sensor_manager import SensorManagerCfg

_DEFAULTS_PATH = Path(__file__).resolve().parent / "defaults.yml"


@lru_cache(maxsize=1)
def _load_defaults_raw() -> dict[str, Any]:
    if not _DEFAULTS_PATH.is_file():
        return {}
    return yaml.safe_load(_DEFAULTS_PATH.read_text(encoding="utf-8")) or {}


def load_lambdasim_defaults() -> dict[str, Any]:
    """Return a mutable copy of the backend-specific LambdaSim defaults."""
    return deepcopy(_load_defaults_raw())


def convert_contact_ke_kd_to_solref(ke: float, kd: float, *, d_width: float = 1.0, d_r: float = 1.0) -> tuple[float, float]:
    """Convert legacy LambdaSim (contact_ke, contact_kd) to MuJoCo (timeconst, dampratio) solref."""
    ke_f = float(ke)
    kd_f = float(kd)
    if ke_f > 0.0 and kd_f > 0.0:
        timeconst = 2.0 / (kd_f * float(d_width))
        dampratio = (kd_f / 2.0) * math.sqrt(float(d_r) / ke_f)
        return (float(timeconst), float(dampratio))
    return (0.02, 1.0)


@dataclass
class LambdaSimSceneCfg:
    num_envs: int = 1
    env_spacing: float = 6.0


@dataclass
class LambdaSimSimCfg:
    dt: float = field(default_factory=lambda: float(load_lambdasim_defaults()["simulation"]["dt"]))
    device: str = field(default_factory=default_device)
    render_interval: int = 1
    physics: Any = "lambdasim"
    # Keep caller input sparse until the robot declarations are known. In
    # particular, an explicit value equal to a backend default must still win.
    solver_cfg: dict[str, Any] = field(default_factory=dict)
    contact_cfg: dict[str, Any] = field(default_factory=dict)
    ground_plane: bool | None = None
    apply_rigid_mass: bool | None = None
    robot_overrides: dict[str, Any] = field(default_factory=dict)
    actor_joint_overrides: dict[str, Any] = field(default_factory=dict)
    use_task_defaults: bool | None = None
    task_profile: str | None = None
    parameter_report_dir: str | None = None
    contact_rules: dict[str, Any] = field(default_factory=dict)
    joint_stop_calibration: str | None = None
    timing_override: dict[str, Any] = field(default_factory=dict)


@dataclass
class LambdaSimWorldCfg:
    """Backend-neutral equivalent of NativeWorldCfg without IsaacLab dependencies."""

    seed: int | None = 1234
    scene: LambdaSimSceneCfg = field(default_factory=LambdaSimSceneCfg)
    sim: LambdaSimSimCfg = field(default_factory=LambdaSimSimCfg)
    decimation: int = field(default_factory=lambda: int(load_lambdasim_defaults()["simulation"]["decimation"]))
    render: dict[str, Any] = field(default_factory=dict)
    render_on_step: bool = True
    background: Any = None
    actor_manager: ActorManagerCfg = field(default_factory=ActorManagerCfg)
    robot_manager: RobotManagerCfg = field(default_factory=RobotManagerCfg)
    sensor_manager: SensorManagerCfg = field(default_factory=SensorManagerCfg)
    background_manager: BackgroundManagerCfg = field(default_factory=BackgroundManagerCfg)
    layout_manager: ResourceManagerCfg = field(default_factory=ResourceManagerCfg)
    task_name: str | None = None


@dataclass(frozen=True)
class WorldState:
    """State object returned by World.step() / World.reset()."""

    world_id: str
    physics_step_count: int
    simulation_time: float
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class WorldFrame:
    """Post-render batched frame matching BaseScene's WorldFrame contract."""

    world_id: str
    physics_step_count: int
    simulation_time: float
    topology_generation: int
    actor: Any = None
    robot: Any = None
    sensor: Any = None
    revision: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)


def materialize_world_cfg(source: Any) -> LambdaSimWorldCfg:
    """Materialize a declarative WorldCfg into LambdaSimWorldCfg without importing IsaacLab."""
    from omegaconf import OmegaConf
    from roboevolve.utils.config import config_node, config_values

    if isinstance(source, LambdaSimWorldCfg):
        return deepcopy(source)

    values = config_values(source)
    scene_vals = dict(values.get("scene") or {})
    sim_vals = dict(values.get("sim") or {})
    device = values.get("device") or sim_vals.get("device") or default_device()

    defaults = load_lambdasim_defaults()
    solver_cfg = dict(sim_vals.get("solver_cfg") or values.get("solver_cfg") or {})
    contact_cfg = dict(sim_vals.get("contact_cfg") or sim_vals.get("contact") or sim_vals.get("mujoco_contact") or {})
    robot_overrides = dict(sim_vals.get("robot_overrides") or values.get("robot_overrides") or {})

    from roboevolve.configs.task_runtime import task_key

    cfg = LambdaSimWorldCfg(
        task_name=task_key(values.get("task")),
        seed=values.get("seed", 1234),
        scene=LambdaSimSceneCfg(
            num_envs=int(scene_vals.get("num_envs", 1)),
            env_spacing=float(scene_vals.get("env_spacing", 6.0)),
        ),
        sim=LambdaSimSimCfg(
            dt=float(sim_vals["dt"] if sim_vals.get("dt") is not None else defaults["simulation"]["dt"]),
            device=str(device),
            render_interval=int(sim_vals.get("render_interval", values.get("decimation") or 1)),
            physics=sim_vals.get("physics", "lambdasim"),
            solver_cfg=solver_cfg,
            contact_cfg=contact_cfg,
            ground_plane=sim_vals.get("ground_plane"),
            apply_rigid_mass=sim_vals.get("apply_rigid_mass"),
            use_task_defaults=sim_vals.get("use_task_defaults"),
            task_profile=sim_vals.get("task_profile"),
            parameter_report_dir=sim_vals.get("parameter_report_dir"),
            timing_override=deepcopy(sim_vals.get("timing_override") or {}),
            contact_rules=deepcopy(sim_vals.get("contact_rules") or {}),
            joint_stop_calibration=sim_vals.get("joint_stop_calibration"),
            robot_overrides=robot_overrides,
            actor_joint_overrides=deepcopy(sim_vals.get("actor_joint_overrides") or {}),
        ),
        decimation=int(values["decimation"] if values.get("decimation") is not None else defaults["simulation"]["decimation"]),
        render=deepcopy(values.get("render", {}) or {}),
        render_on_step=bool(values.get("render_on_step", True)),
        background=deepcopy(values.get("background")),
    )
    for name, schema in (
        ("actor_manager", ActorManagerCfg),
        ("robot_manager", RobotManagerCfg),
        ("sensor_manager", SensorManagerCfg),
        ("background_manager", BackgroundManagerCfg),
        ("layout_manager", ResourceManagerCfg),
    ):
        setattr(cfg, name, OmegaConf.to_object(config_node(schema, values.get(name))))
    return cfg
