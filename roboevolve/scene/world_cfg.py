"""Declarative World startup configuration, available before Kit starts.

Native SDK configuration is materialized by the scene owner after startup.
Task schemas extend this class; arbitrary application data belongs in extras.
"""
from dataclasses import dataclass, field
from typing import Any
from omegaconf import OmegaConf

from roboevolve.utils.config import config_node


@dataclass
class WorldCfg:
    instance_id: str = "world"
    world_id: str | None = None
    device: str = "cuda:0"
    mode: str = "command"
    seed: int | None = 1234
    launch: dict[str, Any] = field(default_factory=lambda: {"headless": True, "physics": "physx"})
    parallel: dict[str, Any] = field(default_factory=dict)
    scene: dict[str, Any] = field(default_factory=lambda: {"num_envs": 1, "env_spacing": 2.0})
    sim: dict[str, Any] = field(default_factory=dict)
    decimation: int | None = None
    render: dict[str, Any] = field(default_factory=lambda: {"backend": "ovrtx"})
    render_on_step: bool = True
    background: Any = None
    actor_manager: dict[str, Any] = field(default_factory=dict)
    robot_manager: dict[str, Any] = field(default_factory=dict)
    sensor_manager: dict[str, Any] = field(default_factory=dict)
    background_manager: dict[str, Any] = field(default_factory=dict)
    layout_manager: dict[str, Any] = field(default_factory=dict)
    application: str | None = None
    builder: str = "roboevolve.scene.scene:EnvBuilder"
    persistence: dict[str, Any] = field(default_factory=lambda: {"keys": [], "every_n_steps": 1})
    plugins: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    def to_config(self, overrides=None):
        return config_node(type(self), self if overrides is None else
                           OmegaConf.merge(self, overrides))

    @classmethod
    def from_config(cls, value):
        return config_node(cls, value)
