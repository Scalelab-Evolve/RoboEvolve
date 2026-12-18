"""World-local backgrounds and lighting, backed by LayoutManager."""

from roboevolve.configs import DEFAULT_BACKGROUND_CONFIG
from roboevolve.scene.background.background_manager import (
    BackgroundCfg,
    BackgroundInfo,
    EnvBackgroundInfo,
    BackgroundManager,
    GaussianBackgroundState,
    read_background_config,
    BackgroundManagerCfg,
)

__all__ = [
    "BackgroundCfg",
    "BackgroundInfo",
    "EnvBackgroundInfo",
    "BackgroundManager",
    "BackgroundManagerCfg",
    "GaussianBackgroundState",
    "DEFAULT_BACKGROUND_CONFIG",
    "read_background_config",
]
