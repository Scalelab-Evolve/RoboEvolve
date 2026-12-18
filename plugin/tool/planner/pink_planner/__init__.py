"""Pink service bindings. Keep the simulation interpreter free of Pinocchio."""

from plugin.tool.planner.curobo_planner.config import ControlGroupConfig
from plugin.tool.planner.curobo_planner.protocol import (
    PlanRequest,
    PlanResponse,
    TargetFrame,
    Trajectory,
)


def __getattr__(name):
    if name == "PinkBackend":
        from .backend import PinkBackend

        return PinkBackend
    if name == "PinkPlannerManager":
        from .manager import PinkPlannerManager

        return PinkPlannerManager
    if name == "PinkPlannerTool":
        from .tool import PinkPlannerTool

        return PinkPlannerTool
    raise AttributeError(name)


__all__ = [
    "ControlGroupConfig",
    "PinkBackend",
    "PinkPlannerManager",
    "PinkPlannerTool",
    "PlanRequest",
    "PlanResponse",
    "TargetFrame",
    "Trajectory",
]
