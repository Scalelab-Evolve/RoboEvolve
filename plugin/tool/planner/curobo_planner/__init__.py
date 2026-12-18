"""Serializable cuRobo V2 planner service for robot-owned control groups.

The package deliberately keeps transport values JSON-compatible.  Isaac/torch
objects are created only by a caller that turns :class:`PlanResponse` into an
``ActionCommand`` at the PluginManager boundary.
"""
from plugin.tool.planner.curobo_planner.protocol import (
    CuroboPlanRequest,
    CuroboPlanResponse,
    PlanRequest,
    PlanResponse,
    TargetFrame,
    Trajectory,
)
from plugin.tool.planner.curobo_planner.backend import CuroboV2Backend, FakeCuroboBackend, PlannerBackend, create_backend
from plugin.tool.planner.curobo_planner.config import ControlGroupConfig


def __getattr__(name):
    # The service also runs as a module with python -m. Load it only once.
    if name in {"PlannerServer", "PlannerClient", "InProcessPlannerClient", "JsonLinePlannerClient"}:
        from . import server
        return getattr(server, name)
    # The JSON solver process has no dependency on the host Torch runtime.
    if name == "CuroboPlannerManager":
        from .manager import CuroboPlannerManager
        return CuroboPlannerManager
    raise AttributeError(name)


__all__ = [
    "ControlGroupConfig", "TargetFrame", "Trajectory", "PlanRequest", "PlanResponse",
    "CuroboPlanRequest", "CuroboPlanResponse", "PlannerBackend", "FakeCuroboBackend",
    "CuroboV2Backend", "create_backend", "PlannerServer", "PlannerClient",
    "InProcessPlannerClient", "JsonLinePlannerClient", "CuroboPlannerManager",
]
