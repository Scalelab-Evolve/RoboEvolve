"""Batched observation-driven task state machines."""

from plugin.check.check import (
    BREAK,
    FINISH,
    Check,
    CheckNode,
    CheckResult,
    CheckValidation,
    State,
    StateMachineCheck,
    StepCheckResult,
    TransitionRouter,
)
from plugin.check.check_manager import CheckManager


def register(manager):
    from functools import partial
    from roboevolve.plugin import ExecutionSpec, FunctionTool, ToolSpec
    backend = manager.register(CheckManager())
    for operation in ("finish_step", "result", "states", "reset"):
        manager.register(FunctionTool(ToolSpec(
            f"check.{operation}", execution=ExecutionSpec(
                access="observe" if operation in ("result", "states") else "exclusive")),
            partial(backend.invoke_method, operation)))

__all__ = [
    "BREAK", "FINISH", "Check", "CheckManager", "CheckNode", "CheckResult",
    "CheckValidation", "StepCheckResult", "State", "StateMachineCheck", "TransitionRouter",
]
