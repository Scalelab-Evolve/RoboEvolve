"""Application tasks; native definitions load lazily after Runtime startup."""
from importlib import import_module
from task.registry import load_task, task

_EXPORTS = {
    "BaseTask": "base_task", "TaskCfg": "base_task", "Session": "base_task", "EnvSession": "base_task",
    "SessionToolCall": "base_task",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


__all__ = [*_EXPORTS, "load_task", "task"]
