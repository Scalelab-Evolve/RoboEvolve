"""Task discovery by module name; native task modules load only after Kit starts."""
from importlib import import_module
import re

from plugin.randomizer import scene_catalog

_TASKS = {}
_CATEGORIES = {}
_TASK_PATH = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")
_BENCHMARK_TASK = re.compile(r"(?:supermarket|kitchen|lab)\.[ABC]_[a-z][a-z0-9_]*")


def task(name, *, category):
    if not scene_catalog.is_task_category(category):
        raise ValueError(f"Invalid task category: {category!r}")

    def register(cls):
        if name in _TASKS and _TASKS[name] is not cls:
            raise ValueError(f"Task already registered: {name}")
        _TASKS[name] = cls
        _CATEGORIES[name] = category
        return cls
    return register


def _task_id(name):
    if not isinstance(name, str) or not (_TASK_PATH.fullmatch(name) or _BENCHMARK_TASK.fullmatch(name)):
        raise ValueError("Use a lowercase module path or a supermarket, kitchen or lab A_, B_, or C_ task name")
    if name not in _TASKS:
        resolved = scene_catalog.task_module(name)
        module = f"task.{resolved}"
        try:
            import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name == module or module.startswith(f"{exc.name}."):
                raise ValueError(f"Unknown task: {name!r}") from exc
            raise
        if resolved in _TASKS:
            name = resolved
    if name not in _TASKS:
        raise ValueError(f"{module} does not declare @task({name!r})")
    return name


def _task_class(name):
    return _TASKS[_task_id(name)]


def task_category(name):
    """Return a registered task category, importing its module only when needed."""
    return _CATEGORIES[_task_id(name)]


def load_task(name, **options):
    result = _task_class(name)(**options)
    result.task_name = name
    result.task_options = dict(options)
    return result
