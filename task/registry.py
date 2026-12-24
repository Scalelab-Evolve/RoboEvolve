"""Task discovery by module name; native task modules load only after Kit starts."""
from importlib import import_module
import re

from plugin.randomizer.scene_catalog import TASK_CATEGORIES

ALOHA_TASKS = {
    "open_laptop": "tabletop",
    "open_microwave": "tabletop",
    "turn_switch": "tabletop",
    "put_object_cabinet": "tabletop",
    "pour_drink": "tabletop",
    "fold_cloth": "tabletop",
    "autobio_screw_loose": "autobio",
    "autobio_transfer_tube": "autobio",
    "put_bottles_dustbin_mobile": "mobile",
    "place_pizza_oven_mobile": "mobile",
}

_TASKS = {}
_CATEGORIES = {}
_TASK_PATH = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*")
_SUPERMARKET_TASK = re.compile(r"supermarket\.([ABC]_[a-z][a-z0-9_]*)")
_KITCHEN_TASK = re.compile(r"kitchen\.([ABC]_[a-z][a-z0-9_]*)")
_LAB_TASK = re.compile(r"lab\.([ABC]_[a-z][a-z0-9_]*)")


def task(name, *, category):
    if category not in TASK_CATEGORIES:
        raise ValueError(f"Task category must be one of {TASK_CATEGORIES}")
    def register(cls):
        if name in _TASKS and _TASKS[name] is not cls:
            raise ValueError(f"Task already registered: {name}")
        _TASKS[name] = cls
        _CATEGORIES[name] = category
        return cls
    return register


def _task_class(name):
    supermarket = _SUPERMARKET_TASK.fullmatch(name) if isinstance(name, str) else None
    kitchen = _KITCHEN_TASK.fullmatch(name) if isinstance(name, str) else None
    laboratory = _LAB_TASK.fullmatch(name) if isinstance(name, str) else None
    if name in ALOHA_TASKS:
        module = f"task.{ALOHA_TASKS[name]}.{name}"
    elif supermarket:
        module = f"task.supermarket.{supermarket[1]}"
    elif kitchen:
        module = f"task.kitchen.{kitchen[1]}"
    elif laboratory:
        module = f"task.lab.{laboratory[1]}"
    elif isinstance(name, str) and _TASK_PATH.fullmatch(name):
        module = f"task.{name}"
    else:
        raise ValueError("Use a lowercase module path or a supermarket, kitchen or lab A_, B_, or C_ task name")
    if name not in _TASKS:
        try:
            import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name == module or module.startswith(f"{exc.name}."):
                raise ValueError(f"Unknown task: {name!r}") from exc
            raise
    if name not in _TASKS:
        raise ValueError(f"{module} does not declare @task({name!r})")
    return _TASKS[name]


def task_category(name):
    """Return a registered task category, importing its module only when needed."""
    _task_class(name)
    return _CATEGORIES[name]


def load_task(name, **options):
    result = _task_class(name)(**options)
    result.task_name = name
    result.task_options = dict(options)
    return result
