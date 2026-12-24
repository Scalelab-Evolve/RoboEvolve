"""Select the shared runtime preset using a registered task's public name."""

import json
import re
from functools import cache

from .loader import CONFIG_ROOT, DEFAULT_COLLECT_CONFIG, read_config

ALOHA_SUITE = DEFAULT_COLLECT_CONFIG.with_name("roboevolve-v0.2.0.yml")


def read_eval_profile(path):
    """Share only task selection with collection, leaving policy settings local."""
    profile = read_config(path)
    if source := profile.pop("tasks_from", None):
        collection = read_config(DEFAULT_COLLECT_CONFIG.with_name(source))
        profile.setdefault("task", collection["task"])
        profile.setdefault("tasks", collection["tasks"])
    return profile


def task_key(name):
    """Keep the original scene, solver and replay keys across task ID changes."""
    if not isinstance(name, str):
        return name
    group, _, module = name.partition(".")
    if group == "autobio" and module:
        return f"autobio_{module}"
    if name.startswith(("tabletop.", "mobile.")):
        return module
    return name


def aloha_tasks():
    """Map historical profile keys to the task IDs selected by the collection suite."""
    return {task_key(name): name for name in read_config(ALOHA_SUITE)["tasks"]}


@cache
def instruction_templates(category: str, name: str) -> tuple[str, ...]:
    """A task-specific list takes precedence over the category's single prompts."""
    group = CONFIG_ROOT / "task_instruction" / category
    path = group / f"{name}.json"
    if path.is_file():
        return tuple(json.loads(path.read_text(encoding="utf-8")))
    common = group / "common.yml"
    text = read_config(common).get(name) if common.is_file() else None
    return (text,) if text else ()


def render_instructions(source, text, fields):
    """Format the selected environment's prompts. Only file templates need sentence casing."""
    if text:
        return (text.format(**fields),)
    templates = instruction_templates(*source)
    if not templates:
        raise ValueError(f"Missing instruction for {source}")
    lines = (line.format(**fields) for line in templates)
    return tuple(line[0].upper() + line[1:] for line in lines)


def sample_instructions(lines, get_rng):
    """Short lists keep their order and can be read before episode IDs are assigned."""
    choices = tuple(dict.fromkeys(lines))
    return choices if len(choices) <= 4 else tuple(get_rng().sample(choices, 4))


def task_runtime_profile(task):
    """Return the preset name without importing a native task module."""
    if not isinstance(task, str):
        return None
    if task.startswith("lab."):
        return "lab"
    if re.match(r"supermarket\.[ABC]_", task):
        return "supermarket"
    if task.startswith("kitchen."):
        return "kitchen"
    return None


def task_runtime_world(task):
    """Return a copy of the category world declaration, or an empty preset."""
    profile = task_runtime_profile(task)
    if profile is None:
        return {}
    return read_config(CONFIG_ROOT / "runtime" / f"{profile}.yml")["worlds"][profile]
