"""Select the shared runtime preset using a registered task's public name."""

import re

from .loader import CONFIG_ROOT, read_config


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
