"""Register session evaluation with an optional policy supervisor."""

from plugin.common.factory import construct
from roboevolve.configs import CONFIG_ROOT, read_config
from roboevolve.utils.config import config_values, plugin_config

from .common import EvalTool


def register(manager, cfg=None, **options):
    values = config_values(plugin_config(cfg, options))
    manager.load_modules(("tool.planner", "check"))

    # Older profiles provide the supervisor options directly under tool.rti.
    legacy = values.pop("rti", None)
    spec = values.pop("supervisor", None)
    if legacy is not None:
        if spec is not None:
            raise ValueError("Configure only one evaluation supervisor")
        adapter = CONFIG_ROOT / "plugin/eval/rti.yml"
        if not adapter.is_file():
            raise ValueError("This installation has no adapter for tool.rti")
        spec = {**read_config(adapter), "options": legacy}
    if spec is not None:
        values["rti" if legacy is not None else "supervisor"] = construct(
            spec,
            manager,
            robot=values["robot"],
            task_id=values.get("check"),
            binary_gripper=values.get("binary_gripper", False),
        )
    manager.register(EvalTool(manager, **values))
