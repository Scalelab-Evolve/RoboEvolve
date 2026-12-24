"""Session evaluation tools for worlds owned by RuntimeManager."""
from plugin.eval.common.tool import EvalTool


def register(manager, cfg=None, **options):
    from roboevolve.utils.config import plugin_config, config_values
    cfg = plugin_config(cfg, options)
    manager.load_modules(('tool.planner', 'check'))
    manager.register(EvalTool(manager, **config_values(cfg)))
