"""Register dataset tools without importing optional format dependencies."""


def register(manager, cfg=None, **options):
    from roboevolve.utils.config import plugin_config
    from plugin.dataset.common.tool import register as register_tools
    register_tools(manager, cfg=plugin_config(cfg, options))
