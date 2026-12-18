"""Plugin contracts and session scheduling, independent of concrete plugins."""

__all__ = [
    "PluginManager",
    "PluginManagerCfg",
    "BaseTool",
    "ToolSpec",
    "ExecutionSpec",
    "FunctionTool",
    "tool",
    "BatchAdapter",
    "CalculationRequest",
    "PackedBatch",
]


def __getattr__(name):
    if name in __all__:
        from . import plugin_manager
        return getattr(plugin_manager, name)
    raise AttributeError(name)
