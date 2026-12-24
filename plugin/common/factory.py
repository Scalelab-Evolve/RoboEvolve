"""Build plugin adapters from existing module:attribute specifications."""

from roboevolve.plugin import PluginManager


def construct(spec, *args, **kwargs):
    factory = PluginManager.extension_type(spec["factory"])
    return factory(*args, **kwargs, **spec.get("options", {}))
