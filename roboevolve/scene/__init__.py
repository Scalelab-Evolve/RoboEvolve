"""Scene components; native scene types are loaded explicitly after Kit startup."""
from importlib import import_module
from .world_cfg import WorldCfg

__all__ = ["BaseScene", "EnvBuilder", "EvolveSceneCfg", "WorldCfg", "NativeWorldCfg", "WorldFrame", "WorldState"]


def __getattr__(name):
    if name in __all__:
        value = getattr(import_module(".scene", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(name)
