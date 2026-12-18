"""Shared OmegaConf parsing primitives used by public config entry points."""
from dataclasses import is_dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def config_node(schema, value=None, *, resolve=True) -> DictConfig:
    """Build one resolved, schema-backed configuration node."""
    if isinstance(value, (str, Path)):
        from roboevolve.configs.loader import compose_config
        value = compose_config(value)
    if isinstance(value, DictConfig) and OmegaConf.get_type(value) is schema:
        result = value
    else:
        result = OmegaConf.merge(
            OmegaConf.structured(schema, flags={"allow_objects": True}),
            value or {},
        )
    if resolve:
        OmegaConf.resolve(result)
        OmegaConf.to_container(result, resolve=True, throw_on_missing=True)
        OmegaConf.to_object(result)
    return result


def config_values(value, *, resolve=True):
    """Convert config nodes to ordinary containers at SDK boundaries."""
    if is_dataclass(value):
        value = OmegaConf.structured(value)
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=resolve, throw_on_missing=resolve)
    if isinstance(value, dict):
        return {key: config_values(item, resolve=resolve) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_values(item, resolve=resolve) for item in value]
    return value


def plugin_config(cfg=None, legacy=None, *, defaults=None) -> DictConfig:
    """Resolve plugin registration data while retaining legacy object values."""
    if cfg is not None and legacy:
        raise TypeError("Pass cfg or legacy plugin options, not both")
    result = OmegaConf.merge(
        OmegaConf.create(defaults or {}, flags={"allow_objects": True}),
        OmegaConf.create(cfg if cfg is not None else legacy or {}, flags={"allow_objects": True}),
    )
    OmegaConf.resolve(result)
    OmegaConf.to_container(result, resolve=True, throw_on_missing=True)
    return result
