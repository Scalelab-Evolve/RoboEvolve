"""Decode plain mappings into caller-selected Isaac Lab configuration types.

The native owner supplies the type/template in Python. YAML contains parameters
only; loading it never imports SDK classes or starts a simulator.
"""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import MISSING, fields, is_dataclass
from functools import lru_cache
import sys
from types import SimpleNamespace, UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


def decode_isaaclab_cfg(value, *, template=None, expected_type=None):
    """Return an independent config using the native owner's known type.

    Nested configclass values are updated recursively. Required and optional
    leaves use annotations when the SDK default is MISSING or None. Unknown
    fields and existing scalar types retain the SDK's validation errors.
    """
    if not isinstance(value, Mapping):
        raise TypeError("Isaac Lab configuration must be a mapping")
    if template is None and expected_type is not None:
        template = expected_type()
    if template is None or not is_dataclass(template) or isinstance(template, type):
        raise TypeError("Provide an Isaac Lab configclass template or expected_type")
    if expected_type is not None and not isinstance(template, expected_type):
        raise TypeError(f"Expected {expected_type.__name__}, received {type(template).__name__}")
    result = deepcopy(template)
    _update(result, value)
    if expected_type is not None and hasattr(result, "validate"):
        result.validate()
    return result


def _decode_value(value):
    if isinstance(value, Mapping):
        return {key: _decode_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_decode_value(item) for item in value)
    return deepcopy(value)


@lru_cache(maxsize=None)
def _annotations(cls):
    result = {}
    for base in reversed(cls.__mro__):
        for name, annotation in getattr(base, "__annotations__", {}).items():
            try:
                result[name] = get_type_hints(SimpleNamespace(__annotations__={name: annotation}),
                    globalns=vars(sys.modules[base.__module__]), localns=dict(vars(base)))[name]
            except (NameError, TypeError):
                result[name] = annotation
    return result


def _accepts(value, annotation):
    origin, args = get_origin(annotation), get_args(annotation)
    if annotation is Any or isinstance(annotation, str):
        return True
    if origin in (UnionType, Union):
        return any(_accepts(value, item) for item in args)
    if origin is Literal:
        return value in args
    if annotation in (int, float, bool):
        return type(value) is annotation or annotation is float and type(value) is int
    if origin in (list, tuple, dict):
        return isinstance(value, origin)
    return not isinstance(annotation, type) or isinstance(value, annotation)


def _update(target, values):
    from isaaclab.utils.dict import update_class_from_dict

    allowed = {field.name for field in fields(target)}
    for name, value in values.items():
        if name not in allowed:
            raise KeyError(f"Unknown {type(target).__name__} configuration field: {name}")
        current = getattr(target, name)
        if isinstance(value, Mapping) and is_dataclass(current):
            _update(current, value)
        elif isinstance(value, Mapping) and isinstance(current, Mapping):
            setattr(target, name, _merge_mapping(current, value))
        elif current is None or isinstance(current, type(MISSING)):
            decoded = _decode_value(value)
            if not _accepts(decoded, _annotations(type(target)).get(name, Any)):
                raise ValueError(f"Incorrect type for {type(target).__name__}.{name}: {type(decoded).__name__}")
            setattr(target, name, decoded)
        else:
            # SDK versions may accept arbitrary strings for existing numeric
            # leaves. Preserve the scalar contract at the YAML boundary.
            if type(current) in (int, float, bool) and not _accepts(value, type(current)):
                raise ValueError(f"Incorrect type for {type(target).__name__}.{name}: {type(value).__name__}")
            update_class_from_dict(target, {name: _decode_value(value)})


def _merge_mapping(current, changes):
    result = deepcopy(dict(current))
    for key, value in changes.items():
        result[key] = (_merge_mapping(result[key], value)
                       if isinstance(value, Mapping) and isinstance(result.get(key), Mapping)
                       else _decode_value(value))
    return result
