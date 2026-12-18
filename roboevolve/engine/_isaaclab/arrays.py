"""Borrow SDK array storage without leaking ProxyArray to Observation."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace


def tensor_data(value):
    """Borrow ProxyArray storage, including capture metadata and contact data."""
    from isaaclab.utils.warp import ProxyArray

    if isinstance(value, ProxyArray):
        return value.torch
    if isinstance(value, Mapping):
        return {key: tensor_data(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: tensor_data(getattr(value, field.name))
                                 for field in fields(value) if field.init})
    return value

