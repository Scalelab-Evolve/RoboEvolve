"""Explicit env selections and Tensor signals at tool call boundaries."""
import torch

from roboevolve.utils.indexing import select_env_ids


def selected_env_ids(args):
    if "env_id" in args:
        raise ValueError("Tools require batch env_ids, including for one env")
    envs = args["env_ids"]
    if not envs:
        raise ValueError("Tools require a nonempty env_ids selection")
    return select_env_ids(envs)


def batch_tensor(value, shape, reference, name):
    if not isinstance(value, torch.Tensor) or value.shape != shape:
        raise ValueError(f"{name} requires an explicit batch Tensor with shape {tuple(shape)}; broadcasting is forbidden")
    if value.dtype != reference.dtype or value.device != reference.device:
        raise ValueError(f"{name} dtype/device must match the observation")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value


from roboevolve.plugin.plugin_manager import split_arguments
