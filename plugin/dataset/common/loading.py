"""Resolve and open datasets without importing optional format dependencies."""
from importlib import import_module

from plugin.dataset.common.base import BaseDataset


def dataset_class(spec: str) -> type[BaseDataset]:
    spec = {"base": "tensor:TensorDataset", "hdf5": "hdf5:Hdf5Dataset",
            "lerobot": "lerobot:LeRobotDataset"}.get(spec, spec)
    module, sep, name = spec.partition(":")
    prefix = "plugin.dataset."
    module = module.removeprefix("roboevolve.tools.datasets.")
    if module.startswith(prefix):
        module = module[len(prefix):]
    if not sep or not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Dataset type must be module:Class inside plugin.dataset")
    cls = getattr(import_module(prefix + module), name)
    if not isinstance(cls, type) or not issubclass(cls, BaseDataset):
        raise TypeError(f"{spec} must inherit BaseDataset")
    return cls


def open_dataset(root, name="frames") -> BaseDataset:
    """Open a collection plugin using the exact options saved in config.yml."""
    from pathlib import Path
    from roboevolve.configs import compose_config, resolve_config
    root = Path(root)
    config = resolve_config(compose_config(root / "config.yml"))
    spec = config["data"]["datasets"][name]
    return dataset_class(spec["type"])(root / name, mode="r", **spec["options"])

