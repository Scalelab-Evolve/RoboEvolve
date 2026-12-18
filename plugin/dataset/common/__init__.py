"""Shared dataset contracts and format loading interfaces."""
from .base import BaseDataset
from .loading import dataset_class, open_dataset

__all__ = ["BaseDataset", "dataset_class", "open_dataset"]
