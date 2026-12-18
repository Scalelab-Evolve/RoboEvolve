"""Dataset extension contract: selected CPU Tensors in, owned CPU Tensors out."""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Iterable
import json

import torch


class BaseDataset(ABC):
    """Plugins own storage/encoding; the collector owns Observation acquisition.

    write() receives an owned, immutable-by-contract snapshot. It must finish
    consuming it before returning. read() returns data without a live World.
    Only the collection writer thread calls write()/close().
    """
    DEFAULT_OPTIONS: dict[str, Any] = {}

    @classmethod
    def resolve_options(cls, options: Mapping[str, Any]) -> dict[str, Any]:
        unknown = options.keys() - cls.DEFAULT_OPTIONS.keys()
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} options: {sorted(unknown)}")
        return {**cls.DEFAULT_OPTIONS, **options}

    def __init__(self, path: str | Path, *, mode: str = "w", **options):
        if mode not in ("r", "w"):
            raise ValueError("Dataset mode must be r or w")
        self.path, self.mode = Path(path), mode
        self.options = self.resolve_options(options)
        if mode == "w":
            self.path.mkdir(parents=True, exist_ok=False)
        elif not self.path.is_dir():
            raise FileNotFoundError(self.path)

    @abstractmethod
    def write(self, frame_index: int, data: Mapping[str, torch.Tensor], metadata: Mapping[str, Any]) -> Any:
        """Persist one frame and metadata; never read live simulator buffers."""

    @abstractmethod
    def read(self, frame_index: int, keys: Iterable[str] | None = None) -> dict[str, Any]:
        """Return {frame_index, data, metadata}; missing keys must raise KeyError."""

    def close(self) -> None:
        pass

    def set_episode_outcomes(self, outcomes) -> None:
        """Persist final world/env/episode labels independently of frame sampling."""
        temporary = self.path / ".episode_outcomes.json.tmp"
        temporary.write_text(json.dumps(outcomes, allow_nan=False) + "\n")
        temporary.replace(self.path / "episode_outcomes.json")

    def finish_episodes(self, outcomes) -> None:
        """Seal selected episode labels while collection of peers continues."""
        self.set_episode_outcomes(outcomes)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
