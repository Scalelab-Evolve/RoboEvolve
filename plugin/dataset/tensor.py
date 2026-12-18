"""Bit-exact Tensor frames with optional Zstd storage compression."""
import io
import os
import tempfile

import torch

from plugin.dataset.common.base import BaseDataset


class TensorDataset(BaseDataset):
    DEFAULT_OPTIONS = {"compression": "zstd", "level": 3}

    def __init__(self, path, *, mode="w", **options):
        resolved = self.resolve_options(options)
        if resolved["compression"] not in ("none", "zstd"):
            raise ValueError("TensorDataset compression must be none or zstd")
        if type(resolved["level"]) is not int or not 1 <= resolved["level"] <= 22:
            raise ValueError("Zstd level must be in [1, 22]")
        super().__init__(path, mode=mode, **resolved)

    def _file(self, index):
        if type(index) is not int or index < 0:
            raise ValueError("frame_index must be a nonnegative integer")
        suffix = ".pt.zst" if self.options["compression"] == "zstd" else ".pt"
        return self.path / f"frame_{index:012d}{suffix}"

    def write(self, frame_index, data, metadata):
        # The CPU-only exporter reads spooled tensors without Isaac Lab.
        # Load the observation write policy only on the capture path.
        from roboevolve.observation.utils.storage import validate_storage_data, storage_metadata

        if self.mode != "w":
            raise RuntimeError("Dataset is read-only")
        validate_storage_data(data)
        metadata = storage_metadata(metadata)
        path = self._file(frame_index)
        if path.exists():
            raise FileExistsError(path)
        for key, value in data.items():
            if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.device.type != "cpu":
                raise TypeError(f"{key}: Dataset requires CPU Tensors with an env dimension")
        buffer = io.BytesIO()
        torch.save({"frame_index": frame_index, "data": dict(data), "metadata": dict(metadata)}, buffer)
        payload = buffer.getvalue()
        if self.options["compression"] == "zstd":
            import zstandard
            payload = zstandard.ZstdCompressor(level=self.options["level"]).compress(payload)
        fd, temporary = tempfile.mkstemp(prefix=".frame-", dir=self.path)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            from pathlib import Path
            Path(temporary).unlink(missing_ok=True)
        return path

    def read(self, frame_index, keys=None):
        payload = self._file(frame_index).read_bytes()
        if self.options["compression"] == "zstd":
            import zstandard
            payload = zstandard.ZstdDecompressor().decompress(payload)
        frame = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if frame["frame_index"] != frame_index:
            raise ValueError("Stored frame index mismatch")
        if keys is not None:
            frame["data"] = {key: frame["data"][key] for key in keys}
        return frame
