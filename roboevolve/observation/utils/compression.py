"""Lossless transfer codecs. Storage codecs belong to Dataset plugins."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class TransferConfig:
    codec: str = "none"
    min_bytes: int = 262144
    min_savings: float = 0.05
    level: int = 1

    def __post_init__(self):
        if self.codec not in ("none", "nvcomp_zstd"):
            raise ValueError("transfer.codec must be none or nvcomp_zstd")
        if type(self.min_bytes) is not int or self.min_bytes < 0:
            raise ValueError("transfer.min_bytes must be a nonnegative integer")
        if not 0 <= self.min_savings < 1:
            raise ValueError("transfer.min_savings must be in [0, 1)")
        if type(self.level) is not int or not 1 <= self.level <= 22:
            raise ValueError("transfer.level must be an integer in [1, 22]")


@dataclass(frozen=True)
class CompressedTensor:
    """Internal wire value; never exposed by Observation.read()."""
    payload: bytes
    shape: tuple[int, ...]
    dtype: torch.dtype
    source_device: str
    nbytes: int
    codec: str = "zstd"


class TensorTransfer:
    def __init__(self, config: TransferConfig | Mapping[str, Any] | None = None):
        self.config = config if isinstance(config, TransferConfig) else TransferConfig(**(config or {}))
        self._codecs = {}
        self.stats = {"raw_bytes": 0, "transferred_bytes": 0, "compressed_transfers": 0}

    def configuration(self):
        return asdict(self.config)

    def _nvcomp(self, device):
        try:
            from nvidia import nvcomp
        except ImportError as exc:
            raise RuntimeError("nvcomp_zstd requires nvidia-nvcomp-cu13 (or the matching CUDA build)") from exc
        device = torch.device(device)
        index = torch.cuda.current_device() if device.index is None else device.index
        stream = torch.cuda.current_stream(index).cuda_stream
        key = (index, stream)
        if key not in self._codecs:
            self._codecs[key] = nvcomp.Codec(algorithm="Zstd", bitstream_kind=nvcomp.BitstreamKind.RAW,
                                           device_id=index, cuda_stream=stream)
        return nvcomp, self._codecs[key], stream

    def encode(self, value: torch.Tensor) -> torch.Tensor | CompressedTensor:
        """Compress on the source device; copy only compressed bytes off a GPU."""
        size = value.numel() * value.element_size()
        if self.config.codec == "none" or size == 0 or size < self.config.min_bytes:
            return value
        import zstandard
        raw = value.detach().contiguous().view(torch.uint8).reshape(-1)
        if value.is_cuda:
            with torch.cuda.device(value.device):
                nvcomp, codec, stream = self._nvcomp(value.device)
                encoded = codec.encode(nvcomp.as_array(raw, cuda_stream=stream))
                if encoded.buffer_size >= size * (1 - self.config.min_savings):
                    torch.cuda.current_stream(value.device).synchronize()
                    return value
                payload = bytes(encoded.cpu())
        elif value.device.type == "cpu":
            payload = zstandard.ZstdCompressor(level=self.config.level).compress(raw.numpy())
            if len(payload) >= size * (1 - self.config.min_savings):
                return value
        else:
            raise ValueError(f"Unsupported compression device: {value.device}")
        return CompressedTensor(payload, tuple(value.shape), value.dtype, str(value.device), size)

    def decode(self, value: CompressedTensor, device: Any = None) -> torch.Tensor:
        target = torch.device(value.source_device if device is None else device)
        if value.codec != "zstd":
            raise ValueError(f"Unknown transfer codec: {value.codec}")
        if target.type == "cuda":
            with torch.cuda.device(target):
                nvcomp, codec, stream = self._nvcomp(target)
                compressed = nvcomp.as_array(value.payload).cuda(cuda_stream=stream)
                raw = torch.empty(value.nbytes, dtype=torch.uint8, device=target)
                codec.decode(compressed, out=nvcomp.as_array(raw, cuda_stream=stream))
                torch.cuda.current_stream(target).synchronize()
        elif target.type == "cpu":
            import zstandard
            payload = zstandard.ZstdDecompressor().decompress(value.payload, max_output_size=value.nbytes)
            if len(payload) != value.nbytes:
                raise ValueError("Decompressed Tensor byte count does not match its metadata")
            raw = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        else:
            raise ValueError(f"Unsupported decompression device: {target}")
        return raw.view(value.dtype).reshape(value.shape)

    def move(self, value: torch.Tensor, target_device: Any) -> torch.Tensor:
        target = torch.device(target_device)
        if target.type == "cuda" and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        if value.device == target:
            return value
        size = value.numel() * value.element_size()
        packed = self.encode(value)
        result = self.decode(packed, target) if isinstance(packed, CompressedTensor) else value.to(target)
        self.stats["raw_bytes"] += size
        self.stats["transferred_bytes"] += len(packed.payload) if isinstance(packed, CompressedTensor) else size
        self.stats["compressed_transfers"] += int(isinstance(packed, CompressedTensor))
        return result
