"""Public observation paths and packed semantic-point values."""
from __future__ import annotations

from typing import Any

import torch
from roboevolve.utils.pose import Pose


LABEL_BYTES = 128


def encode_label(label: str, count: int) -> torch.Tensor:
    """UTF-8 rows have fixed width so different worlds can share a batch."""
    data = label.encode("utf-8")
    if len(data) > LABEL_BYTES or 0 in data:
        raise ValueError(f"Label must fit in {LABEL_BYTES} UTF-8 bytes without NUL")
    row = torch.tensor(list(data.ljust(LABEL_BYTES, bytes(1))), dtype=torch.uint8)
    return row.repeat(count, 1)


def decode_label(row: torch.Tensor) -> str:
    """Decode one selected environment's label."""
    if row.dtype != torch.uint8 or row.shape != (LABEL_BYTES,):
        raise ValueError("Expected one fixed-width uint8 label row")
    return bytes(row.tolist()).rstrip(bytes(1)).decode("utf-8")


def is_packed_points(value: Any) -> bool:
    """Recognize the public ``(Pose, starts)`` semantic-point value."""
    return (isinstance(value, tuple) and len(value) == 2
            and isinstance(value[0], Pose)
            and isinstance(value[1], torch.Tensor)
            and value[1].ndim == 1 and value[1].dtype == torch.long)


def observation_device(value: Any) -> torch.device:
    if is_packed_points(value):
        return value[0].p.device
    if isinstance(value, torch.Tensor):
        return value.device
    raise TypeError(f"Unsupported observation value: {type(value).__name__}")


def move_observation(value: Any, target: Any, transfer: Any) -> Any:
    if is_packed_points(value):
        points, starts = value
        return Pose(points[:].to(target)), starts.to(target)
    if isinstance(value, torch.Tensor):
        return transfer.move(value, target)
    return value


def concat_observations(values: list[Any]) -> Any:
    if len(values) == 1:
        return values[0]
    if all(is_packed_points(value) for value in values):
        flats, starts = [], []
        offset = 0
        for points, row_starts in values:
            flats.append(points[:])
            starts.append(row_starts + offset)
            offset += points.p.shape[0]
        return Pose(torch.cat(flats, dim=0)), torch.cat(starts, dim=0)
    if all(isinstance(value, torch.Tensor) for value in values):
        return torch.cat(values, dim=0)
    raise TypeError("Observation values must have one consistent representation")


def validate_observation_batch(value: Any, env_count: int) -> None:
    if is_packed_points(value):
        points, starts = value
        if len(starts) != env_count or points.p.ndim != 2 or points.p.shape[-1] != 3:
            raise ValueError("Packed point observations are not aligned with the requested environments")
        if starts.device != points.p.device:
            raise ValueError("Packed points and starts must share a device")
        if (not len(starts) and len(points.p)) or torch.any(starts > len(points.p)):
            raise ValueError("Packed point starts exceed point count")
        if len(starts) and (starts[0] != 0 or torch.any(starts[1:] < starts[:-1])):
            raise ValueError("Packed point starts must be monotonic and begin at zero")
        return
    if not isinstance(value, torch.Tensor) or value.ndim == 0 or value.shape[0] != env_count:
        raise TypeError("Observation endpoint returned a non-batched value")


def select_observation(value: Any, env_ids: Any) -> Any:
    """Select/reorder environment rows, rebuilding packed offsets."""
    if env_ids is None:
        return value
    ids = tuple(env_ids)
    if is_packed_points(value):
        points, starts = value
        rows = point_rows(value)
        chosen = [rows[i] for i in ids]
        counts = starts.new_tensor([len(row) for row in chosen])
        offsets = counts.cumsum(0) - counts
        flat = torch.cat(chosen) if chosen else points[:][:0]
        return Pose(flat), offsets
    return value.index_select(0, torch.as_tensor(ids, device=value.device, dtype=torch.long))


def point_rows(value: Any) -> tuple[torch.Tensor, ...]:
    """Expose each environment's points without padding or renumbering."""
    if isinstance(value, torch.Tensor):
        return tuple(value.unbind(0))
    points, starts = value
    validate_observation_batch(value, len(starts))
    ends = torch.cat((starts[1:], starts.new_tensor([len(points.p)])))
    return tuple(points[:][start:end] for start, end in zip(starts.tolist(), ends.tolist()))


def index_points(value: Any, index: Any) -> torch.Tensor:
    """Select env/point/component indices from packed points.

    Fixed point selections remain batched. Selecting all points across unequal
    rows is rejected; callers processing candidates must iterate point_rows.
    """
    if isinstance(value, torch.Tensor):
        return value[index]
    rows = point_rows(value)
    indices = index if isinstance(index, tuple) else (index,)
    env_index, *tail = indices
    if isinstance(env_index, int):
        return rows[env_index][tuple(tail)] if tail else rows[env_index]
    envs = torch.arange(len(rows))[env_index.cpu() if isinstance(env_index, torch.Tensor) else env_index].reshape(-1).tolist()
    paired = isinstance(env_index, torch.Tensor) and tail and isinstance(tail[0], (torch.Tensor, list))
    selected = []
    for n, env in enumerate(envs):
        row_index = (int(tail[0][n]), *tail[1:]) if paired else tuple(tail)
        selected.append(rows[env][row_index] if row_index else rows[env])
    if not selected:
        raise ValueError("Point selection requires at least one environment")
    if any(row.shape != selected[0].shape for row in selected):
        raise ValueError("Unequal point counts: process point_rows separately")
    return torch.stack(selected)
