"""Robot control contracts and pure composition of batched action tensors."""
from __future__ import annotations

import torch
from typing import Iterable, Any
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum


_GROUPS = frozenset(("chassis", "joint", "end_effector"))


class ActionType(StrEnum):
    """Shape/semantics of one control stream."""

    QPOS = "qpos"
    QVEL = "qvel"
    POSE = "pose"
    TWIST = "twist"


def canonical_group(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise TypeError("control group names must be non-empty strings")
    group = name.strip()
    if group not in _GROUPS:
        raise ValueError(f"unsupported control group {name!r}; expected one of {sorted(_GROUPS)}")
    return group


@dataclass(frozen=True)
class ControlGroup:
    """One named control stream and its optional boolean validity stream."""

    values: torch.Tensor
    mask: torch.Tensor | None = None
    action_type: ActionType = ActionType.QPOS

    def __post_init__(self) -> None:
        if not isinstance(self.values, torch.Tensor):
            raise TypeError("ControlGroup.values must be a torch.Tensor")
        if self.values.ndim not in (1, 2, 3):
            raise ValueError("ControlGroup.values must have shape [D], [T,D], or [T,N,D]")
        if not torch.is_floating_point(self.values) or not torch.isfinite(self.values).all():
            raise TypeError("ControlGroup.values must be a finite floating-point Tensor")
        if self.mask is not None:
            if not isinstance(self.mask, torch.Tensor) or self.mask.dtype != torch.bool:
                raise TypeError("ControlGroup.mask must be a torch.bool Tensor")
            if self.mask.shape != self.values.shape:
                raise ValueError("ControlGroup.mask must have the same shape as values")
            if self.mask.device != self.values.device:
                raise ValueError("ControlGroup.mask must use the same device as values")
        try:
            object.__setattr__(self, "action_type", ActionType(self.action_type))
        except (TypeError, ValueError) as exc:
            raise ValueError("ControlGroup.action_type must be qpos, qvel, pose, or twist") from exc


def _normalize_group(value: Any, *, name: str) -> ControlGroup:
    if isinstance(value, ControlGroup):
        return value
    if isinstance(value, Mapping):
        keys = set(value)
        if not keys.issubset({"values", "mask", "action_type"}) or "values" not in keys:
            raise TypeError(f"control group {name!r} must contain values and optional mask/action_type")
        return ControlGroup(value["values"], value.get("mask"), value.get("action_type", ActionType.QPOS))
    raise TypeError(f"control group {name!r} must be ControlGroup or a values/mask mapping")


@dataclass(frozen=True)
class ActionCommand:
    """World/env/robot addressed batch of control-group Tensor streams."""

    world: str
    envs: tuple[int, ...]
    robot_name: str
    groups: Mapping[str, ControlGroup | Mapping[str, torch.Tensor]]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    set_state: bool = False
    _groups: Mapping[str, ControlGroup] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.set_state) is not bool:
            raise TypeError("ActionCommand.set_state must be boolean")
        if not isinstance(self.world, str) or not self.world.strip():
            raise ValueError("ActionCommand.world must be a non-empty string")
        if not isinstance(self.robot_name, str) or not self.robot_name.strip():
            raise ValueError("ActionCommand.robot_name must be a non-empty string")
        if isinstance(self.envs, torch.Tensor):
            if self.envs.dtype not in (torch.int32, torch.int64) or self.envs.ndim != 1:
                raise TypeError("ActionCommand.envs must be a one-dimensional integer Tensor")
            envs = tuple(int(item) for item in self.envs.tolist())
        else:
            try:
                envs = tuple(self.envs)
            except (TypeError, ValueError) as exc:
                raise TypeError("ActionCommand.envs must be an integer sequence") from exc
            if any(isinstance(item, bool) or not isinstance(item, int) for item in envs):
                raise TypeError("ActionCommand.envs must contain only integers")
        if not envs or any(item < 0 for item in envs) or len(set(envs)) != len(envs):
            raise ValueError("ActionCommand.envs must be non-empty, unique, and non-negative")
        if not isinstance(self.groups, Mapping) or not self.groups:
            raise TypeError("ActionCommand.groups must be a non-empty mapping")
        normalized: dict[str, ControlGroup] = {}
        for name, value in self.groups.items():
            group = canonical_group(name)
            if group in normalized:
                raise ValueError(f"duplicate control group: {name!r}")
            stream = _normalize_group(value, name=group)
            if stream.action_type is ActionType.TWIST:
                if group != "chassis" or stream.values.shape[-1] != 2:
                    raise ValueError("TWIST requires chassis [vx, wz]")
                if stream.mask is not None and not torch.equal(stream.mask, stream.mask[..., :1].expand_as(stream.mask)):
                    raise ValueError("TWIST mask must select the whole chassis")
            normalized[group] = stream
        if any(item.values.ndim not in (2, 3) for item in normalized.values()):
            raise ValueError("ActionCommand control groups must have shape [T,D] or [T,N,D]")
        devices = {item.values.device for item in normalized.values()}
        if len(devices) != 1:
            raise ValueError("All control groups must use the same torch device")
        durations = {item.values.shape[0] for item in normalized.values()}
        if 0 in durations:
            raise ValueError("ActionCommand duration must be >= 1")
        batch_sizes = {item.values.shape[1] for item in normalized.values() if item.values.ndim == 3}
        if len(batch_sizes) > 1:
            raise ValueError("All batched control groups must have the same env dimension")
        if batch_sizes and next(iter(batch_sizes)) != len(envs):
            raise ValueError("Batched control group env dimension must equal len(ActionCommand.envs)")
        object.__setattr__(self, "envs", envs)
        object.__setattr__(self, "world", self.world.strip())
        object.__setattr__(self, "robot_name", self.robot_name.strip())
        object.__setattr__(self, "_groups", normalized)
        if self.set_state and (set(normalized) != {"joint"} or
                normalized['joint'].action_type not in (ActionType.QPOS, ActionType.QVEL)):
            raise ValueError("set_state supports joint QPOS or QVEL streams")
        if len(durations) > 1:
            duration = max(durations)
            for name, stream in normalized.items():
                values = stream.values
                remaining = duration - values.shape[0]
                if remaining:
                    # A masked tail leaves each actuator at its last valid target.
                    tail = values[-1:].expand(remaining, *values.shape[1:])
                    mask = stream.mask if stream.mask is not None else torch.ones_like(values, dtype=torch.bool)
                    normalized[name] = ControlGroup(
                        torch.cat((values, tail)),
                        torch.cat((mask, torch.zeros_like(tail, dtype=torch.bool))),
                        stream.action_type,
                    )

    @property
    def control_groups(self) -> Mapping[str, torch.Tensor]:
        return {name: group.values for name, group in self._groups.items()}

    @property
    def masks(self) -> Mapping[str, torch.Tensor]:
        return {name: group.mask for name, group in self._groups.items() if group.mask is not None}

    @property
    def duration(self) -> int:
        return next(iter(self._groups.values())).values.shape[0]

    def group(self, name: str) -> ControlGroup | None:
        return self._groups.get(canonical_group(name))

    def at(self, index: int) -> Mapping[str, ControlGroup]:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("action duration index must be an integer")
        if not 0 <= index < self.duration:
            raise IndexError(index)
        return {
            name: ControlGroup(group.values[index], None if group.mask is None else group.mask[index], group.action_type)
            for name, group in self._groups.items()
        }


class Action:
    """Small producer-side queue; dispatching belongs to ActionManager."""

    def __init__(self) -> None:
        self._pending: ActionCommand | None = None

    def submit(self, command: ActionCommand) -> ActionCommand:
        if not isinstance(command, ActionCommand):
            raise TypeError("Action.submit expects an ActionCommand")
        self._pending = command
        return command

    def apply_pending(self) -> ActionCommand | None:
        command, self._pending = self._pending, None
        return command

    def clear(self) -> None:
        self._pending = None


__all__ = ["Action", "ActionCommand", "ActionType", "ControlGroup", "canonical_group", "compose_actions", "slice_action"]


def compose_actions(commands: Iterable[ActionCommand]) -> ActionCommand | None:
    """Compose env-local action streams at one deterministic phase."""
    values = tuple(commands)
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    world = values[0].world
    robot = values[0].robot_name
    if len({command.set_state for command in values}) != 1:
        raise ValueError("cannot compose state-setting and target-control actions in one phase")
    timesteps = {command.metadata["dt"] for command in values if "dt" in command.metadata}
    if len(timesteps) > 1:
        raise ValueError("action dt mismatch in one phase")
    if any(c.world != world or c.robot_name != robot for c in values):
        raise ValueError("actions in one phase must target one world and robot")
    envs = tuple(sorted({env for c in values for env in c.envs}))
    if len(envs) != sum(len(c.envs) for c in values):
        raise ValueError("one phase contains duplicate env action streams")
    duration = max(c.duration for c in values)
    groups = sorted({name for c in values for name in c.control_groups})
    merged: dict[str, ControlGroup] = {}
    for name in groups:
        streams = [c.group(name) for c in values if c.group(name) is not None]
        assert streams
        if len({s.action_type for s in streams}) != 1:
            raise ValueError(f"action type mismatch in control group {name!r}")
        dims = {int(s.values.shape[-1]) for s in streams}
        if len(dims) != 1:
            raise ValueError(f"dimension mismatch in control group {name!r}")
        if len({s.values.device for s in streams}) != 1:
            raise ValueError(f"device mismatch in control group {name!r}")
        if len({s.values.dtype for s in streams}) != 1:
            raise ValueError(f"dtype mismatch in control group {name!r}")
        dim = next(iter(dims))
        device = streams[0].values.device
        dtype = streams[0].values.dtype
        out = torch.zeros((duration, len(envs), dim), device=device, dtype=dtype)
        mask = torch.zeros_like(out, dtype=torch.bool)
        env_index = {env: i for i, env in enumerate(envs)}
        for command in values:
            stream = command.group(name)
            if stream is None:
                continue
            tensor = stream.values
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(1).expand(-1, len(command.envs), -1)
            elif tensor.shape[1] != len(command.envs):
                raise ValueError("batched action env dimension does not match command.envs")
            local_mask = stream.mask
            if local_mask is None:
                local_mask = torch.ones_like(tensor, dtype=torch.bool)
            elif local_mask.ndim == 2:
                local_mask = local_mask.unsqueeze(1).expand(-1, len(command.envs), -1)
            for offset, env in enumerate(command.envs):
                target = env_index[env]
                length = min(tensor.shape[0], duration)
                if mask[:length, target].logical_and(local_mask[:length, offset]).any():
                    raise ValueError(f"overlapping action streams for env {env}")
                out[:length, target] = tensor[:length, offset]
                mask[:length, target] = local_mask[:length, offset]
                if length < duration:
                    out[length:, target] = tensor[length - 1, offset]
        merged[name] = ControlGroup(out, mask, streams[0].action_type)
    single_step = tuple(env for c in values for env in c.envs
                        if env in c.metadata.get("single_step_chassis_envs", ()))
    return ActionCommand(
        world=world,
        envs=envs,
        robot_name=robot,
        groups=merged,
        metadata={"composed": True, "source_count": len(values),
                  **({"single_step_chassis_envs": single_step} if single_step else {}),
                  **({"dt": next(iter(timesteps))} if timesteps else {})},
        set_state=values[0].set_state,
    )


def slice_action(command: ActionCommand, start: int, stop: int) -> ActionCommand:
    """Retain exact control frames and masks; no replanning, padding or copying."""
    if not 0 <= start < stop <= command.duration:
        raise ValueError('Action slice must be a nonempty interval within its duration')
    return ActionCommand(command.world, command.envs, command.robot_name,
        {name: ControlGroup(group.values[start:stop],
                            None if group.mask is None else group.mask[start:stop], group.action_type)
         for name in command.control_groups for group in (command.group(name),)},
        metadata=command.metadata, set_state=command.set_state)

