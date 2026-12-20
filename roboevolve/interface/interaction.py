from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from roboevolve.utils.pose import Pose


class InteractionKind(str, Enum):
    STATE = "state"
    TOPOLOGY = "topology"
    RUNTIME = "runtime"


@dataclass(frozen=True)
class Interaction:
    target: str
    kind: InteractionKind = InteractionKind.STATE
    env_ids: tuple[int, ...] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _init_interaction(
    instance: Any,
    target: str,
    kind: InteractionKind,
    env_ids: Iterable[int] | None,
    metadata: Mapping[str, Any],
) -> None:
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Interaction.target must be a non-empty string")
    normalized = None if env_ids is None else tuple(env_ids)
    if normalized is not None and any(
        isinstance(item, bool) or not isinstance(item, int) for item in normalized
    ):
        raise TypeError("Interaction.env_ids must contain only integers")
    if normalized is not None and (
        any(item < 0 for item in normalized) or len(set(normalized)) != len(normalized)
    ):
        raise ValueError("Interaction.env_ids must be unique and non-negative")
    object.__setattr__(instance, "target", target.strip())
    object.__setattr__(instance, "kind", kind)
    object.__setattr__(instance, "env_ids", normalized)
    object.__setattr__(instance, "metadata", dict(metadata))


class AttachParticles(Interaction):
    """Attach candidate particles inside a sphere in a robot link's local frame."""

    def __init__(self, target, *, name, parent, parent_link, particle_ids,
                 center, radius, env_ids=None):
        from math import isfinite
        if not name or not parent or not parent_link:
            raise ValueError('Particle attachment requires name, parent and parent_link')
        ids = tuple(particle_ids)
        if any(type(index) is not int or index < 0 for index in ids) or len(set(ids)) != len(ids):
            raise ValueError('particle_ids must be unique nonnegative integers')
        center = tuple(center)
        if len(center) != 3 or not all(isfinite(value) for value in center) or not isfinite(radius) or radius <= 0:
            raise ValueError('Attachment sphere requires a finite center and positive radius')
        _init_interaction(self, target, InteractionKind.STATE, env_ids, {})
        for key, value in dict(name=name, parent=parent, parent_link=parent_link,
                               particle_ids=ids, center=center, radius=radius).items():
            object.__setattr__(self, key, value)


class ReleaseParticles(Interaction):
    def __init__(self, target, *, name, env_ids=None):
        if not name:
            raise ValueError('Particle release requires an attachment name')
        _init_interaction(self, target, InteractionKind.STATE, env_ids, {})
        object.__setattr__(self, 'name', name)


class SetPose(Interaction):
    pose: Pose

    def __init__(self, target: str, pose: Pose, env_ids: Iterable[int] | None = None, **metadata: Any) -> None:
        if not isinstance(pose, Pose):
            raise TypeError("SetPose.pose must be a Pose")
        _init_interaction(self, target, InteractionKind.STATE, env_ids, metadata)
        object.__setattr__(self, "pose", pose)


class Pause(Interaction):
    """World-wide pause; Runtime pumps UI until Play, without stepping physics."""
    def __init__(self, reason: str = "") -> None:
        _init_interaction(self, "runtime", InteractionKind.RUNTIME, None, {"reason": reason})


class Sync(Interaction):
    """Finish pending commands at a scheduler barrier; never enables debug mode."""
    def __init__(self):
        _init_interaction(self, "runtime", InteractionKind.RUNTIME, None, {})


class CameraRequest(Interaction):
    """Owner-thread observer-camera operation; never advances physics.

    options are camera configuration/explicit export metadata, not Observation
    fields. Position vectors are env-local meters and may be shared or batched.
    """
    def __init__(self, camera: str, operation: str, options: Mapping[str, Any], *, env_ids):
        if operation not in {"set", "info", "capture"}:
            raise ValueError("Camera operation must be set, info or capture")
        _init_interaction(self, camera, InteractionKind.RUNTIME, env_ids, {})
        if not self.env_ids:
            raise ValueError("CameraRequest requires explicit env_ids")
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "options", dict(options))


class Reset(Interaction):
    def __init__(self, env_ids: Iterable[int] | None = None, *, mask: torch.Tensor | None = None) -> None:
        _init_interaction(self, "runtime", InteractionKind.RUNTIME, env_ids, {})
        if mask is not None:
            if (self.env_ids is None or not isinstance(mask, torch.Tensor)
                    or mask.dtype != torch.bool or mask.shape != (len(self.env_ids),)):
                raise ValueError("Reset mask must be Bool Tensor [N] aligned with env_ids")
        object.__setattr__(self, "mask", mask)

    @property
    def selected_env_ids(self):
        if self.mask is None:
            return self.env_ids
        return tuple(env for env, selected in zip(self.env_ids, self.mask.tolist()) if selected)


class UpdateResetState(Interaction):
    """Commit the current physical state as the selected envs' reset baseline.

    This is an ordered, zero-physics-step barrier, never an implicit side effect
    of a placement or action.
    """
    def __init__(self, env_ids: Iterable[int]) -> None:
        _init_interaction(self, "runtime", InteractionKind.RUNTIME, env_ids, {})


class SetBackground(Interaction):
    """Resolved background configuration; scope enforcement belongs to its manager."""
    def __init__(self, configuration, env_ids):
        _init_interaction(self, "background", InteractionKind.RUNTIME, env_ids, {})
        object.__setattr__(self, 'configuration', dict(configuration))


class CommandBatch(Interaction):
    """One synchronization round; publish Observation only after every command.

    Actions are already composed per robot by the interpreter. Runtime validates
    permissions for every child; the envelope does not grant new capabilities.
    """
    def __init__(self, commands):
        from roboevolve.interface.action import ActionCommand
        commands = tuple(commands)
        if not commands or any(not isinstance(c, (ActionCommand, Interaction))
                               or isinstance(c, CommandBatch) for c in commands):
            raise ValueError("CommandBatch requires nonempty, unnested commands")
        _init_interaction(self, "runtime", InteractionKind.RUNTIME, None, {})
        object.__setattr__(self, "commands", commands)


class Wait(Interaction):
    """Hold targets for control frames. Final checks use this same control cadence."""
    def __init__(self, steps: int = 1, *, physical: bool = False, final: bool = False) -> None:
        if physical and final:
            raise ValueError("Final waits require control steps")
        if type(steps) is not int or steps < 0:
            raise ValueError("Wait.steps must be a nonnegative integer")
        _init_interaction(self, "runtime", InteractionKind.RUNTIME, None, {})
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "physical", physical)
        object.__setattr__(self, "final", final)


class DrawFrames(Interaction):
    """Display labelled env-space xyzw poses; does not change physics."""
    def __init__(self, poses: torch.Tensor, labels: Iterable[str], size: float = .12,
                 *, frame_env_ids: Iterable[int]) -> None:
        labels = tuple(labels)
        if not isinstance(poses, torch.Tensor) or poses.shape != (len(labels), 7):
            raise ValueError("DrawFrames.poses must be a Tensor [labels, 7]")
        if not torch.is_floating_point(poses) or not torch.isfinite(poses).all():
            raise ValueError("frame poses must be finite floating point values")
        if size <= 0 or any(not isinstance(label, str) or not label.isidentifier() for label in labels):
            raise ValueError("frame labels must be identifiers and size must be positive")
        _init_interaction(self, "runtime", InteractionKind.RUNTIME, None, {})
        frame_env_ids = tuple(frame_env_ids)
        if len(frame_env_ids) != len(labels) or any(type(env) is not int or env < 0 for env in frame_env_ids):
            raise ValueError("frame_env_ids must contain one nonnegative env index per pose")
        object.__setattr__(self, "frame_env_ids", frame_env_ids)
        object.__setattr__(self, "poses", poses)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "size", float(size))


class AttachActor(Interaction):
    """Create a physics fixed joint between an actor and a robot link.

    The interaction only describes the attachment.  The owning
    :class:`ActorManager` resolves the concrete per-environment USD prims at
    execution time, after the robot has reached the grasp pose.
    """

    parent: str
    parent_link: str

    def __init__(
        self,
        target: str,
        parent: str,
        parent_link: str,
        env_ids: Iterable[int] | None = None,
        **metadata: Any,
    ) -> None:
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError("AttachActor.parent must be a non-empty string")
        if not isinstance(parent_link, str) or not parent_link.strip():
            raise ValueError("AttachActor.parent_link must be a non-empty string")
        _init_interaction(self, target, InteractionKind.TOPOLOGY, env_ids, metadata)
        object.__setattr__(self, "parent", parent.strip())
        object.__setattr__(self, "parent_link", parent_link.strip())


class DetachActor(Interaction):
    """Remove a previously created physics attachment for an actor."""

    def __init__(self, target: str, env_ids: Iterable[int] | None = None, **metadata: Any) -> None:
        _init_interaction(self, target, InteractionKind.TOPOLOGY, env_ids, metadata)


class SetVelocity(Interaction):
    velocity: torch.Tensor

    def __init__(self, target: str, velocity: torch.Tensor,
                 env_ids: Iterable[int] | None = None, **metadata: Any) -> None:
        if not isinstance(velocity, torch.Tensor) or velocity.ndim not in (1, 2):
            raise TypeError("SetVelocity.velocity must be a Tensor with shape [6] or [N,6]")
        if velocity.shape[-1] != 6 or not torch.is_floating_point(velocity):
            raise ValueError("SetVelocity.velocity must be a floating-point Tensor with 6 values")
        _init_interaction(self, target, InteractionKind.STATE, env_ids, metadata)
        object.__setattr__(self, "velocity", velocity)


class ApplyForce(Interaction):
    force: torch.Tensor
    torque: torch.Tensor

    def __init__(self, target: str, force: torch.Tensor,
                 torque: torch.Tensor | None = None,
                 env_ids: Iterable[int] | None = None, **metadata: Any) -> None:
        if not isinstance(force, torch.Tensor) or force.shape[-1:] != (3,) or not torch.is_floating_point(force):
            raise TypeError("ApplyForce.force must be a floating-point Tensor with last dimension 3")
        torque = torch.zeros_like(force) if torque is None else torque
        if not isinstance(torque, torch.Tensor) or torque.shape != force.shape or not torch.is_floating_point(torque):
            raise TypeError("ApplyForce.torque must be a floating-point Tensor matching force")
        _init_interaction(self, target, InteractionKind.STATE, env_ids, metadata)
        object.__setattr__(self, "force", force)
        object.__setattr__(self, "torque", torque)


class AddActor(Interaction):
    asset_path: Path
    pose: Pose

    def __init__(self, target: str, asset_path: str | Path, pose: Pose,
                 env_ids: Iterable[int] | None = None, **metadata: Any) -> None:
        if not isinstance(pose, Pose):
            raise TypeError("AddActor.pose must be a Pose")
        _init_interaction(self, target, InteractionKind.TOPOLOGY, env_ids, metadata)
        object.__setattr__(self, "asset_path", Path(asset_path))
        object.__setattr__(self, "pose", pose)


class RemoveActor(Interaction):
    def __init__(self, target: str, env_ids: Iterable[int] | None = None, **metadata: Any) -> None:
        _init_interaction(self, target, InteractionKind.TOPOLOGY, env_ids, metadata)


class InteractionQueue:
    def __init__(self) -> None:
        self._pending: deque[Interaction] = deque()

    def submit(self, interaction: Interaction) -> Interaction:
        if not isinstance(interaction, Interaction):
            raise TypeError("InteractionQueue.submit expects an Interaction")
        self._pending.append(interaction)
        return interaction

    def drain(self) -> tuple[Interaction, ...]:
        values = tuple(self._pending)
        self._pending.clear()
        return values


@dataclass
class ActorDeclaration:
    """Actor creation payload; plugins resolve resources and poses before submission."""

    name: str
    actor_type: str
    res_path: Any
    pose: Any = None
    options: dict[str, Any] = field(default_factory=dict)


class CreateScene(Interaction):
    """Resolved scene addition for construction or a Runtime topology boundary.

    Actors carry explicit per-env resource paths and Pose [env,7]; robots carry
    explicit batched poses. Random declarations are resolved by plugins before
    submission. Executors validate ownership/topology and never sample policy.
    expected_revision protects the observation used to plan the interaction.
    """
    def __init__(self, *, actors=(), robots=(), prohibit_areas=(), env_ids=None, expected_revision=None):
        _init_interaction(self, "scene", InteractionKind.TOPOLOGY, env_ids, {})
        object.__setattr__(self, "expected_revision", expected_revision)
        object.__setattr__(self, "actors", tuple(actors))
        object.__setattr__(self, "robots", tuple(robots))
        object.__setattr__(self, "prohibit_areas", tuple(prohibit_areas))


class ReplaceScene(CreateScene):
    """Replace existing actors only in selected envs; preserve logical prim paths."""
    pass


@dataclass(frozen=True)
class VisualPrim:
    """A visual-only USD reference under an actor, with optional local asset inputs."""
    path: str
    usd_path: str
    asset_inputs: tuple[tuple[str, str], ...] = ()


class PlaceScene(Interaction):
    """Resolved batched poses; collision policy runs in the producing plugin."""
    def __init__(self, placements, env_ids=None, *, expected_revision=None, visuals=None):
        _init_interaction(self, "scene", InteractionKind.STATE, env_ids, {})
        object.__setattr__(self, "expected_revision", expected_revision)
        object.__setattr__(self, "placements", tuple(placements))
        object.__setattr__(self, "visuals", dict(visuals or {}))
