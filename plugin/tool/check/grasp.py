"""Read-only grasp predicates. A batch row is an environment, never a finger."""

from dataclasses import dataclass
from math import cos, radians
from typing import Literal

import torch

from plugin.perception import gripper_opening
from roboevolve.utils.pose import Pose

ContactMode = Literal["any", "all"] | int


def contact_mask(points):
    """[..., bodies, pads, xyz] -> [..., pads]. Count a pad once across all bodies."""
    if points.ndim < 3 or points.shape[-1] != 3:
        raise ValueError("Expected contact positions [..., bodies, pads, 3]")
    return torch.isfinite(points).all(-1).any(-2)


def contacts_satisfied(pads, contact_mode: ContactMode = "all"):
    """Apply a minimum contact count to one hand at a time."""
    count = pads.shape[-1]
    required = {"any": 1, "all": count}.get(contact_mode, contact_mode)
    if type(required) is not int or not 1 <= required <= count:
        raise ValueError(f"contact_mode must be 'any', 'all' or an integer in [1, {count}]")
    return pads.sum(-1) >= required


def pad_contacts(points):
    """Return masks and spans for adjacent finger pairs. Missing pairs have zero span."""
    pads = contact_mask(points).unflatten(-1, (-1, 2))
    finite = torch.isfinite(points).all(-1, keepdim=True)
    centers = torch.where(finite, points, 0.).sum(-3) / finite.sum(-3).clamp_min(1)
    centers = centers.unflatten(-2, (-1, 2))
    spans = (centers[..., 0, :] - centers[..., 1, :]).norm(dim=-1)
    return pads, spans.masked_fill(~pads.all(-1), 0.)


def grasp_aperture_fits(obs, arm, width, *, robot="robot", travel=.045, clearance=.015):
    """Parallel jaws with equal finger travel in metres. Defaults are for ALOHA."""
    aperture = travel * gripper_opening(obs, robot, arm).sum(-1)
    return aperture.reshape((-1,) + (1,) * (width.ndim - 1)) <= width + clearance


@dataclass(frozen=True)
class ActorKeys:
    """Keys or preselected tensors for different targets in the same batch."""
    pose: str | torch.Tensor
    contacts: str | torch.Tensor
    center: tuple[float, float, float] = (0., 0., 0.)


@dataclass(frozen=True)
class RobotKeys:
    wrist: str
    pads: tuple[int, ...]
    arm: str
    robot: str = "robot"
    tcp: tuple[float, float, float] = (0., 0., 0.)
    travel: float | None = None

    def __post_init__(self):
        if not self.pads or min(self.pads) < 0 or len(set(self.pads)) != len(self.pads):
            raise ValueError("Expected distinct, non-negative pad indices")
        if self.travel is not None and (len(self.pads) != 2 or self.travel <= 0):
            raise ValueError("Aperture measurement requires two pads and positive finger travel")


def paired_grasps(obs, centers, points, hands, *, min_span, max_distance):
    """Return pad masks and confirmed grasps for [env, ..., hand] batches."""
    if centers.shape != (*points.shape[:-3], 3):
        raise ValueError("Expected a grasp center per environment and object")
    indices = tuple(index for hand in hands for index in hand.pads)
    if not hands or any(len(hand.pads) != 2 or hand.travel is None for hand in hands):
        raise ValueError("Each hand needs two pad indices and finger travel")
    if indices != tuple(range(points.shape[-2])):
        points = points[..., list(indices), :]
    pads, spans = pad_contacts(points)
    confirmed = pads.all(-1) & (spans > min_span)
    for i, hand in enumerate(hands):
        wrist = Pose(obs.read(hand.wrist))
        tcp = wrist.p + wrist.R @ wrist.p.new_tensor(hand.tcp)
        tcp = tcp.reshape(len(tcp), *([1] * (centers.ndim - 2)), 3)
        confirmed[..., i] &= (centers - tcp).norm(dim=-1) < max_distance
        confirmed[..., i] &= grasp_aperture_fits(obs, hand.arm, spans[..., i], robot=hand.robot, travel=hand.travel)
    return pads, confirmed


@dataclass(frozen=True)
class GraspSample:
    pads: torch.Tensor
    near: torch.Tensor
    relative: torch.Tensor
    aperture: torch.Tensor | None
    span: torch.Tensor | None


def measure_grasp(obs, actor_keys: ActorKeys, robot_keys: RobotKeys, *, max_distance: float):
    """Measure one hand. Actor and wrist must use the same coordinate frame."""
    def read(key):
        return obs.read(key) if isinstance(key, str) else key

    points = read(actor_keys.contacts)[..., list(robot_keys.pads), :]
    if points.ndim != 4:
        raise ValueError("Expected [env, bodies, pads, 3] for a single actor")
    actor = Pose(read(actor_keys.pose))
    wrist = Pose(obs.read(robot_keys.wrist))
    if not (len(points) == len(actor.p) == len(wrist.p)):
        raise ValueError("Actor, wrist and contact observations must have matching batches")
    relative = actor.rebase(to_coord=wrist)
    center = relative.p + relative.R @ relative.p.new_tensor(actor_keys.center)
    near = (center - center.new_tensor(robot_keys.tcp)).norm(dim=-1) < max_distance
    aperture = span = None
    if robot_keys.travel is not None:
        aperture = robot_keys.travel * gripper_opening(obs, robot_keys.robot, robot_keys.arm).sum(-1)
        masks, spans = pad_contacts(points)
        pads, span = masks[:, 0], spans[:, 0]
    else:
        pads = contact_mask(points)
    return GraspSample(pads, near, relative[:], aperture, span)


def grasp_established(obs, actor_keys: ActorKeys, robot_keys: RobotKeys,
                      contact_mode: ContactMode = "all", *, max_distance: float = .070,
                      clearance=.015, max_opening=None) -> torch.Tensor:
    """Return a bool tensor [env]. A single contact cannot measure a span."""
    sample = measure_grasp(obs, actor_keys, robot_keys, max_distance=max_distance)
    return _established(sample, contact_mode, clearance, max_opening)


def _established(sample, mode, clearance, max_opening):
    valid = sample.near & contacts_satisfied(sample.pads, mode)
    if sample.aperture is not None:
        valid &= torch.isfinite(sample.aperture)
        valid &= ~sample.pads.all(-1) | (sample.aperture <= sample.span + clearance)
    if max_opening is not None:
        if sample.aperture is None:
            raise ValueError("max_opening requires finger travel")
        valid &= sample.aperture <= max_opening
    return valid


@dataclass(frozen=True)
class GraspStatus:
    confirmed: torch.Tensor
    maintained: torch.Tensor
    lost: torch.Tensor


class GraspTracker:
    """One tracker per task and hand. Only full confirmation refreshes the reference."""

    def __init__(self, *, grace_steps, max_slip, max_angle_deg, max_spread, clearance=.015):
        if grace_steps < 0 or min(max_slip, max_spread, clearance) < 0 or not 0 <= max_angle_deg <= 180:
            raise ValueError("Invalid grasp tolerance")
        self.grace_steps = grace_steps
        self.max_slip = max_slip
        self.min_dot = cos(radians(max_angle_deg) / 2)
        self.max_spread = max_spread
        self.clearance = clearance
        self._anchors = {}

    def reset(self, env_ids=None):
        if env_ids is None:
            self._anchors.clear()
        else:
            for env in env_ids:
                self._anchors.pop(env, None)

    def update(self, obs, sample: GraspSample, *, establish=False):
        """Start only on full contact. A partial touch cannot establish or finish a grasp."""
        revision = obs.metadata.get("revision")
        full = _established(sample, "all", self.clearance, None)
        env_ids = tuple(obs.env_ids)
        if len(env_ids) != len(full) or len(set(env_ids)) != len(env_ids):
            raise ValueError("Expected one distinct environment ID per grasp sample")

        # Keep the state on the observation device, including for reordered subsets.
        relative = sample.relative.detach()
        opening = sample.aperture.detach() if sample.aperture is not None else torch.zeros_like(relative[:, 0])
        zero = torch.zeros_like(full, dtype=torch.long)
        if establish:
            self._store(env_ids, full, zero, relative, opening, revision)
            return GraspStatus(full, full, torch.zeros_like(full))

        # Count partial-contact observations per hand, even with physics decimation.
        empty = (full.new_tensor(False), zero.new_zeros(()), relative.new_zeros(7), opening.new_zeros(()), None)
        previous = [self._anchors.get(env, empty) for env in env_ids]
        active, age, reference, aperture = (torch.stack(column) for column in zip(*(row[:4] for row in previous)))
        if revision is None:
            age += 1
        else:
            active &= full.new_tensor([last is None or revision >= last for *_, last in previous])
            age += age.new_tensor([revision != last for *_, last in previous])
        confirmed = active & full
        partial = sample.pads.any(-1) & ~sample.pads.all(-1)
        stable = (
            (age <= self.grace_steps)
            & ((relative[:, :3] - reference[:, :3]).norm(dim=-1) <= self.max_slip)
            & ((relative[:, 3:] * reference[:, 3:]).sum(-1).abs() >= self.min_dot)
            & (opening <= aperture + self.max_spread)
        )
        maintained = confirmed | (active & partial & sample.near & stable)
        self._store(env_ids, maintained, torch.where(confirmed, zero, age),
                    torch.where(confirmed[:, None], relative, reference),
                    torch.where(confirmed, opening, aperture), revision)
        return GraspStatus(confirmed, maintained, active & ~maintained)

    def _store(self, env_ids, active, age, reference, aperture, revision):
        for env, valid, count, pose, gap in zip(env_ids, active, age, reference, aperture, strict=True):
            self._anchors[env] = (valid.clone(), count.clone(), pose.clone(), gap.clone(), revision)
