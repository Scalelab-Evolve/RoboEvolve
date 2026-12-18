"""Discrete layouts for authored slots and independent per-environment draws."""

from contextlib import contextmanager
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class RandomSlots:
    """Choose a target, place its peers without replacement, then fill in actor order.

    Each source maps the same ordered slot identifiers to poses. Only candidate
    actors are randomized. Other actors take the remaining slots in declaration order.
    """

    actors: tuple[str, ...]
    candidates: tuple[str, ...]
    layouts: dict
    target_slots: tuple
    candidate_slots: tuple

    def __post_init__(self):
        if not self.layouts or not self.candidates or not self.target_slots:
            raise ValueError("Expected layouts, candidate actors and target slots")
        for items in (self.actors, self.candidates, self.target_slots, self.candidate_slots):
            if len(set(items)) != len(items):
                raise ValueError("Duplicate actor or slot")
        if not set(self.candidates) <= set(self.actors):
            raise ValueError("Unknown candidate actor")
        if not set(self.target_slots) <= set(self.candidate_slots) or len(self.candidates) > len(self.candidate_slots):
            raise ValueError("Candidate slots must cover the target slots and fit every candidate")
        for layout in self.layouts.values():
            if len(layout) != len(self.actors) or not set(self.candidate_slots) <= layout.keys():
                raise ValueError("Each layout must have one slot per actor and all candidate slots")
            if len({tuple(pose[:3]) for pose in layout.values()}) != len(layout):
                raise ValueError("Slot positions must be distinct")

    def resolve(self, rng: Random):
        source = rng.choice(tuple(self.layouts))
        layout = self.layouts[source]
        target = rng.choice(self.candidates)
        selected = rng.choice(self.target_slots)
        poses = {target: layout[selected]}
        available = list(self.candidate_slots)
        available.remove(selected)
        used = {selected}
        for actor in self.candidates:
            if actor != target:
                slot = available.pop(rng.randrange(len(available)))
                poses[actor] = layout[slot]
                used.add(slot)
        remaining = (pose for slot, pose in layout.items() if slot not in used)
        for actor in self.actors:
            if actor not in poses:
                poses[actor] = next(remaining)
        return poses, target, source


@dataclass(frozen=True)
class RandomSlotSwap:
    """Move one candidate to a reachable slot by exchanging its original occupant."""

    slots: dict
    poses: dict
    candidates: tuple
    target_slots: dict

    def __post_init__(self):
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError("Duplicate candidate actor")
        if len({tuple(pose[:3]) for pose in self.poses.values()}) != len(self.poses):
            raise ValueError("Slot positions must be distinct")
        if not self.candidates or not set(self.candidates) <= self.slots.keys():
            raise ValueError("Expected known candidate actors")
        if len(self.slots) != len(self.poses) or set(self.slots.values()) != self.poses.keys():
            raise ValueError("Every slot must have one occupant and one pose")
        if not self.target_slots or any(not group or not set(group) <= self.poses.keys()
                                        for group in self.target_slots.values()):
            raise ValueError("Expected reachable target slots for each source")

    def resolve(self, rng: Random):
        source = rng.choice(tuple(self.target_slots))
        target = rng.choice(self.candidates)
        slot = rng.choice(self.target_slots[source])
        occupant = next(name for name, cell in self.slots.items() if cell == slot)
        poses = {name: self.poses[cell] for name, cell in self.slots.items()}
        poses[target], poses[occupant] = poses[occupant], poses[target]
        return poses, target, source


def sample_valid(rng, draw, accept, *, attempts=128):
    """Rejection-sample one complete choice, without modifying the layout on failed trials."""
    for _ in range(attempts):
        candidate = draw(rng)
        if accept(candidate):
            return candidate
    raise ValueError(f"No valid sample after {attempts} attempts")


def jitter_xy(rng, pose, *, x, y, accept=None):
    """Uniform XY offsets within half widths in metres, optionally clipped to valid poses."""
    if x < 0 or y < 0:
        raise ValueError("Jitter bounds must be nonnegative")

    def draw(stream):
        return (pose[0] + stream.uniform(-x, x), pose[1] + stream.uniform(-y, y), *pose[2:])

    return draw(rng) if accept is None else sample_valid(rng, draw, accept)


def episode_rng(task_id, episode_id):
    """A fresh stream for the complete episode, independent of World and batch order."""
    if not isinstance(task_id, str) or not task_id or ":" in task_id:
        raise ValueError("Expected a nonempty task ID without ':'")
    if type(episode_id) not in (str, int) or not str(episode_id).strip():
        raise ValueError("Expected a nonempty string or integer episode ID")
    return Random(f"{task_id}:{episode_id}")


def episode_ids_for_world(seed, count, *, assigned=None, occupied=()):
    """Allocate IDs once at launch. Explicit replay IDs never depend on other Worlds."""
    if assigned is not None:
        if isinstance(assigned, (str, bytes)):
            raise ValueError("episode_ids must be a sequence of IDs")
        ids = tuple(assigned)
        if any(type(value) not in (str, int) or not str(value).strip() for value in ids):
            raise ValueError("Expected nonempty string or integer episode IDs")
        if len(ids) != count or len(set(map(str, ids))) != count:
            raise ValueError("Expected one unique episode ID per environment")
        return ids
    available = []
    used = set(map(str, occupied))
    candidate = 0 if seed is None else seed
    while len(available) < count:
        if str(candidate) not in used:
            available.append(candidate)
        candidate += 1
    return tuple(available)


class EpisodeRandomizer:
    """Own ID assignments, never mutable RNG streams. Commit only successful resets."""

    def __init__(self, task_id, episode_ids):
        self.task_id = task_id
        self.episode_ids = episode_ids_for_world(None, len(episode_ids), assigned=episode_ids)
        self._initial = list(self.episode_ids)
        self._rounds = [0] * len(self.episode_ids)
        self._ready = set()
        self._plan = None

    @contextmanager
    def draw_layouts(self, env_ids, sample, *, shuffle=False, episode_ids=None):
        """Run the single-episode hook and stage one plan until the caller accepts it."""
        from .architecture import ArchitecturePlan, EpisodeLayout

        def draw_one(rng):
            layout = EpisodeLayout()
            return sample(rng, layout), layout

        with self.draw(env_ids, draw_one, shuffle=shuffle, episode_ids=episode_ids) as rows:
            if not rows:
                yield {}, None
                return
            layouts = {env: layout for env, (_, layout) in rows.items()}
            plan = ArchitecturePlan.from_episodes(self.task_id, self.episode_ids, layouts, self._plan)
            yield {env: data for env, (data, _) in rows.items()}, plan
            self._plan = plan

    @contextmanager
    def draw(self, env_ids, sample, *, shuffle=False, episode_ids=None):
        """Yield new layouts only for selected rows whose episode needs loading."""
        env_ids = tuple(env_ids)
        if len(set(env_ids)) != len(env_ids) or any(not 0 <= env < len(self.episode_ids) for env in env_ids):
            raise ValueError("Invalid or duplicate environment")
        if episode_ids is not None and shuffle:
            raise ValueError("Specify episode_ids or shuffle, not both")
        ids = list(self.episode_ids)
        roots = self._initial.copy()
        rounds = self._rounds.copy()
        if episode_ids is not None:
            assigned = episode_ids_for_world(None, len(env_ids), assigned=episode_ids)
            for env, value in zip(env_ids, assigned, strict=True):
                ids[env] = roots[env] = value
                rounds[env] = 0
        elif shuffle:
            for env in env_ids:
                if env in self._ready:
                    rounds[env] += 1
                    ids[env] = f"{self._initial[env]}.{rounds[env]}"
        if len(set(map(str, ids))) != len(ids):
            raise ValueError("Duplicate episode IDs in the same World")
        selected = {env: sample(episode_rng(self.task_id, ids[env])) for env in env_ids
                    if env not in self._ready or ids[env] != self.episode_ids[env]}
        previous = self.episode_ids
        self.episode_ids = tuple(ids)
        try:
            yield selected
        except BaseException:
            self.episode_ids = previous
            raise
        self._initial = roots
        self._rounds = rounds
        self._ready.update(env_ids)
