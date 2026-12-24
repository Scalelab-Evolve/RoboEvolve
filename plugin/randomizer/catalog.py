"""Resource selection policies; directory interpretation belongs to the catalog."""
import random


class ModelSelection(list):
    """Resolved env rows retaining the explicit model candidate set."""
    def __init__(self, assignments, candidates):
        super().__init__(assignments)
        self.candidates = tuple(candidates)


def sample_models(value, category, *, resources, kind="rigid", seed=1234, num_envs=1, exclude=(),
                  task_id=None, episode_ids=None, group_size=1):
    if value is not None:
        ids = value if isinstance(value, (tuple, list)) else (value,)
        if not ids or any(type(item) is not int or item < 0 for item in ids):
            raise ValueError("Model IDs must be nonnegative integers")
        if isinstance(value, (tuple, list)) and len(value) != num_envs:
            raise ValueError(f"{category}: expected {num_envs} per-env model IDs")
        if isinstance(value, ModelSelection):
            return ModelSelection(value, value.candidates)
        return list(ids) if isinstance(value, (tuple, list)) else [value] * num_envs
    candidates = sorted({int(path.parent.name) for path in resources.actor_candidates(kind, category)
                         if path.parent.name.isdecimal() and int(path.parent.name) not in exclude})
    if not candidates:
        raise FileNotFoundError(f"No available models for {kind}/{category}")
    if episode_ids is None:
        rng = random.Random(f"{seed}:{kind}:{category}")
        selected = [rng.choice(candidates) for _ in range(0, num_envs, group_size)]
    else:
        from .slots import episode_rng
        selected = [episode_rng(task_id, eid).choice(candidates) for eid in episode_ids[::group_size]]
    return ModelSelection([selected[i // group_size] for i in range(num_envs)], candidates)
