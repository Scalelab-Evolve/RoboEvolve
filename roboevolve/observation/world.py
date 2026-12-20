"""World-owned tensor observations, addressed relative to the world/ mount."""
from __future__ import annotations

import torch

from roboevolve.observation.utils.values import encode_label
from roboevolve.utils.routing import PathRouter


class WorldObservationSource:
    def __init__(self, world_id, env_count, state):
        self.world_id, self.env_count, self.state = world_id, env_count, state
        self.router = PathRouter()
        self.router.register("id", lambda rows: encode_label(world_id, len(rows)))
        self.router.register("physics_step_count", lambda rows: torch.full(
            (len(rows),), self.state().physics_step_count, dtype=torch.int64))
        self.router.register("simulation_time", lambda rows: torch.full(
            (len(rows),), self.state().simulation_time, dtype=torch.float64))
        self.router.register("control_dt", lambda rows: torch.full(
            (len(rows),), self.state().metadata["control_dt"], dtype=torch.float64))
        self.router.register("episode_id", self._episode_ids)

    def _episode_ids(self, rows):
        ids = self.state().metadata["episode_ids"]
        return torch.tensor([ids[i] for i in rows], dtype=torch.int64)

    def available_keys(self):
        state = self.state()
        if state is None or not hasattr(state, "simulation_time"):
            return ()
        keys = ["id", "physics_step_count", "simulation_time"]
        metadata = getattr(state, "metadata", {})
        if "episode_ids" in metadata:
            keys.append("episode_id")
        if "control_dt" in metadata:
            keys.append("control_dt")
        return tuple(keys)

    def prepare_observations(self, keys):
        pass

    def read_observation(self, key, *, env_ids=None):
        rows = range(self.env_count) if env_ids is None else env_ids
        return self.router.read(key, rows=rows)
