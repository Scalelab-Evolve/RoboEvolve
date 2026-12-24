"""Asset, pose and background randomization; all placement uses Layout validation."""
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
import random
from typing import TYPE_CHECKING

from .slots import EpisodeRandomizer, RandomSlots, RandomSlotSwap, episode_ids_for_world, episode_rng, jitter_xy, sample_valid

if TYPE_CHECKING:
    from .declarations import ActorDeclaration, RandomActor, RandomClothPose, RandomPose, SurfaceRelativePose, SceneLayout, actor_parameters
    from .layout import Layout, LayoutAsset, LayoutResult, PlacementError, ProhibitArea


def __getattr__(name):
    # Catalog/config reads must not import the SDK-backed placement implementation.
    if name in {"ActorDeclaration", "RandomActor", "RandomClothPose", "RandomPose", "SurfaceRelativePose", "SceneLayout", "actor_parameters"}:
        module = ".declarations"
    elif name in {"Layout", "LayoutAsset", "LayoutResult", "PlacementError", "ProhibitArea"}:
        module = ".layout"
    elif name in {'ArchitecturePlan', 'SceneRecipe'}:
        module = '.architecture'
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


@dataclass(frozen=True)
class RandomBackground:
    """Sample a rig declaration; BackgroundManager controls its world/env scope."""
    candidates: tuple

    def __post_init__(self):
        if isinstance(self.candidates, (str, bytes, dict)) or not self.candidates:
            raise ValueError("RandomBackground requires a nonempty sequence of rigs")
        object.__setattr__(self, "candidates", tuple(self.candidates))

    def resolve(self, *, seed=None):
        return deepcopy(random.Random(seed).choice(self.candidates))


def register(manager):
    # Interaction tools emit serializable declarations; Runtime validates before mutation.
    manager.load_modules(("interaction.actor", "interaction.layout"))


__all__ = ["EpisodeRandomizer", "RandomSlots", "RandomSlotSwap", "episode_ids_for_world", "episode_rng", "jitter_xy", "sample_valid", "ArchitecturePlan", "SceneRecipe", "RandomActor", "RandomClothPose", "RandomPose", "SurfaceRelativePose", "RandomBackground", "ActorDeclaration", "SceneLayout",
           "Layout", "LayoutAsset", "LayoutResult", "PlacementError", "ProhibitArea", "actor_parameters"]
