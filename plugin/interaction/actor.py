"""Actor interactions; validation and execution belong to the Runtime boundary."""
from dataclasses import dataclass, field

import torch

from roboevolve.interface import CreateScene, ReplaceScene, PlaceScene
from plugin.randomizer.declarations import ActorDeclaration, RandomPose, actor_parameters
from roboevolve.utils.pose import Pose
from roboevolve.plugin.plugin_manager import tool
from plugin.common.batch import selected_env_ids


@dataclass(frozen=True)
class CreationResult:
    accepted: bool
    names: tuple[str, ...]
    reason: str = ""

    def __bool__(self):
        return self.accepted


def result(observation, key):
    value = observation.metadata[key]
    return CreationResult(value["accepted"], tuple(value["names"]), value.get("reason", ""))


def placement_pose(value, envs):
    """Normalize plugin input before layout planning; commands carry resolved poses."""
    if isinstance(value, dict):
        return RandomPose(**value)
    if isinstance(value, RandomPose) or value is None:
        return value
    if not isinstance(value, (Pose, torch.Tensor)) and len(envs) > 1:
        raise ValueError("Multi-env pose requires an explicit batch Tensor [N,7] or RandomPose")
    pose = value if isinstance(value, Pose) else Pose(value, device="cpu")
    if pose[:].shape != (len(envs), 7) or not torch.isfinite(pose[:]).all():
        raise ValueError("pose requires one finite batch row per selected env, shape [N,7]")
    return pose


@tool("interaction.create_actor", category="interaction")
def create_actor(observation, args, *, resources):
    values = dict(args)
    envs = selected_env_ids(values)
    values.pop("env_ids")
    kind = values.pop("actor_type", None)
    alias = values.pop("type", None)
    if kind is not None and alias is not None:
        raise TypeError("Use actor_type or type, not both")
    kind = kind or alias
    if not isinstance(kind, str) or not kind:
        raise TypeError("create_actor requires actor_type")
    name = values.pop("name", kind)
    path = values.pop("res_path")
    path, pose = actor_parameters(path, values.pop("pose", None),
        random_actor=values.pop("random_actor", None), random_pose=values.pop("random_pose", None))
    pose = placement_pose(pose, envs)
    declaration = ActorDeclaration(name, kind, path, pose, values)
    from plugin.randomizer.scene import resolve_create
    command = resolve_create(observation, resources, (declaration,), env_ids=envs)
    observation = yield command
    return result(observation, "creation")


@tool("interaction.replace_actor", category="interaction")
def replace_actor(observation, args, *, resources):
    values = dict(args)
    envs = selected_env_ids(values)
    values.pop("env_ids")
    name = values.pop("name")
    kind = values.pop("actor_type", values.pop("type", "rigid"))
    path = values.pop("res_path")
    path, pose = actor_parameters(path, values.pop("pose", None),
        random_actor=values.pop("random_actor", None), random_pose=values.pop("random_pose", None))
    pose = placement_pose(pose, envs)
    declaration = ActorDeclaration(name, kind, path, pose, values)
    from plugin.randomizer.scene import resolve_create
    command = resolve_create(observation, resources, (declaration,), env_ids=envs, replacing=True)
    observation = yield command
    return result(observation, "creation")


@tool("interaction.place_actor", category="interaction")
def place_actor(observation, args, *, resources):
    envs = selected_env_ids(args)
    pose = placement_pose(args["pose"], envs)
    if pose is None:
        raise ValueError("place_actor requires a pose")
    from plugin.randomizer.scene import resolve_place
    command = resolve_place(observation, resources, (("actor", args["name"], pose),), env_ids=envs)
    observation = yield command
    return result(observation, "placement")


@dataclass(frozen=True)
class SceneObject:
    """Task reference to one Actor/Robot owning the complete env batch."""
    name: str
    kind: str
    _task: object = field(repr=False)
    creation: CreationResult | None = None

    def __bool__(self):
        return self.creation is None or bool(self.creation)

    @property
    def reason(self):
        return "" if self.creation is None else self.creation.reason

    def set_pose(self, pose):
        if not self:
            raise RuntimeError(f"Scene object {self.name!r} was not created: {self.reason}")
        return self._task._place_object(self.kind, self.name, pose)

    set_poses = set_pose


@tool('interaction.place_authored', category='interaction')
def place_authored(observation, args, *, resources):
    """Reset an authored layout, preserving intentional contacts between actors."""
    envs = selected_env_ids(args)
    placements = tuple(('actor', name, placement_pose(pose, envs))
                       for name, pose in args['poses'].items())
    response = yield PlaceScene(placements, env_ids=envs,
        expected_revision=observation.metadata['scene_layout']['revision'])
    return result(response, 'placement')


def register(manager):
    from plugin.randomizer.service import register_tools
    register_tools(manager, (create_actor, replace_actor, place_actor, place_authored))
