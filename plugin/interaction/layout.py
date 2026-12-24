"""Atomic placement of dependent objects and prohibit-area registration."""
from roboevolve.interface import CreateScene, PlaceScene
from roboevolve.plugin.plugin_manager import tool
from plugin.common.batch import selected_env_ids
from plugin.interaction.actor import placement_pose, result


@tool("interaction.place_objects", category="interaction")
def place_objects(observation, args, *, resources):
    envs = selected_env_ids(args)
    placements = tuple((kind, name, placement_pose(pose, envs))
                       for kind, values in (("actor", args.get("actors", {})), ("robot", args.get("robots", {})))
                       for name, pose in values.items())
    if any(pose is None for _, _, pose in placements):
        raise ValueError("place_objects requires explicit poses or random declarations")
    from plugin.randomizer.scene import resolve_place
    options = {key: args[key] for key in ("retry_pair", "task_id", "episode_ids") if key in args}
    command = resolve_place(observation, resources, placements, env_ids=envs, **options)
    observation = yield command
    return result(observation, "placement")


@tool("interaction.prohibit_area", category="interaction")
def prohibit_area(observation, args, *, resources):
    from plugin.randomizer.scene import resolve_create
    command = resolve_create(observation, resources, env_ids=selected_env_ids(args),
        areas=((args["name"], args["polygon"], args.get("on")),))
    observation = yield command
    return result(observation, "creation")


def register(manager):
    from plugin.randomizer.service import register_tools
    register_tools(manager, (place_objects, prohibit_area))
