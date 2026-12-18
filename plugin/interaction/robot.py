"""Robot creation and collision-checked root placement."""
from roboevolve.interface import CreateScene, PlaceScene
from roboevolve.plugin.plugin_manager import tool
from plugin.common.batch import selected_env_ids
from plugin.interaction.actor import placement_pose, result


@tool("interaction.create_robot", category="interaction")
def create_robot(observation, args, *, resources):
    values = dict(args)
    envs = selected_env_ids(values)
    values.pop("env_ids")
    if "pose" in values:
        values["pose"] = placement_pose(values["pose"], envs)
    from plugin.randomizer.scene import resolve_create
    command = resolve_create(observation, resources, robots=(values,), env_ids=envs)
    observation = yield command
    return result(observation, "creation")


@tool("interaction.place_robot", category="interaction")
def place_robot(observation, args, *, resources):
    envs = selected_env_ids(args)
    pose = placement_pose(args["pose"], envs)
    if pose is None:
        raise ValueError("place_robot requires a pose")
    from plugin.randomizer.scene import resolve_place
    command = resolve_place(observation, resources, (("robot", args["name"], pose),), env_ids=envs)
    observation = yield command
    return result(observation, "placement")


def register(manager):
    from plugin.randomizer.service import register_tools
    register_tools(manager, (create_robot, place_robot))
