"""Typed Action/Interaction builders; only the interpreter submits commands."""
from roboevolve.interface import ActionCommand, ActionType, ControlGroup, Interaction
from roboevolve.plugin.plugin_manager import tool
from plugin.common.batch import selected_env_ids


@tool("action")
def action(observation, args):
    """Build a trajectory for the selected env batch; Cartesian motion uses skill.move_to_pose."""
    if "groups" in args:
        if "qpos" in args or "valid_mask" in args:
            raise ValueError("Specify either groups or qpos/valid_mask")
        return ActionCommand(observation.metadata["world_id"], selected_env_ids(args), args["robot"],
                             groups=args["groups"], metadata=args.get("metadata", {}),
                             set_state=args.get("set_state", False))
    return ActionCommand(observation.metadata["world_id"], selected_env_ids(args), args["robot"],
                         groups={"joint": ControlGroup(args["qpos"], args.get("valid_mask"), ActionType.QPOS)},
                         metadata=args.get("metadata", {}), set_state=args.get("set_state", False))


@tool("interaction")
def interaction(observation, args):
    value = args["interaction"]
    if not isinstance(value, Interaction):
        raise TypeError("interaction must be a typed Interaction")
    return value


def register(manager):
    manager.load_modules(("skill.debug",))
    for definition in (action, interaction):
        manager.register(definition)
