"""Reset only the env selection supplied by the Session boundary."""
from roboevolve.interface import Reset, UpdateResetState, SetBackground
from plugin.common import ExecutionSpec, tool
from plugin.common.batch import selected_env_ids


@tool("scene.reset", category="interaction", execution=ExecutionSpec(access="reset"))
def reset(observation, args):
    unexpected = args.keys() - {"env_ids", "mask"}
    if unexpected:
        raise TypeError(f"Unexpected scene.reset arguments: {sorted(unexpected)}")
    return Reset(selected_env_ids(args), mask=args.get("mask"))


@tool("scene.update_reset_state", category="interaction", execution=ExecutionSpec(access="reset"))
def update_reset_state(observation, args):
    unexpected = args.keys() - {"env_ids"}
    if unexpected:
        raise TypeError(f"Unexpected scene.update_reset_state arguments: {sorted(unexpected)}")
    return UpdateResetState(selected_env_ids(args))


@tool('scene.set_background', category='interaction', execution=ExecutionSpec(access='reset'))
def set_background(observation, args):
    unexpected = args.keys() - {'env_ids', 'configuration'}
    if unexpected:
        raise TypeError(f'Unexpected scene.set_background arguments: {sorted(unexpected)}')
    return SetBackground(args['configuration'], selected_env_ids(args))


def register(manager):
    manager.register(reset)
    manager.register(update_reset_state)
    manager.register(set_background)
