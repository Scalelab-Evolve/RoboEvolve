"""Scene synchronization and waiting at the Session command boundary."""
from roboevolve.interface import Sync, Wait
from roboevolve.plugin.plugin_manager import ExecutionSpec, tool


@tool('scene.sync', category='interaction', execution=ExecutionSpec(access='sync'))
def sync(observation, args):
    return Sync()


@tool('scene.wait', category='interaction', execution=ExecutionSpec(console_dispatch='per_env'))
def wait(observation, args):
    """Advance control frames through Runtime while retaining actuator targets."""
    return Wait(args.get('steps', 1))


def register(manager):
    manager.register(sync)
    manager.register(wait)
