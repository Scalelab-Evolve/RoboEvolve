"""Partition an ALOHA collection by calibrated background."""
from copy import deepcopy
from pathlib import Path
import random


def scene_worlds(config):
    """Divide the total env budget over reviewed 3DGS scenes. An explicit scene wins."""
    from plugin.randomizer.scene_catalog import DEFAULT_TASK_CONFIG, load_task_profile

    from task.registry import ALOHA_TASKS
    if config.get("task") not in ALOHA_TASKS:
        return [config]
    limit = config.get("num_scenes")
    if limit is not None and limit < 1:
        raise ValueError('num_scenes must be positive')
    source = config.get('task_config')
    if not source or config.get('scene_id') or config.get('background', {}).get('mode') == 'hdr':
        return [config]
    if config['num_envs'] == 1 and limit is None:
        return [config]
    profile = load_task_profile(config['task'], DEFAULT_TASK_CONFIG if source == 'default' else source)
    rooms = list(profile['scenes'])
    if len(rooms) < 2:
        return [config]
    rng = random.Random(config['seed'])
    rng.shuffle(rooms)
    rooms = rooms[:limit]
    total = config['num_envs']
    base, extra = divmod(total, len(rooms))
    return [dict(config, scene_id=room, num_envs=base + (i < extra), seed=rng.randrange(2**31))
            for i, room in enumerate(rooms[:total])]


def scene_args(args):
    """Isolate per-world recording paths and reports for collection and evaluation."""
    worlds = scene_worlds(args.resolved_config)
    if worlds[0] is args.resolved_config:
        return [args]
    result = []
    for world in worlds:
        child = deepcopy(args)
        room = world['scene_id']
        for key in ('scene_id', 'seed', 'num_envs'):
            setattr(child, key, world[key])
            child.resolved_config[key] = world[key]
        if len(worlds) == 1:
            return [child]
        directory = Path(args.trajectory_dir or args.data['path']) / 'worlds' / room
        child.trajectory_dir = directory
        child.data['path'] = str(directory)
        child.resolved_config.update(data=child.data, trajectory_dir=str(directory))
        if args.report:
            child.report = args.report.parent / 'worlds' / room / args.report.name
            child.resolved_config['report'] = str(child.report)
        result.append(child)
    return result
