"""Re-evaluate architecture declarations through the ordinary plugin interpreter."""
from roboevolve.plugin.plugin_manager import ExecutionSpec, tool
from plugin.common.batch import selected_env_ids
from plugin.interaction.actor import result
from dataclasses import dataclass, field
from plugin.interaction.actor import CreationResult


@dataclass(frozen=True)
class ResampleResult(CreationResult):
    actors: dict = field(default_factory=dict)


@tool('scene.resample', category='interaction', execution=ExecutionSpec(access='reset'))
def resample(observation, args, *, resources):
    from plugin.randomizer.architecture import ArchitecturePlan
    unexpected = args.keys() - {'env_ids', 'plan'}
    if unexpected:
        raise TypeError(f'Unexpected scene.resample arguments: {sorted(unexpected)}')
    plan = args['plan']
    if not isinstance(plan, ArchitecturePlan):
        raise TypeError('scene.resample requires an architecture declaration plan')
    envs = selected_env_ids(args)
    if any(len(rows) != observation.metadata["scene_layout"]["num_envs"] for rows in plan.visuals.values()):
        raise ValueError("Visual assignments require one row per World environment")
    if any(len(rows) != observation.metadata["scene_layout"]["num_envs"] for rows in plan.robot_poses.values()):
        raise ValueError("Robot assignments require one row per World environment")
    if (plan.task_id is None) != (plan.episode_ids is None):
        raise ValueError("task_id and episode_ids must be supplied together")
    if plan.episode_ids is not None:
        from plugin.randomizer import episode_ids_for_world
        episode_ids_for_world(None, observation.metadata['scene_layout']['num_envs'], assigned=plan.episode_ids)
    # Each background recipe returns one configuration and its associated table.
    batches = ((env,) for env in envs) if plan.background is not None and plan.episode_ids is not None else (envs,)
    for batch in batches:
        observation, failure = yield from _apply_batch(observation, resources, plan, batch)
        if failure is not None:
            return failure
    objects = observation.metadata['scene_layout']['objects']
    return ResampleResult(True, tuple(plan.actors), actors={
        name: objects[f'actor/{name}'] for name in plan.actors})


def _apply_batch(observation, resources, plan, envs):
    from plugin.randomizer.scene import resolve_create
    from roboevolve.interface import CreateScene, ReplaceScene, PlaceScene
    metadata = observation.metadata['scene_layout']
    declarations = plan.selected_actors(envs, metadata['num_envs'])
    background = None
    if plan.background is not None:
        from dataclasses import replace
        from plugin.randomizer.declarations import actor_parameters
        if plan.episode_ids is None:
            seed = None if metadata['seed'] is None else metadata['seed'] + metadata['revision']
        else:
            from plugin.randomizer import episode_rng
            seed = episode_rng(plan.task_id, plan.episode_ids[envs[0]]).getrandbits(63)
        options, background, _, _ = plan.background.resolve_selected(resources, seed=seed,
            env_ids=envs, num_envs=metadata['num_envs'])
        # The scene choice is a parent of the table choice. Preserve this edge
        # when collection calibration resolves a table to explicit env rows.
        if 'table' in options:
            table = dict(options['table'])
            path, pose = actor_parameters(table.pop('res_path', None), table.pop('pose', None),
                random_actor=table.pop('random_actor', None), random_pose=table.pop('random_pose', None))
            declarations = tuple(replace(item, res_path=path, pose=pose,
                options={**item.options, **table}) if item.name == 'table' else item for item in declarations)
    if declarations or plan.robot_poses:
        from roboevolve.utils.pose import Pose
        roots = {name: Pose([rows[env] for env in envs], device="cpu")
                 for name, rows in plan.robot_poses.items()}
        ids = None if plan.episode_ids is None else tuple(plan.episode_ids[env] for env in envs)
        command = resolve_create(observation, resources, declarations, env_ids=envs, replacing=True,
                                 task_id=plan.task_id, episode_ids=ids, robot_poses=roots)
        additions, replacements = [], []
        placements = [("robot", name, pose) for name, pose in roots.items()]
        for item in command.actors:
            if metadata.get("building") and f'actor/{item.name}' not in metadata['objects']:
                additions.append(item)
                continue
            previous = metadata['objects'][f'actor/{item.name}']['paths']
            same = all(resources.resolve_actor_path(item.actor_type, previous[env]) ==
                       resources.resolve_actor_path(item.actor_type, path)
                       for env, path in zip(envs, item.res_path, strict=True))
            if same:
                placements.append(('actor', item.name, item.pose))
            else:
                replacements.append(item)
        if replacements:
            observation = yield ReplaceScene(actors=tuple(replacements), env_ids=envs,
                                              expected_revision=command.expected_revision)
            outcome = result(observation, 'creation')
            if not outcome:
                return observation, outcome
        if additions:
            observation = yield CreateScene(actors=additions, env_ids=envs,
                expected_revision=observation.metadata['scene_layout']['revision'])
    else:
        placements = []
    if placements or plan.visuals:
        visuals = {name: tuple(rows[env] for env in envs) for name, rows in plan.visuals.items()}
        observation = yield PlaceScene(placements, envs, visuals=visuals)
    if background:
        from roboevolve.interface import SetBackground
        observation = yield SetBackground(background, envs)
    if plan.native_poses:
        from roboevolve.utils.pose import Pose
        from plugin.randomizer.declarations import SurfaceRelativePose
        placements = []
        for name, pose in plan.native_poses.items():
            if isinstance(pose, SurfaceRelativePose):
                surface = Pose(observation.read(f'actor/{pose.on}/surface_pose', env_ids=envs).cpu())
                local = Pose(pose.pose, device='cpu')[:].reshape(-1, 7)
                if len(local) != 1:
                    local = local[list(envs)]
                pose = Pose.from_matrix(surface.to_transformation_matrix()
                    @ Pose(local).to_transformation_matrix())
            else:
                pose = pose if isinstance(pose, Pose) else Pose(pose, device='cpu')
                values = pose[:].reshape(-1, 7)
                pose = Pose(values.expand(len(envs), -1).clone() if len(values) == 1 else values[list(envs)].clone())
            placements.append(('actor', name, pose))
        observation = yield PlaceScene(placements, envs)
    return observation, None


def register(manager):
    from plugin.randomizer.service import register_tools
    register_tools(manager, (resample,))
