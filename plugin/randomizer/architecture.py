"""Architecture-owned scene choices and replayable resource/placement declarations.

A recipe is configuration, never an already selected scene. Resolution happens
inside the World architecture phase with the World's resource catalog and seed.
"""
from copy import deepcopy
from dataclasses import dataclass, field, replace


@dataclass
class BackgroundRecipe:
    declaration: object

    def resolve_selected(self, resources, *, seed, env_ids, num_envs):
        from roboevolve.scene.background import read_background_config
        return {}, read_background_config(self.declaration.resolve(seed=seed), assets_root=resources.assets_root), None, None


@dataclass
class SceneRecipe:
    task: str
    options: dict = field(default_factory=dict)
    catalog: str | None = None
    scene_id: str | None = None
    random_task_assets: bool = False
    background: dict | None = None
    placement: dict | None = None
    capture: dict = field(default_factory=dict)
    shared_table: bool = False

    def resolve_selected(self, resources, *, seed, env_ids, num_envs):
        recipe = deepcopy(self)
        for key, value in tuple(recipe.options.items()):
            if (key.endswith(('_id', '_ids')) and isinstance(value, (list, tuple))
                    and len(value) == num_envs):
                recipe.options[key] = [value[env] for env in env_ids]
        table = recipe.options.get('table', {})
        for key in ('res_path', 'pose'):
            value = table.get(key)
            if isinstance(value, (list, tuple)) and len(value) == num_envs and (
                    key == 'res_path' or isinstance(value[0], (list, tuple))):
                table[key] = [value[env] for env in env_ids]
        return recipe.resolve(resources, seed=seed, num_envs=len(env_ids))

    def resolve(self, resources, *, seed, num_envs, episode_ids=None):
        from plugin.randomizer.scene_pool import DEFAULT_TASK_CONFIG, select_scene
        from omegaconf import OmegaConf
        if self.catalog is None:
            if self.scene_id is not None or self.random_task_assets:
                raise ValueError('Scene sampling requires a scene catalog')
            return deepcopy(self.options), deepcopy(self.background), None, None
        options, background, spacing, record = select_scene(self.task, resources=resources,
            seed=seed, num_envs=num_envs, task_options=self.options, episode_ids=episode_ids,
            pool_path=DEFAULT_TASK_CONFIG if self.catalog == 'default' else self.catalog,
            scene_id=self.scene_id, random_task_assets=self.random_task_assets,
            background_settings=(self.background or {}).get('settings'))
        if self.placement is not None:
            from plugin.randomizer.collection import resolve_collection_scene
            config = dict(task=self.task, seed=seed, num_envs=num_envs, task_options=deepcopy(self.options),
                task_config=self.catalog, scene_id=record['scene_id'], random_task_assets=self.random_task_assets,
                placement=deepcopy(self.placement), capture=deepcopy(self.capture))
            record['placement'] = resolve_collection_scene(config, resources, selected=(options, background, spacing, record),
                                                            shared_table=self.shared_table, episode_ids=episode_ids)
            options = config['task_options']
        calibrated = background['3dgs']
        background = OmegaConf.to_container(OmegaConf.merge(background,
            {'3dgs': (self.background or {}).get('3dgs', {})}), resolve=True)
        background['3dgs'].update({key: calibrated[key] for key in
            ('enabled','asset','pose','scale','seed','exclusion_boxes','collision','depth_composite')
            if key in calibrated})
        record['background_config'] = deepcopy(background)
        record['background_collision'] = ('visual_only' if background['3dgs'].get('collision') == {'boxes': []}
                                          else 'configured')
        return options, background, spacing, record


@dataclass
class EpisodeLayout:
    """Concrete actor declarations for one episode, independent of its World row."""

    actors: dict = field(default_factory=dict)
    visuals: dict = field(default_factory=dict)
    robot_poses: dict = field(default_factory=dict)

    def actor(self, name, kind, path, pose, *, visual=None, **options):
        from roboevolve.interface import ActorDeclaration

        if name in self.actors:
            raise ValueError(f"Duplicate episode actor: {name}")
        if isinstance(path, (list, tuple)) or len(pose) != 7:
            raise ValueError(f"{name}: expected one asset path and one xyz/xyzw pose")
        self.actors[name] = ActorDeclaration(name, kind, str(path), tuple(pose), options)
        if visual is not None:
            self.visuals[name] = visual


@dataclass
class ArchitecturePlan:
    """Ordered declarations with support dependencies, retained after construction.

    Concrete per-env path/pose arrays are assignments, not candidate sets. Only
    RandomActor and RandomPose denote sampling. Runtime tools resolve a complete
    proposal before submitting any mutations.
    """
    actors: dict = field(default_factory=dict)
    native_poses: dict = field(default_factory=dict)
    background: object = None
    scene_id: str | None = None
    task_id: str | None = None
    episode_ids: tuple | None = None
    # One visual child per actor and environment, independent of physics variants.
    visuals: dict = field(default_factory=dict)
    robot_poses: dict = field(default_factory=dict)

    @classmethod
    def from_episodes(cls, task_id, episode_ids, layouts, previous=None):
        """Transpose changed episode declarations into World-ordered actor batches."""
        count = len(episode_ids)
        if previous is None:
            if layouts.keys() != set(range(count)):
                raise ValueError("Initial episode layouts must cover every environment")
            schema = layouts[0]
        else:
            schema = previous
        for env, layout in layouts.items():
            if layout.actors.keys() != schema.actors.keys() or layout.visuals.keys() != schema.visuals.keys():
                raise ValueError(f"Environment {env} has different actor or visual names")
            if layout.robot_poses.keys() != schema.robot_poses.keys():
                raise ValueError(f"Environment {env} has different robot names")

        plan = cls(task_id=task_id, episode_ids=episode_ids)
        for name, spec in schema.actors.items():
            paths = [None] * count if previous is None else list(spec.res_path)
            poses = [None] * count if previous is None else list(spec.pose)
            for env, layout in layouts.items():
                item = layout.actors[name]
                if (item.actor_type, item.options) != (spec.actor_type, spec.options):
                    raise ValueError(f"{name}: incompatible actor type or options in environment {env}")
                paths[env], poses[env] = item.res_path, item.pose
            plan.actors[name] = replace(spec, res_path=tuple(paths), pose=poses)
        # Visuals can also belong to actors already declared in architecture().
        for field_name in ("visuals", "robot_poses"):
            for name, values in getattr(schema, field_name).items():
                rows = [None] * count if previous is None else list(values)
                for env, layout in layouts.items():
                    rows[env] = getattr(layout, field_name)[name]
                getattr(plan, field_name)[name] = tuple(rows)
        return plan

    def actor(self, name, kind, path, pose, options):
        from roboevolve.interface import ActorDeclaration
        from plugin.randomizer.declarations import actor_parameters
        options = dict(options)
        path, pose = actor_parameters(path, pose, random_actor=options.pop('random_actor', None),
                                     random_pose=options.pop('random_pose', None))
        self.actors[name] = ActorDeclaration(name, kind, path, pose, options)

    def selected_actors(self, env_ids, num_envs):
        from plugin.randomizer.declarations import RandomClothPose, RandomPose
        from roboevolve.utils.pose import Pose
        import torch
        result = []
        for item in self.actors.values():
            path, pose = item.res_path, item.pose
            if isinstance(path, (list, tuple)):
                if len(path) != num_envs:
                    raise ValueError(f'{item.name}: explicit assets require one row per World env')
                path = tuple(path[env] for env in env_ids)
            if pose is not None and not isinstance(pose, (RandomClothPose, RandomPose)):
                values = pose[:] if isinstance(pose, Pose) else torch.as_tensor(pose)
                values = values.reshape(-1, 7)
                if values.shape[0] == 1:
                    values = values.expand(len(env_ids), -1).clone()
                elif values.shape[0] == num_envs:
                    values = values[list(env_ids)].clone()
                else:
                    raise ValueError(f'{item.name}: pose row count does not match World')
                pose = Pose(values)
            result.append(replace(item, res_path=path, pose=pose))
        return tuple(result)
