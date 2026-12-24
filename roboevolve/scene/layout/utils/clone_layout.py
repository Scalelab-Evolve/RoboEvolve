"""Feed resolved asset choices to Isaac Lab's native prototype replication."""
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from math import prod
from hashlib import sha256

import numpy as np

from isaaclab import cloner
from isaaclab.sim import MultiAssetSpawnerCfg

from .newton_topology import uses_newton
from .spawner import bind_resource_spawner
from roboevolve.utils.pose import Pose


def _spawn_at_pose(path, cfg, *args, original, pose, **kwargs):
    kwargs.update(translation=pose[:3], orientation=pose[3:])
    return original(path, cfg, *args, **kwargs)


@dataclass
class ExplicitWorlds:
    """Select local variant numbers by prim path after native declaration flattening."""

    assignments: dict[str, tuple[int, ...]]
    original: object

    def world_prototypes(self, prototypes, groups, num_worlds):
        groups = tuple(groups)
        pending = self.assignments.copy()
        columns = [pending.pop(prototypes[group[0]].prim_path, None) for group in groups]
        if pending:
            raise ValueError(f"Unmatched per-env asset paths: {sorted(pending)}")
        # Only unrelated native spawners retain their own selection strategy.
        size = prod(len(group) for group, column in zip(groups, columns) if column is None)
        rows = [[] for _ in range(num_worlds)]
        if size > 1:
            selected = np.asarray(self.original(np.ones(size), num_worlds))
            if selected.shape != (num_worlds,) or np.any((selected < 0) | (selected >= size)):
                raise ValueError("Invalid native variant selection")
        for group, column in reversed(list(zip(groups, columns))):
            if column is None:
                if len(group) == 1:
                    column = (0,) * num_worlds
                else:
                    selected, column = np.divmod(selected, len(group))
            for row, choice in zip(rows, column, strict=True):
                row.append(group[choice])
        return tuple(tuple(reversed(row)) for row in rows)

    def __call__(self, weights, num_worlds):
        if len(weights) != num_worlds:
            raise ValueError("Expected exactly one explicit prototype row per environment")
        return np.arange(num_worlds, dtype=np.int32)


def configure_clone_layout(world, entities):
    """Declare only unique resources; native replication distributes them to envs.

    Dynamic poses are written through native views after initialization. Static
    actors instead include their pose in the prototype, before physics import.
    """
    assignments = {}
    clone_cfg = world.cfg.scene.clone_cfg
    for cfg in world.actor_manager.configs():
        if not cfg.resource_paths:
            continue
        native = entities[cfg.name]
        unique, choices = {}, []
        static = cfg.actor_type in ("static", "prim")
        poses = cfg.pose[:].tolist()
        for env, resource in enumerate(cfg.resource_paths):
            key = (resource, tuple(poses[env]) if static else None)
            if key not in unique:
                unique[key] = len(unique)
            choices.append(unique[key])
        if len(unique) == 1:
            continue
        if cfg.actor_type == "articulation":
            # Different dimensions/pivots require separate native physics
            # properties even when joint/link topology is identical. Shared
            # PhysX replication can leave invalid link poses for some variants.
            # MJWarp imports the selected prototypes in the native replication callback.
            if not (uses_newton(world) and world.cfg.sim.physics.solver_cfg.solver_type == "mujoco_warp"):
                world.cfg.scene.replicate_physics = False
        variants = []
        for resource, pose in unique:
            entry = world.layout_manager.load_actor(cfg.resource_type, resource)
            spawn = deepcopy(native.spawn)
            spawn.usd_path = str(world.layout_manager.prepare_actor(entry).resource.usd_path)
            # Different model directories all use object.usd; the stem is not an ID.
            identity = f"{spawn.usd_path}:{entry.resource.source_prim_path}"
            bind_resource_spawner(spawn, manager=world.layout_manager,
                                  resource_path=spawn.usd_path,
                                  resource_name="spawn_" + sha256(identity.encode()).hexdigest()[:20],
                                  resource_kind=entry.resource.kind,
                                  source_prim_path=entry.resource.source_prim_path,
                                  passthrough=cfg.actor_type == "prim")
            callback = cfg.configure_prim or cfg.metadata.get("configure_prim")
            if callback is not None:
                # Author each prototype, rather than just the wrapper's first return value.
                variant_cfg = deepcopy(native)
                variant_cfg.spawn = spawn
                world._apply_spawn_authoring(variant_cfg, {"configure_prim": callback})
            if pose is not None:
                spawn.func = partial(_spawn_at_pose, original=spawn.func, pose=pose)
            variants.append(spawn)
        native.spawn = MultiAssetSpawnerCfg(assets_cfg=variants, random_choice=False,
                                            activate_contact_sensors=native.spawn.activate_contact_sensors)
        path = cloner.expand_env_regex_ns(native.prim_path, clone_cfg.clone_template)
        assignments[path] = tuple(choices)

    if not assignments:
        return
    from isaaclab.cloner import replicate_session
    if not getattr(replicate_session, "SUPPORTS_EXPLICIT_WORLD_STRATEGY", False):
        raise RuntimeError("Apply script/patches/isaaclab-explicit-worlds.patch before cloning mixed assets")
    if clone_cfg.clone_combinations:
        raise ValueError("Resolved actor randomization cannot be combined with clone_combinations")
    clone_cfg.clone_strategy = ExplicitWorlds(assignments, clone_cfg.clone_strategy)


def apply_initial_actor_poses(world):
    """Set resolved dynamic poses without changing geometry or rebuilding physics."""
    for cfg in world.actor_manager.configs():
        if cfg.actor_type not in ("static", "prim") and (cfg.resource_paths or isinstance(cfg.pose, Pose)):
            world.actor_manager.get(cfg.name).set_poses(cfg.pose, frame="env" if cfg.resource_paths else cfg.frame)
