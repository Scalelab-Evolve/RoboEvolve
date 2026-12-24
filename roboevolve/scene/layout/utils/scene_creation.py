"""Validate scene additions, then rebuild native views at one command boundary."""
from __future__ import annotations

from copy import deepcopy

import torch

from roboevolve.utils.pose import Pose


def create_scene(world, command):
    """Placement rejection leaves the stage and physics untouched."""
    if command.actors and not command.robots:
        from roboevolve.scene.layout.utils.actor_editing import edit_actors
        return edit_actors(world, command)
    if command.env_ids is not None and command.env_ids != tuple(range(world.cfg.scene.num_envs)):
        raise ValueError("Selected-env creation supports actors only")
    from roboevolve.scene.scene import EnvBuilder
    names = tuple(actor.name for actor in command.actors) + tuple(robot["name"] for robot in command.robots)
    existing = set(world.actor_manager.names()) | set(world.robot_manager.names()) | set(world.sensor_manager.names())
    def reject(reason):
        world._metadata["creation"] = {"accepted": False, "names": names, "reason": str(reason)}
        world._revision += 1
    if len(set(names)) != len(names) or existing.intersection(names):
        reject("Scene component names must be unique; creation does not replace existing actors or robots.")
        return
    _check_revision(world, command)
    builder = EnvBuilder()
    builder._layout_manager = world.layout_manager
    count = world.cfg.scene.num_envs
    for declaration in command.robots:
        builder.declare_robot(**declaration)
    entries, poses = resolved_actors(world.layout_manager, command.actors, count)
    builder.materialize_actors(entries, poses, declarations=command.actors)
    cfgs = (*builder.actor_cfgs, *builder.robot_cfgs, *builder.sensor_cfgs)
    if not cfgs:
        world.layout_source.areas.extend(command.prohibit_areas)
        world._metadata["creation"] = {"accepted": True, "names": names}
        world._revision += 1
        return
    _commit(world, builder)
    world.layout_source.areas.extend(command.prohibit_areas)
    world._creation_sequence += 1
    world._metadata["creation"] = {"accepted": True, "names": names}
    world._topology_generation += 1
    world._revision += 1


def _commit(world, builder):
    """Retain existing state across a stop/rebind transaction; never run task physics."""
    from isaaclab.utils import instantiate
    from isaaclab.assets import ArticulationCfg, RigidObjectCfg
    from isaaclab.sensors import SensorBaseCfg
    from isaaclab.sim.utils.stage import get_current_stage
    from isaaclab import sim as sim_utils
    from roboevolve.scene.robot.base_robot import BaseRobotCfg
    from pxr import Sdf
    from roboevolve.scene.scene import _apply_scene_layout
    from roboevolve.scene.sensor import SensorCfg
    from roboevolve.scene.sensor.isaaclab import snapshot_camera_views, restore_camera_views

    state = world.scene.get_state(is_relative=False)
    cameras = snapshot_camera_views(world.scene)
    controls = {robot.name: deepcopy(robot.storage) for robot in world.robot_manager.values()}
    initial = deepcopy(world._initial_state)
    static_poses = {actor.name: actor.get_poses(frame="env")[:].clone()
                    for actor in world.actor_manager.values() if actor.cfg.actor_type in ("static", "prim")}
    cfgs = (*builder.actor_cfgs, *builder.robot_cfgs, *builder.sensor_cfgs)
    try:
        world.sim.stop()
        # Existing managers rebind their borrowed native views after the backend restarts.
        for manager in (world.actor_manager, world.robot_manager, world.sensor_manager):
            manager._initialized = False
        for cfg in builder.actor_cfgs:
            world.actor_manager.create(cfg)
        for cfg in builder.robot_cfgs:
            world.robot_manager.create(cfg)
        for cfg in builder.sensor_cfgs:
            world.sensor_manager.create(cfg)
        natives = world.create_env(cfgs=cfgs)
        stage = get_current_stage()
        # New entities are authored across the batch before new tensor views exist.
        for cfg in cfgs:
            name = cfg.scene_name if isinstance(cfg, SensorCfg) else cfg.name
            native = natives.get(name)
            if native is None:
                raise ValueError(f"Cannot add unspawned component {cfg.name!r}")
            expression = native.prim_path
            source = expression.replace("{ENV_REGEX_NS}", world.scene.env_prim_paths[0])
            for env in range(1, world.cfg.scene.num_envs):
                destination = expression.replace("{ENV_REGEX_NS}", world.scene.env_prim_paths[env])
                Sdf.CopySpec(stage.GetRootLayer(), source, stage.GetRootLayer(), destination)
            if isinstance(cfg, BaseRobotCfg):
                values = cfg.pose[:] if isinstance(cfg.pose, Pose) else Pose(cfg.pose, device="cpu")[:]
                values = values.expand(world.cfg.scene.num_envs, -1)
                for env, value in enumerate(values):
                    path = expression.replace("{ENV_REGEX_NS}", world.scene.env_prim_paths[env])
                    sim_utils.standardize_xform_ops(stage.GetPrimAtPath(path),
                        translation=tuple(value[:3].tolist()), orientation=tuple(value[3:].tolist()))
            native.prim_path = expression.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
            native.spawn = None
            handle = instantiate(native)
            registry = (world.scene._articulations if isinstance(native, ArticulationCfg) else
                        world.scene._rigid_objects if isinstance(native, RigidObjectCfg) else
                        world.scene._sensors if isinstance(native, SensorBaseCfg) else world.scene._extras)
            registry[name] = handle
        _apply_scene_layout(world, None, cfgs=builder.actor_cfgs)
        world.sim.reset()
        world.scene.update(world.cfg.sim.dt)
        # Newly spawned assets warm up with the backend; restore authored poses
        # and zero their velocity while restoring all existing live state.
        fresh = world.scene.get_state(is_relative=False)
        for category, values in state.items():
            fresh.setdefault(category, {}).update(values)
        world.scene.reset_to(fresh, is_relative=False)
        for manager in (world.actor_manager, world.robot_manager):
            manager.initialize(env_nums=world.cfg.scene.num_envs, sim=world.sim, scene=world.scene)
        for cfg in builder.actor_cfgs:
            actor = world.actor_manager.get(cfg.name)
            actor.set_poses(cfg.pose, frame="env")
            if cfg.actor_type == "rigid":
                actor.native.write_root_velocity_to_sim_index(root_velocity=torch.zeros(world.cfg.scene.num_envs, 6, device=world.device))
        for name, pose in static_poses.items():
            world.actor_manager.get(name).set_poses(Pose(pose), frame="env")
        for name, storage in controls.items():
            robot = world.robot_manager.get(name)
            robot._storage = storage
            command = robot.native.actuators.target_command
            command.set_position_index(value=storage.target_all, full_data=True)
            command.set_velocity_index(value=storage.target_all_qvel, full_data=True)
        world.scene.write_data_to_sim()
        world.sim.forward()
        world.scene.update(0.)
        restore_camera_views(world.scene, cameras)
        # Native topology and restored poses must be published before camera
        # mounts read it, including newly declared robot cameras.
        world.sensor_manager.rebind(sim=world.sim, scene=world.scene)
        baseline = world.scene.get_state(is_relative=False)
        for category, values in initial.items():
            baseline.setdefault(category, {}).update(values)
        world._initial_state = baseline
        # Keep declaration introspection complete without unsealing the static builder.
        world.env_builder._actor_cfgs.extend(builder.actor_cfgs)
        world.env_builder._robot_cfgs.extend(builder.robot_cfgs)
        world.env_builder._sensor_cfgs.extend(builder.sensor_cfgs)
    except BaseException:
        world._phase = "recovery_required"
        raise


def place_scene(world, command):
    """Resolve every proposal before changing any pose; retain Actor/view identity."""
    _check_revision(world, command)
    envs = tuple(world._env_indices(command.env_ids))
    count = len(envs)
    indices = torch.tensor(envs, device=world.device, dtype=torch.long)
    names = tuple(name for _, name, _ in command.placements)
    if len(set(names)) != len(names):
        raise ValueError("A placement batch cannot repeat a component")
    actor_poses, robot_poses = {}, {}
    for kind, name, pose in command.placements:
        manager = world.actor_manager if kind == "actor" else world.robot_manager if kind == "robot" else None
        if manager is None:
            raise ValueError(f"Unknown scene object kind: {kind}")
        obj = manager.get(name)
        if not set(envs).issubset(obj.present_env_ids if kind == 'actor' else envs):
            raise ValueError(f"Cannot place absent object {name!r}")
        (actor_poses if kind == "actor" else robot_poses)[name] = pose
    if command.visuals:
        from .visuals import apply_visuals
        for name in command.visuals:
            world.actor_manager.get(name).require_present(envs)
        apply_visuals(world.scene.stage, world.scene.env_prim_paths, envs, command.visuals,
                      resources=world.layout_manager)
    # Writes occur only once the entire resolved batch has passed execution validation.
    for name, pose in actor_poses.items():
        actor = world.actor_manager.get(name)
        actor.set_poses(pose, env_ids=envs, frame="env")
        if actor.cfg.actor_type == "rigid":
            actor.native.write_root_velocity_to_sim_index(root_velocity=torch.zeros(count,6,device=world.device), env_ids=indices)
    place_robots(world, robot_poses, indices)
    world.sim.forward()
    world.scene.update(0.)
    if robot_poses:
        world.robot_manager.refresh_origins(robot_poses, envs)
    world._placement_sequence += 1
    world._metadata["placement"]={"accepted":True,"names":names}
    world._revision += 1


def place_robots(world, poses, indices):
    """Write env-local root poses without changing arm joints or advancing physics."""
    for name, pose in poses.items():
        robot = world.robot_manager.get(name)
        values = pose[:].to(world.device).clone()
        values[:, :3] += robot._as_tensor(world.scene.env_origins).index_select(0, indices)
        robot.native.write_root_pose_to_sim_index(root_pose=values, env_ids=indices)
        robot.native.write_root_velocity_to_sim_index(
            root_velocity=values.new_zeros((len(indices), 6)), env_ids=indices)


def _check_revision(world, command):
    expected = command.expected_revision
    if expected is not None and expected != world.revision:
        raise RuntimeError("Stale layout interaction; read a fresh observation and resolve again")


def resolved_actors(resources, declarations, count):
    """Validate concrete command payloads without executing any random policy."""
    entries, poses = {}, {}
    for item in declarations:
        poses[item.name] = item.pose
        entries[item.name] = tuple(resources.load_actor(item.actor_type, path) for path in item.res_path)
    return entries, poses


def prepare_layout_batch(world, commands):
    """Validate a common revision before committing disjoint env layout edits.

    Each plugin planned against the same snapshot. Commands for overlapping envs
    must be resolved together (PlaceScene) or in successive observation rounds.
    """
    from copy import copy
    from roboevolve.interface import CreateScene, PlaceScene
    from roboevolve.interface.interaction import InteractionKind
    layouts = [item for item in commands if isinstance(item, (CreateScene, PlaceScene))]
    if not layouts:
        return commands
    occupied = set()
    for item in commands:
        if not isinstance(item, (CreateScene, PlaceScene)):
            if item.kind in (InteractionKind.STATE, InteractionKind.TOPOLOGY):
                raise ValueError("Layout batches cannot mix other state/topology edits")
            continue
        _check_revision(world, item)
        envs = set(range(world.cfg.scene.num_envs) if item.env_ids is None else item.env_ids)
        if occupied.intersection(envs) or (len(layouts) > 1 and (item.prohibit_areas if isinstance(item, CreateScene) else ())):
            raise ValueError("Resolve overlapping layout requests together against one observation")
        occupied.update(envs)
    result = []
    for item in commands:
        if isinstance(item, (CreateScene, PlaceScene)):
            item = copy(item)
            object.__setattr__(item, 'expected_revision', None)
        result.append(item)
    return tuple(result)
