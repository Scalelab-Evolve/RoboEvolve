"""Selected-env actor creation/replacement at one world topology boundary."""

from copy import deepcopy
from dataclasses import replace
import time
import torch
from roboevolve.utils.pose import Pose
from roboevolve.interface import ReplaceScene
from roboevolve.utils.indexing import NativeBatch, native_env_ids, partition_prim_paths


def _validate_articulation_resources(name, entries, present, old=None, *, resources, check_point_counts=True):
    """Validate the complete resulting batch before touching the live Stage.

    Even a full replacement must retain the existing observation schema. Names
    are part of that schema because link poses and named controls expose them.
    """
    from pxr import Usd
    from roboevolve.scene.actor.actors.articulation import (
        ArticulationActor,
        read_usd_kinematics,
    )

    expected = None
    point_counts = (
        {
            kind: len(old._point_records(kind, old.present_env_ids[0])[0])
            for kind in old.POINTS
        }
        if old
        else None
    )
    checked = {}
    candidates = [(env, entries[env]) for env in sorted(present)]
    if old:
        first = old.present_env_ids[0]
        candidates.insert(0, (first, resources.load_actor(old.cfg.resource_type, old.cfg.resource_paths[first])))
    for env, entry in candidates:
        counts = {
            kind: len(entry.points.get(kind, ())) for kind in ArticulationActor.POINTS
        }
        if point_counts is None:
            point_counts = counts
        if check_point_counts and counts != point_counts:
            raise ValueError(
                f"{name} env {env}: semantic point counts must preserve observation shape"
            )
        path = resources.prepare_actor(entry).resource.usd_path
        key = (str(path), entry.resource.source_prim_path)
        if key not in checked:
            stage = resources.source_stage(path) if hasattr(resources, "source_stage") else Usd.Stage.Open(str(path))
            root = stage.GetPrimAtPath(entry.resource.source_prim_path)
            if not root:
                raise ValueError(f"{name} env {env}: missing articulation source prim")
            tree, _, bodies = read_usd_kinematics(root)
            joints = tuple(
                j["name"] for j in tree["joints"] if j["joint_type"] != "fixed"
            )
            checked[key] = (joints, tuple(bodies),
                tuple(sorted((j['name'], j['joint_type'], j['body0'], j['body1']) for j in tree['joints'])),
                tuple(sorted((p.GetName(), str(p.GetPath()).removeprefix(str(root.GetPath()))) for p in bodies.values())),
                tuple(sorted((j['semantic_id'], j['native_joint_name'])
                             for j in entry.metadata.get('articulation', {}).get('semantic_joints', ()))))
        actual = checked[key]
        if expected is None:
            expected = actual
        for label, before, after in zip(("joint", "link", "joint graph", "link path", "joint semantics"), expected, actual):
            if len(before) != len(after):
                raise ValueError(
                    f"{name} env {env}: articulation {label} count mismatch "
                    f"(expected {len(before)}, got {len(after)}): {entry.resource.usd_path}; "
                    "normalize asset topology before per-env randomization"
                )
            if set(before) != set(after):
                raise ValueError(
                    f"{name} env {env}: articulation {label} names mismatch in {entry.resource.usd_path}; "
                    f"expected {before}, got {after}. Normalize asset topology before per-env randomization"
                )
            if old is None and label in ("joint", "link") and before != after:
                raise ValueError(f"{name} env {env}: articulation {label} order mismatch in {entry.resource.usd_path}")


def edit_actors(world, command):
    from roboevolve.scene.scene import EnvBuilder
    from roboevolve.scene.layout.utils.scene_creation import resolved_actors, _check_revision
    _check_revision(world, command)

    names = tuple(a.name for a in command.actors)
    envs = tuple(world._env_indices(command.env_ids))
    replacing = isinstance(command, ReplaceScene)
    timings = {}
    start = time.perf_counter()

    def reject(reason):
        world._metadata["creation"] = dict(
            accepted=False,
            names=names,
            env_ids=envs,
            reason=str(reason),
            operation="replace" if replacing else "create",
        )
        world._revision += 1

    import re

    if any(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None for name in names):
        reject("Actor names must be USD identifiers")
        return
    if not envs or not names or len(set(names)) != len(names):
        reject("Actor names and selected envs must be nonempty and unique")
        return
    if command.robots:
        reject("Selected-env actor editing cannot include robots")
        return
    if any(
        name in world.robot_manager.names() or name in world.sensor_manager.names()
        for name in names
    ):
        reject("Actor name conflicts with another component")
        return
    for name in names:
        actor = world.actor_manager.get(name) if name in world.actor_manager else None
        present = set(actor.present_env_ids) if actor else set()
        if replacing and not set(envs).issubset(present):
            reject(f"Cannot replace absent actor {name!r} in selected envs")
            return
        if not replacing and present.intersection(envs):
            reject(f"Cannot create existing actor {name!r} in selected envs")
            return
        if any((name, env) in world.actor_manager._attachments for env in envs):
            reject(f"Detach {name!r} before replacing it")
            return
    count = world.cfg.scene.num_envs
    prepared = {}
    sequence = world._creation_sequence
    try:
        batches, poses = resolved_actors(world.layout_manager, command.actors, len(envs))
        selected_entries = {name: dict(zip(envs, batch)) for name, batch in batches.items()}
        selected_poses = {name: dict(zip(envs, pose[:])) for name, pose in poses.items()}
        for declaration in command.actors:
            name = declaration.name
            old = world.actor_manager.get(name) if name in world.actor_manager else None
            entries = [selected_entries[name][envs[0]]] * count
            pose = Pose.identity(device="cpu")[:].repeat(count, 1)
            present = set(old.present_env_ids) if old else set()
            if old:
                for env in old.present_env_ids:
                    entries[env] = world.layout_manager.load_actor(
                        old.cfg.resource_type, old.cfg.resource_paths[env]
                    )
                pose[list(old.present_env_ids)] = old.get_poses(
                    old.present_env_ids, frame="env"
                )[:].cpu()
            for env in envs:
                entries[env] = selected_entries[name][env]
                pose[env] = selected_poses[name][env]
            present.update(envs)
            kinds = {entries[e].metadata.get("physics", "rigid") for e in present}
            if len(kinds) != 1 or (old and old.cfg.actor_type not in kinds):
                raise ValueError("Replacing an actor must preserve its physics kind")
            if kinds == {"articulation"}:
                _validate_articulation_resources(name, entries, present, old, resources=world.layout_manager)
            elif old and kinds == {'rigid'}:
                # Contact sensors bind relative body paths. A one-body variant
                # with a renamed body is not a compatible live replacement.
                expected = world.layout_manager.describe_actor(old.cfg.resource_type,
                    old.cfg.resource_paths[envs[0]]).for_env(0).bodies
                for env in envs:
                    actual = world.layout_manager.describe_actor(declaration.actor_type,
                        entries[env].resource.usd_path).for_env(0).bodies
                    if actual != expected:
                        raise ValueError(f'{name} env {env}: rigid body paths differ; rebuild the World explicitly')
            builder = EnvBuilder()
            builder._editing = True
            builder._layout_manager = world.layout_manager
            builder.materialize_actors({name: tuple(entries)}, {name: Pose(pose)}, declarations=(declaration,))
            cfg = builder.actor_cfgs[0]
            cfg.num_envs = count
            cfg.metadata = {
                **cfg.metadata,
                "scene_owned_reset": True,
                "present_env_ids": tuple(sorted(present)),
                "prim_paths": tuple(f"{p}/{name}" for p in world.scene.env_prim_paths),
            }
            prepared[name] = cfg
        from roboevolve.scene.layout.utils.newton_topology import validate_resources
        validate_resources(world, prepared.values())
    except (ValueError, TypeError, FileNotFoundError) as exc:
        reject(exc)
        return
    timings["resolve_ms"] = (time.perf_counter() - start) * 1000
    tick = time.perf_counter()
    runtime_paths = {
        name: {
            env: world.layout_manager.prepare_actor(world.layout_manager.load_actor(
                cfg.resource_type, cfg.resource_paths[env])).resource.usd_path
            for env in envs
        }
        for name, cfg in prepared.items()
    }
    timings["normalize_ms"] = (time.perf_counter() - tick) * 1000
    _commit(world, prepared, runtime_paths, envs, timings)
    world.layout_source.areas.extend(command.prohibit_areas)
    world._creation_sequence = sequence + 1
    world._topology_generation += 1
    world._revision += 1
    timings["total_ms"] = (time.perf_counter() - start) * 1000
    world._metadata["creation"] = dict(
        accepted=True,
        names=names,
        env_ids=envs,
        operation="replace" if replacing else "create",
        timings=timings,
    )


def _merge_state(fresh, old, replaced, selected):
    """Preserve untouched env rows; edits must retain the observation schema."""
    for category, assets in old.items():
        for name, fields in assets.items():
            if name not in replaced:
                fresh.setdefault(category, {})[name] = fields
                continue
            if name not in fresh.get(category, {}):
                continue
            for field, value in fields.items():
                destination = fresh[category][name][field]
                rows = [e for e in range(len(destination)) if e not in selected]
                if not rows:
                    continue
                if destination.shape != value.shape:
                    raise RuntimeError(
                        f"Actor edit changed state shape: {name}/{field}"
                    )
                destination[rows] = value[rows]
    return fresh


def _commit(world, prepared, runtime_paths, selected, timings):
    from pxr import UsdPhysics
    from roboevolve.utils.usd_structure import schema_paths
    from isaaclab.sim.utils.stage import get_current_stage
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

    actor_order = world.actor_manager.names()
    state = world.scene.get_state(is_relative=False)
    initial = deepcopy(world._initial_state)
    controls = {r.name: deepcopy(r.storage) for r in world.robot_manager.values()}
    from roboevolve.scene.sensor.isaaclab import snapshot_camera_views, restore_camera_views
    from isaaclab.assets import AssetBase
    cameras = snapshot_camera_views(world.scene)
    old_names = {
        name: list(world.actor_manager.get(name).joint_names) if world.actor_manager.get(name).cfg.actor_type == "articulation" else []
        for name in prepared
        if name in world.actor_manager
    }
    old_links = {
        name: list(world.actor_manager.get(name).link_names) if world.actor_manager.get(name).cfg.actor_type == "articulation" else []
        for name in prepared
        if name in world.actor_manager
    }
    stage = get_current_stage()
    groups_by_name = {}
    roots_by_name = {}
    tick = time.perf_counter()
    world.sim.stop()
    timings["stop_ms"] = (time.perf_counter() - tick) * 1000
    try:
        for manager in (world.actor_manager, world.robot_manager, world.sensor_manager):
            manager._initialized = False
        for name in prepared:
            for registry in (
                world.scene._rigid_objects,
                world.scene._articulations,
                world.scene._extras,
            ):
                previous = registry.pop(name, None)
                if previous is not None:
                    handles = (
                        [native for _, native in previous.groups]
                        if isinstance(previous, NativeBatch)
                        else [previous]
                    )
                    for native in handles:
                        if isinstance(native, AssetBase):
                            native._clear_callbacks()
            if name in world.actor_manager:
                world.actor_manager.remove(name)
                world.actor_manager._configs.pop(name, None)
        tick = time.perf_counter()
        for name, cfg in prepared.items():
            for env in selected:
                path = cfg.metadata["prim_paths"][env]
                prim = stage.GetPrimAtPath(path)
                if prim:
                    # Retain the actor prim and authored outer transform. Remove old
                    # descendant overrides so obsolete collision/joint specs cannot leak.
                    spec = stage.GetRootLayer().GetPrimAtPath(path)
                    if spec:
                        for child in tuple(spec.nameChildren):
                            del spec.nameChildren[child.name]
                    prim.GetReferences().ClearReferences()
                    prim.GetReferences().AddReference(
                        str(runtime_paths[name][env]),
                        cfg.metadata.get("source_prim_path", "/World"),
                    )
                spawn = deepcopy(cfg.native_cfg.spawn)
                spawn.usd_path = str(runtime_paths[name][env])
                p = cfg.pose[:][env].tolist()
                origin = world.scene.env_origins[env].cpu().tolist()
                if cfg.actor_type == 'prim':
                    from isaaclab import sim as sim_utils
                    prim = stage.GetPrimAtPath(path)
                    if not prim:
                        prim = stage.DefinePrim(path)
                        prim.GetReferences().AddReference(str(runtime_paths[name][env]), cfg.metadata['source_prim_path'])
                    sim_utils.standardize_xform_ops(prim, translation=tuple(p[i] + origin[i] for i in range(3)),
                                                   orientation=tuple(p[3:]), scale=spawn.scale)
                else:
                    prim = spawn_from_usd_file(
                        path,
                        str(runtime_paths[name][env]),
                        spawn,
                        translation=tuple(p[i] + origin[i] for i in range(3)),
                        orientation=tuple(p[3:]),
                    )
                callback = cfg.configure_prim or cfg.metadata.get("configure_prim")
                if callback is not None:
                    callback(prim, stage)
            world.actor_manager.create(cfg)
        # Replacement must not reorder the public observation key registry.
        order = actor_order + tuple(
            name for name in prepared if name not in actor_order
        )
        world.actor_manager._actors = {
            name: world.actor_manager._actors[name] for name in order
        }
        timings["author_ms"] = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        if world.sim.is_rendering:
            # USD reference edits do not invalidate Fabric's retained mesh tree.
            # Reimport edited subtrees and let hard reset rebuild the renderer's
            # SDP bindings through its ordinary backend lifecycle.
            from isaaclab_physx.renderers.fabric import FabricBackendCfg
            fabric = world.sim.get_or_create_backend(FabricBackendCfg(stage=stage, device=world.device))
            for cfg in prepared.values():
                for env in selected:
                    fabric.stage.RemovePrim(cfg.metadata['prim_paths'][env])
            fabric.stage.SynchronizeToFabric()
            world.sim.close_backend(fabric)
        from isaaclab.assets import RigidObject, Articulation
        for name, cfg in prepared.items():
            if cfg.actor_type in ("static", "prim"):
                continue
            groups = {}
            roots = {}
            for env in cfg.metadata["present_env_ids"]:
                root = stage.GetPrimAtPath(cfg.metadata["prim_paths"][env])
                api = (
                    UsdPhysics.ArticulationRootAPI
                    if cfg.actor_type == "articulation"
                    else UsdPhysics.RigidBodyAPI
                )
                matches = schema_paths(root, api)
                if len(matches) != 1:
                    raise ValueError(
                        f"{name} env {env}: expected one physics root, got {matches}"
                    )
                roots[env] = matches[0]
                key = (
                    str(cfg.resource_paths[env])
                    if cfg.actor_type == "articulation"
                    else "rigid"
                )
                groups.setdefault(key, []).append(env)
            handles = []
            for envs in groups.values():
                reverse = {roots[env]: env for env in envs}
                for expression, paths in partition_prim_paths(tuple(reverse)):
                    native_cfg = deepcopy(cfg.native_cfg)
                    native_cfg.spawn = None
                    native_cfg.prim_path = expression
                    # The expression already identifies the physics root. Let
                    # Isaac Lab resolve its active backend and own all buffers.
                    if cfg.actor_type == "articulation":
                        native_cfg.articulation_root_prim_path = ""
                    native_type = (
                        Articulation if cfg.actor_type == "articulation" else RigidObject
                    )
                    handles.append(
                        (tuple(reverse[path] for path in paths), native_type(native_cfg))
                    )
            groups_by_name[name] = handles
            roots_by_name[name] = roots
        from roboevolve.scene.layout.utils.newton_topology import uses_newton, rebuild_from_stage
        if uses_newton(world):
            timings["newton_import_ms"] = rebuild_from_stage(world)
        world.sim.reset()
        for name, groups in groups_by_name.items():
            # Use Isaac Lab row identity; do not assume USD traversal order.
            reordered = []
            for envs, native in groups:
                requested = {env: roots_by_name[name][env] for env in envs}
                actual = native_env_ids(native, requested, world.cfg.scene.num_envs)
                reordered.append((actual, native))
            batch = NativeBatch(
                reordered,
                world.cfg.scene.num_envs,
                roots_by_name[name],
                joint_names=(
                    old_names.get(name)
                    if prepared[name].actor_type == "articulation"
                    else None
                ),
                body_names=(
                    old_links.get(name)
                    if prepared[name].actor_type == "articulation"
                    else None
                ),
            )
            registry = (
                world.scene._articulations
                if prepared[name].actor_type == "articulation"
                else world.scene._rigid_objects
            )
            registry[name] = batch
        world.scene.update(0.0)
        timings["bind_reset_ms"] = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        for manager in (world.actor_manager, world.robot_manager):
            manager.initialize(
                env_nums=world.cfg.scene.num_envs, sim=world.sim, scene=world.scene
            )
        fresh = _merge_state(
            world.scene.get_state(is_relative=False),
            state,
            prepared,
            selected,
        )
        world.scene.reset_to(fresh, is_relative=False)
        for name, cfg in prepared.items():
            actor = world.actor_manager.get(name)
            actor.set_poses(Pose(cfg.pose[:][list(selected)]), selected, frame="env")
            if actor.native is not None:
                actor.native.write_root_velocity_to_sim_index(
                    root_velocity=torch.zeros(len(selected), 6, device=world.device),
                    env_ids=torch.tensor(selected, device=world.device),
                )
        for name, storage in controls.items():
            robot = world.robot_manager.get(name)
            robot._storage = storage
            robot.native.actuators.target_command.set_position_index(
                value=storage.target_all, full_data=True
            )
            robot.native.actuators.target_command.set_velocity_index(
                value=storage.target_all_qvel, full_data=True
            )
        world.scene.write_data_to_sim()
        world.sim.forward()
        world.scene.update(0.0)
        restore_camera_views(world.scene, cameras)
        world.sensor_manager.rebind(sim=world.sim, scene=world.scene)
        world._initial_state = _merge_state(
            world.scene.get_state(is_relative=False),
            initial,
            (),
            selected,
        )
        old_cfgs = [
            cfg for cfg in world.env_builder._actor_cfgs if cfg.name not in prepared
        ]
        world.env_builder._actor_cfgs = old_cfgs + list(prepared.values())
        timings["restore_ms"] = (time.perf_counter() - tick) * 1000
    except BaseException:
        world._phase = "recovery_required"
        raise
