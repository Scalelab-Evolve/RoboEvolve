"""One policy path for construction and live Interaction planning.

Consumes only Observation and a resource catalog. Never imports a World, reads
native handles, or submits commands. Executors consume its resolved commands.
"""
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
import torch

from roboevolve.interface import CreateScene, ReplaceScene, PlaceScene
from roboevolve.interface import ActorDeclaration
from roboevolve.utils.pose import Pose
from .declarations import (
    RandomActor, RandomClothPose, RandomPose, SceneLayout, SurfaceRelativePose, actor_parameters, episode_generators,
)
from .layout import PlacementError, convex_hull, pair_retry_draws
from .collision import actor_parts, include_parts, transform_parts


def geometry(observation, resources, env_ids, *, omit=()):
    supports, occupied = {}, []
    for key, spec in observation.metadata["scene_layout"]["objects"].items():
        kind, name = key.split('/')
        if name in omit or spec.get("actor_type") == "prim":
            continue
        prefix = "layout/" + key + "/"
        present = observation.read(prefix + "exists", env_ids=env_ids).cpu()
        rows = tuple(present.nonzero().flatten().tolist())
        if not rows:
            continue
        pose = Pose(observation.read(prefix + "pose", env_ids=env_ids).cpu())
        boxes = observation.read(prefix + "bbox", env_ids=env_ids).cpu()
        scales = observation.read(prefix + "scale", env_ids=env_ids).cpu()
        parts = (None,)*len(env_ids)
        if kind == 'actor' and spec['paths']:
            entries = tuple(resources.load_actor(spec['actor_type'], spec['paths'][env]) for env in env_ids)
            parts = actor_parts(resources, entries)
        elif kind == 'robot' and spec.get('collision_spec') is not None:
            collision = resources.get_robot_collision_geometry(spec['collision_spec'])
            poses = observation.read(prefix+'collision_poses', env_ids=env_ids).cpu()
            vertices = collision.transformed(poses)
            parts = tuple(tuple(part[env] for part in vertices) for env in range(len(env_ids)))
        boxes = include_parts(boxes, parts)
        if kind == "actor" and spec["paths"] and len(rows) == len(env_ids):
            supports[name] = (tuple(resources.load_actor(spec['actor_type'], spec['paths'][env])
                                    for env in env_ids), pose)
        occupied.append((name, boxes, pose, scales[0], rows, parts))
    return supports, occupied


def background_cloud(observation, env_ids):
    if not observation.metadata['scene_layout'].get('background_collision', False):
        return None
    from roboevolve.utils.collision import CollisionCloud
    points = observation.read('background/collision/points', env_ids=env_ids).cpu()
    resolution = observation.read('background/collision/resolution', env_ids=env_ids).cpu()
    return CollisionCloud(points[0], float(resolution[0]))


def resolve_create(observation, resources, declarations=(), *, env_ids, robots=(), areas=(), replacing=False,
                   task_id=None, episode_ids=None, robot_poses=None):
    declarations = tuple(declarations)
    # Direct Prim references need explicit poses, not geometric placement policy.
    prims = tuple(item for item in declarations if item.actor_type == 'prim')
    if prims:
        ordinary = tuple(item for item in declarations if item.actor_type != 'prim')
        response = resolve_create(observation, resources, ordinary, env_ids=env_ids,
                                  robots=robots, areas=areas, replacing=replacing,
                                  task_id=task_id, episode_ids=episode_ids, robot_poses=robot_poses)
        resolved = []
        for item in prims:
            unknown = set(item.options) - {'frame', 'scale', 'configure_prim'}
            if unknown:
                raise ValueError(f'Prim actor does not support options: {sorted(unknown)}')
            paths = item.res_path if isinstance(item.res_path, (list, tuple)) else (item.res_path,) * len(env_ids)
            if len(paths) != len(env_ids):
                raise ValueError('Prim paths require one entry per selected environment')
            paths = tuple(resources.load_actor('prim', path).resource.usd_path for path in paths)
            pose = item.pose
            if pose is None and replacing:
                pose = observation.read(f'layout/actor/{item.name}/pose', env_ids=env_ids)
            pose = Pose.identity(device='cpu') if pose is None else pose
            if isinstance(pose, (RandomPose, SurfaceRelativePose)):
                raise ValueError('Prim actors require explicit poses')
            pose = pose if isinstance(pose, Pose) else Pose(pose, device='cpu')
            values = pose[:].expand(len(env_ids), -1).clone()
            if not torch.isfinite(values).all():
                raise ValueError('Prim poses must be finite')
            resolved.append(replace(item, res_path=paths, pose=Pose(values)))
        return type(response)(actors=(*response.actors, *resolved), robots=response.robots,
                              prohibit_areas=response.prohibit_areas, env_ids=response.env_ids,
                              expected_revision=response.expected_revision)
    metadata = observation.metadata['scene_layout']
    names = tuple(item.name for item in declarations)
    supports, occupied = geometry(observation, resources, env_ids, omit=names if replacing else ())
    # Flexible actors such as cloth are declared with a world-space pose after
    # their support surface has already been applied.  Treating the support
    # actor as an ordinary occupied collider then rejects the cloth against
    # the tabletop it is meant to rest on.  Keep other occupied geometry for
    # collision checks, but remove the resolved support actors for flexible
    # declarations.
    if any(item.actor_type == "flexible" for item in declarations):
        occupied = [entry for entry in occupied
                    if entry[0] not in supports and not entry[0].startswith("robot")]
    layout = SceneLayout()
    layout.areas = list(metadata['areas']) + list(areas)
    from .layout import _validate_polygon
    for _, polygon, _ in layout.areas:
        _validate_polygon(polygon, device=torch.device('cpu'), dtype=torch.float32)
    if len({(name, on) for name, _, on in layout.areas}) != len(layout.areas):
        raise ValueError('Duplicate prohibit area name on a support')
    seed = None if metadata['seed'] is None else metadata['seed'] + metadata['revision']
    cloud = background_cloud(observation, env_ids)
    # Check existing robots at their proposed roots against static obstacles.
    # resolve_robot_pose adds each validated root back to occupied, so the
    # actor batch below is checked against the new roots before any writes.
    if robot_poses:
        moving = {item[0]: item for item in occupied if item[0] in robot_poses}
        occupied = [item for item in occupied if item[0] not in robot_poses]
        for name, pose in robot_poses.items():
            if f"robot/{name}" not in metadata["objects"] or name not in moving:
                raise ValueError(f"Unknown robot placement: {name}")
            if not isinstance(pose, Pose) or pose[:].shape != (len(env_ids), 7) or not torch.isfinite(pose[:]).all():
                raise ValueError(f"{name}: expected a finite robot pose per selected environment")
            cfg = SimpleNamespace(name=name, pose=pose, metadata={"layout_bbox": moving[name][1]})
            resolve_robot_pose(cfg, occupied, len(env_ids), resources, areas=layout.areas,
                               seed=seed, background_collision=cloud, collision_parts=moving[name][5])
    resolved_robots = []
    for item in robots:
        options = dict(item)
        collision_exclusions = options.pop('collision_exclusions', ())
        cfg = resources.load_robot(options['res_path']).make_robot_cfg(**{
            key: value for key, value in options.items() if key != 'res_path' and key != 'pose'})
        cfg = replace(cfg, pose=options.get('pose', cfg.pose))
        options['pose'] = resolve_robot_pose(cfg, occupied, len(env_ids), resources,
            areas=layout.areas, seed=seed, background_collision=cloud,
            collision_exclusions=collision_exclusions, task_id=task_id, episode_ids=episode_ids)
        resolved_robots.append(options)
    for declaration in declarations:
        pose = declaration.pose
        if isinstance(pose, RandomClothPose):
            if episode_ids is None:
                pose = Pose(pose.sample(metadata['num_envs'], seed)[list(env_ids)])
            else:
                pose = pose.sample(metadata['num_envs'], seed, env_ids=env_ids,
                                   task_id=task_id, episode_ids=episode_ids)
        if replacing and pose is None:
            pose = Pose(observation.read(f'layout/actor/{declaration.name}/pose', env_ids=env_ids).cpu())
        layout.actors.append(replace(declaration, pose=pose))
    entries, poses = layout.resolve(resources, num_envs=len(env_ids), env_ids=env_ids, seed=seed,
        task_id=task_id, episode_ids=episode_ids,
        supports=supports, occupied=occupied, check_fixed=True, background_collision=cloud)
    resolved = tuple(replace(item, res_path=tuple(entry.resource.usd_path for entry in entries[item.name]),
                             pose=poses[item.name], options={
                                 **{key: value for key, value in item.options.items() if key != 'collision_exclusions'},
                                 'scale': item.options.get('scale',
                                     entries[item.name][0].metadata.get('scale', (1., 1., 1.)))})
                     for item in declarations)
    command_type = ReplaceScene if replacing else CreateScene
    return command_type(actors=resolved, robots=resolved_robots, prohibit_areas=areas,
                        env_ids=env_ids, expected_revision=metadata['revision'])


def resolved_actor(declaration, entries, pose):
    """Encode a checked pose and its concrete native resources for BuildView."""
    options = {k: v for k, v in declaration.options.items() if k != 'collision_exclusions'}
    options.setdefault('scale', entries[0].metadata.get('scale', (1., 1., 1.)))
    return replace(declaration, res_path=tuple(entry.resource.usd_path for entry in entries),
                   pose=pose, options=options)


def resolve_place(observation, resources, placements, *, env_ids, retry_pair=None, task_id=None, episode_ids=None):
    placements = tuple(placements)
    metadata = observation.metadata['scene_layout']
    direct = []
    ordinary = []
    for kind, name, pose in placements:
        if metadata['objects'][f'{kind}/{name}'].get('actor_type') == 'prim':
            if isinstance(pose, (RandomPose, SurfaceRelativePose)) or pose is None:
                raise ValueError('Prim actors require explicit poses')
            pose = pose if isinstance(pose, Pose) else Pose(pose, device='cpu')
            values = pose[:].expand(len(env_ids), -1).clone()
            if not torch.isfinite(values).all():
                raise ValueError('Prim poses must be finite')
            direct.append((kind, name, Pose(values)))
        else:
            ordinary.append((kind, name, pose))
    if direct:
        response = resolve_place(observation, resources, ordinary, env_ids=env_ids, retry_pair=retry_pair,
                                 task_id=task_id, episode_ids=episode_ids)
        return PlaceScene((*response.placements, *direct), env_ids=response.env_ids,
                          expected_revision=response.expected_revision)
    names = tuple(name for _, name, _ in placements)
    supports, occupied = geometry(observation, resources, env_ids)
    moving = {item[0]: item for item in occupied if item[0] in names}
    occupied = [item for item in occupied if item[0] not in names]
    layout = SceneLayout()
    layout.areas = list(metadata['areas'])
    entries, robot_poses = {}, {}
    seed = None if metadata['seed'] is None else metadata['seed'] + metadata['revision']
    cloud = background_cloud(observation, env_ids)
    for kind, name, pose in placements:
        spec = metadata['objects'][f'{kind}/{name}']
        if kind == 'actor':
            if name not in supports:
                raise ValueError('Layout placement requires a present resource-backed Actor')
            entries[name] = supports[name][0]
            scale = observation.read(f'layout/actor/{name}/scale', env_ids=env_ids)[0].cpu().tolist()
            layout.actors.append(ActorDeclaration(name, spec['actor_type'], spec['paths'][env_ids[0]], pose, {'scale': scale}))
        else:
            bbox = moving[name][1]
            cfg = SimpleNamespace(name=name, pose=pose, metadata={'layout_bbox': bbox})
            robot_poses[name] = resolve_robot_pose(cfg, occupied, len(env_ids), resources,
                areas=layout.areas, seed=seed, background_collision=cloud, collision_parts=moving[name][5],
                task_id=task_id, episode_ids=episode_ids)
    _, poses = layout.resolve(resources, num_envs=len(env_ids), env_ids=env_ids, seed=seed,
        supports=supports, occupied=occupied, check_fixed=True, resources_by_actor=entries,
        background_collision=cloud, retry_pair=retry_pair, task_id=task_id, episode_ids=episode_ids)
    return PlaceScene(tuple((kind, name, poses[name] if kind == 'actor' else robot_poses[name])
                            for kind, name, _ in placements), env_ids=env_ids,
                      expected_revision=metadata['revision'])


def recover_creation_pair(observation, resources, primary, companion, error, *, task_id=None, episode_ids=None):
    """Repair failed companion declarations against the existing construction geometry."""
    if companion.name != error.asset_name or not all(isinstance(a.pose, RandomPose) for a in (primary, companion)):
        raise error
    meta = observation.metadata['scene_layout']
    seed = None if meta['seed'] is None else meta['seed'] + meta['revision']
    current = observation.read(f'layout/actor/{primary.name}/pose').cpu()
    _, generators = episode_generators(task_id, episode_ids, len(current))
    primary_poses = None
    companion_poses = {row: value[0] for row, value in error.accepted.items()}
    for row in error.env_ids:
        supports, occupied = geometry(observation, resources, (row,))
        cloud = background_cloud(observation, (row,))
        retry_base, retry_row = (seed, row) if generators is None else (generators[row].initial_seed(), 0)

        def sample(actor, obstacles, retry_seed):
            layout = SceneLayout()
            layout.areas = list(meta['areas'])
            layout.actors = [replace(actor, res_path=(actor.res_path[row],))]
            _, poses = layout.resolve(resources, num_envs=1, env_ids=(retry_row,), seed=retry_seed,
                supports=supports, occupied=obstacles, check_fixed=True, background_collision=cloud)
            return poses[actor.name]

        for redraw, retry_seed in pair_retry_draws(retry_base, retry_row):
            try:
                obstacles = occupied
                if redraw:
                    new = sample(primary, [item for item in occupied if item[0] != primary.name], retry_seed)
                    # A separately created actor uses external geometry, exactly like the normal declaration.
                    obstacles = [(name, box, new if name == primary.name else pose, *rest)
                                 for name, box, pose, *rest in occupied]
                pose = sample(companion, obstacles, retry_seed + int(redraw))
            except PlacementError:
                continue
            if redraw:
                if primary_poses is None:
                    # Existing rows already have normalized quaternions. A second normalization can
                    # change their last bit, so copy their verified values before replacing pairs.
                    primary_poses = Pose(current)
                    primary_poses[:].copy_(current)
                primary_poses[:][row].copy_(new[:][0])
            companion_poses[row] = pose[:][0]
            break
        else:
            raise error
    return primary_poses, Pose(torch.stack([companion_poses[row] for row in range(len(current))]))


def declare_actor(observation, resources, *, name, actor_type, res_path, pose=None,
                  asset_group_size=1, pose_samplers=None, task_id=None, episode_ids=None, **options):
    path, pose = actor_parameters(res_path, pose, random_actor=options.pop('random_actor', None),
                                  random_pose=options.pop('random_pose', None))
    layout = observation.metadata["scene_layout"]
    count = layout["num_envs"]
    if asset_group_size > 1 and isinstance(path, RandomActor):
        seed = None if layout["seed"] is None else layout["seed"] + layout["revision"]
        groups = SceneLayout()
        groups.actors = [ActorDeclaration("asset", actor_type, path, Pose.identity(device="cpu"))]
        # Each group shares the asset of its first episode, but samples poses independently.
        group_ids = None if episode_ids is None else episode_ids[::asset_group_size]
        entries, _ = groups.resolve(resources, num_envs=(count + asset_group_size - 1) // asset_group_size,
                                    seed=seed, task_id=task_id, episode_ids=group_ids)
        path = [entries["asset"][i // asset_group_size].resource.usd_path for i in range(count)]
    initial = pose
    if isinstance(pose, RandomClothPose) and episode_ids is None:
        initial = pose.sample(count, layout["seed"])
    command = resolve_create(observation, resources, (ActorDeclaration(name, actor_type, path, initial, options),),
                             env_ids=tuple(range(count)), task_id=task_id, episode_ids=episode_ids)
    if pose_samplers is not None and isinstance(pose, (RandomPose, RandomClothPose)):
        pose_samplers[name] = partial(resample_actor, resources=resources, name=name, pose=pose)
    return command


def resample_actor(observation, resources, name, pose, seed):
    """Resample a resident pose without drawing new assets or advancing the layout."""
    layout = observation.metadata["scene_layout"]
    count = layout["num_envs"]
    if isinstance(pose, RandomClothPose):
        return pose.sample(count, seed)
    metadata = dict(observation.metadata, scene_layout=dict(layout, seed=seed, revision=0))
    view = SimpleNamespace(metadata=metadata, read=observation.read)
    command = resolve_place(view, resources, (("actor", name, pose),), env_ids=tuple(range(count)))
    return command.placements[0][2]


def declare_robot(observation, resources, **options):
    return resolve_create(observation, resources, robots=(options,),
                          env_ids=tuple(range(observation.metadata['scene_layout']['num_envs'])))


def resolve_native_pose(observation, pose):
    """Resolve support-relative configuration without exposing plugin types to core."""
    if isinstance(pose, SurfaceRelativePose):
        surface = observation.read(f'layout/actor/{pose.on}/surface_pose')
        return Pose.from_matrix(Pose(surface).to_transformation_matrix()
                                @ Pose(pose.pose, device='cpu').to_transformation_matrix())
    return pose


def _corners(bbox, pose, scale):
    indices = torch.tensor([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    points = bbox[..., indices, torch.arange(3)] * torch.tensor(scale)
    return torch.einsum("nij,nkj->nki", pose.R, points) + pose.p[:, None]


def resolve_robot_pose(cfg, occupied, count, resources, *, areas=(), seed=None, background_collision=None,
                       collision_parts=None, collision_exclusions=(), task_id=None, episode_ids=None):
    from plugin.randomizer.declarations import RandomPose, interval
    from plugin.randomizer.layout import Layout
    request = cfg.pose
    fixed = None
    if not isinstance(request, RandomPose):
        value = request if isinstance(request, Pose) else Pose(request, device="cpu")
        if value[:].shape not in ((1, 7), (count, 7)):
            raise ValueError("Robot poses require one explicit row per env")
        fixed = value[:].expand(count, -1)
    elif request.on is not None:
        raise ValueError("Robot random poses use env-local coordinates (on=None)")
    bbox = cfg.metadata.get("layout_bbox")
    if bbox is None:
        resource = resources.load(cfg.asset_path, name="robot_layout_"+cfg.name)
        bbox = resources.get_bbox(resource, include_root_transform=False)
    bbox = torch.as_tensor(bbox).expand(count, -1, -1)
    if collision_parts is None and cfg.metadata.get('layout_collision') is not None:
        geometry = resources.get_robot_collision_geometry(cfg.metadata['layout_collision'])
        collision_parts = (tuple(part[0] for part in geometry.transformed()),)*count
    if collision_parts is not None:
        bbox = include_parts(bbox, collision_parts)
    _, generators = episode_generators(task_id, episode_ids, count)
    sampler = Layout(plane_poses=Pose(Pose.identity(device="cpu")[:].expand(count,-1)),
                     bounds=((-1e6,-1e6),(1e6,1e6)), seed=seed, row_generators=generators,
                     z_min=request.collision_z_min if fixed is None else 0.,
                     z_max=request.collision_z_max if fixed is None else None)
    if background_collision is not None:
        sampler.set_background_collision(background_collision)
    if fixed is not None:
        sampler.add_asset(cfg.name, bbox, fixed_poses=fixed, collision_parts=collision_parts)
    else:
        x, y = interval(request.x), interval(request.y)
        sampler.add_asset(cfg.name,bbox,base_rotation=request.quaternion,yaw_range=request.yaw,
            position_range=((x[0],y[0]),(x[1],y[1])), clearance=request.clearance,
            z_range=interval(0. if request.z is None else request.z), collision_parts=collision_parts)
    for geometry in occupied:
        if geometry[0] in collision_exclusions:
            continue
        _, obbox, opose, scale = geometry[:4]
        corners = _corners(obbox,opose,scale)
        parts = transform_parts(geometry[5], opose, scale) if len(geometry) > 5 else (None,)*count
        for env in (geometry[4] if len(geometry) >= 5 else range(count)):
            points = corners[env]
            sampler.add_occupied(env,convex_hull(points[:,:2]),
                (float(points[:,2].min()),float(points[:,2].max())), collision_parts=parts[env])
    for name,polygon,on in areas:
        if on is None:
            sampler.add_prohibit_area(name,polygon)
    pose = sampler.randomize().poses[cfg.name]
    occupied.append((cfg.name,bbox,pose,(1.,1.,1.),tuple(range(count)),
                     (None,)*count if collision_parts is None else collision_parts))
    return pose


