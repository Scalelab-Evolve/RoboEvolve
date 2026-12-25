"""Architecture placement policy for calibrated collection scenes, not an entry-point sampler."""
import math
import random
from types import SimpleNamespace
from roboevolve.configs import read_config

def standing_y(robot, table, root, clearance):
    """Find the first horizontal contact using each enabled collision solid."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull
    from roboevolve.utils.pose import Pose
    root = Pose([root[0], 0., *root[2:]], device='cpu')
    contacts = []
    for link, part in zip(robot.links, robot.transformed()):
        vertices = (part[0] @ root.R[0].T + root.p[0]).double().numpy()
        planes = ConvexHull(vertices).equations
        planes[:, 3] -= clearance * np.linalg.norm(planes[:, :2], axis=1)
        for solid in table:
            solid = solid.double().numpy()
            if vertices[:, 2].max() <= solid[:, 2].min() or solid[:, 2].max() <= vertices[:, 2].min():
                continue
            desk = ConvexHull(solid).equations
            matrix = np.concatenate((np.c_[planes[:, :3], -planes[:, 1]],
                                     np.c_[desk[:, :3], np.zeros(len(desk))]))
            result = linprog([0., 0., 0., 1.], A_ub=matrix,
                b_ub=-np.r_[planes[:, 3], desk[:, 3]], bounds=[(None, None)]*4, method='highs')
            if result.status == 0:
                contacts.append((float(result.x[3]), link))
            elif result.status != 2:
                raise RuntimeError(result.message)
    y, link = min(contacts)
    return math.floor((y-.0001)*10000)/10000, link


def resolve_collection_scene(config, resources, *, selected, shared_table=False, episode_ids=None):
    from plugin.randomizer.collision import actor_parts
    from plugin.randomizer.declarations import ActorDeclaration, RandomActor, RandomPose, SceneLayout
    from plugin.randomizer.scene import resolve_robot_pose
    from roboevolve.configs.task_runtime import task_key
    from roboevolve.utils.pose import Pose

    name, seed, count = task_key(config['task']), config['seed'], config['num_envs']
    options, background, spacing, selection = selected
    table = options['table']
    if 'random_actor' in table:
        choice = table['random_actor']
        sampler = choice if isinstance(choice, RandomActor) else RandomActor(pattern=choice)
        if episode_ids is not None and not shared_table:
            paths = sampler
        else:
            rng = random.Random(f'{seed}:{name}:desk')
            candidates = sampler.choices(resources, 'rigid')
            # The AutoBio mechanism solver builds one collision template per batch.
            paths = ([str(rng.choice(candidates))] * count if shared_table else
                     [str(rng.choice(candidates)) for _ in range(count)])
    else:
        paths = table['res_path']
        paths = list(paths) if isinstance(paths, (list, tuple)) else [paths] * count
        if len(paths) != count:
            raise ValueError('Table assignments require one asset per env')
    layout = SceneLayout()
    layout.actors = [ActorDeclaration('table', 'rigid', paths,
        table['pose'] if 'pose' in table else RandomPose(**table['random_pose']))]
    entries, poses = layout.resolve(resources, num_envs=count, seed=seed, check_fixed=True,
                                    task_id=name if episode_ids is not None else None, episode_ids=episode_ids)
    if isinstance(paths, RandomActor):
        paths = [str(entry.resource.usd_path) for entry in entries['table']]
    placement = config['placement']
    shifts, limiting_links = [0.] * count, [None] * count
    root = options.get('robot_pose')
    if root is not None:
        working_y = root[1] + placement['approach_distance']
        config['capture']['approach_y'] = working_y if placement['approach_distance'] else None
    if placement['fit_desk']:
        if root is None:
            raise ValueError('fit_desk requires task_options.robot_pose')
        asset = resources.assets_root / 'embodiments' / options['robot_name']
        robot = read_config(asset / 'config.yml')
        metadata = {'layout_bbox': robot['layout_bbox'], 'layout_collision': {
            'urdf_path': str(asset/robot['urdf_path']), 'packages': {asset.name: str(asset)},
            'joint_positions': robot['joint_positions']}}
        geometry = resources.get_robot_collision_geometry(metadata['layout_collision'])
        solids = actor_parts(resources, entries['table'])
        matrices = poses['table'].to_transformation_matrix()
        gap = placement['clearance']
        table_pose = poses['table'][:].clone()
        for env, (parts, matrix) in enumerate(zip(solids, matrices, strict=True)):
            world_solids = [v @ matrix[:3, :3].T + matrix[:3, 3] for v in parts]
            contact_y, limiting_links[env] = standing_y(geometry, world_solids, root, gap)
            shifts[env] = working_y - contact_y
            table_pose[env, 1] += shifts[env]
        poses['table'] = Pose(table_pose)
        bbox = resources.get_bboxes(entry.resource for entry in entries['table'])
        for y in {root[1], working_y}:
            request = RandomPose(x=root[0], y=y, z=root[2], quaternion=tuple(root[3:]), clearance=gap)
            resolve_robot_pose(SimpleNamespace(name='robot', metadata=metadata, pose=request),
                [('table', bbox, poses['table'], (1., 1., 1.), tuple(range(count)), solids)],
                count, resources, seed=seed)
    elif root is not None and placement['front_extent'] is not None:
        # Align the desk's near edge with the calibrated front of the robot.
        bbox = resources.get_bboxes(entry.resource for entry in entries['table'])
        matrix = poses['table'].to_transformation_matrix()
        center, half = bbox.mean(1), (bbox[:, 1] - bbox[:, 0]) / 2
        near_y = ((matrix[:, 1, :3] * center).sum(1) + matrix[:, 1, 3]
                  - (matrix[:, 1, :3].abs() * half).sum(1))
        offset = working_y + placement['front_extent'] + placement['clearance'] - near_y
        table_pose = poses['table'][:].clone()
        table_pose[:, 1] += offset
        poses['table'], shifts = Pose(table_pose), offset.tolist()
    options['table'] = {'res_path': paths, 'pose': poses['table'][:].tolist()}
    config.update(task_options=options, scene_id=selection['scene_id'], background=background, env_spacing=spacing)
    return {'seed': seed, 'scene_id': selection['scene_id'], 'table': paths,
        'table_pose': options['table']['pose'], 'table_shift_y': shifts,
        'robot': options['robot_name'], 'robot_pose': options.get('robot_pose'),
        'approach_y': config['capture']['approach_y'], 'limiting_robot_link': limiting_links}
