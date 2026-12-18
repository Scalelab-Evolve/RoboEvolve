"""Session-local grasp annotations; no scene replacement or asset writes."""
import torch
from roboevolve.plugin.plugin_manager import FunctionTool, ToolSpec, ExecutionSpec
from roboevolve.utils.pose import Pose
from plugin.common.batch import selected_env_ids


class GraspAnnotations:
    def __init__(self):
        self.points = {}

    def key(self, observation, actor, name, env):
        return (observation.metadata['world_id'], actor, name, env)

    def register(self, observation, args):
        envs = selected_env_ids(args)
        actor, name = args['actor'], args['name']
        reference = observation.read(f'actor/{actor}/pose', env_ids=envs)
        points = torch.as_tensor(args['poses'], dtype=reference.dtype, device=reference.device)
        if points.ndim == 2:
            points = points.unsqueeze(0).expand(len(envs), -1, -1)
        if points.ndim != 3 or points.shape[0] != len(envs) or points.shape[1] < 1 or points.shape[2] != 7:
            raise ValueError('poses must be actor-local [K,7] or [N,K,7] XYZ+xyzw')
        if not torch.isfinite(points).all() or not torch.allclose(points[..., 3:].norm(dim=-1), torch.ones_like(points[..., 0]), atol=1e-4):
            raise ValueError('Grasp annotations require finite positions and unit quaternions')
        for row, env in enumerate(envs):
            self.points[self.key(observation, actor, name, env)] = points[row].detach().clone()
        return {'name': name, 'actor': actor, 'count': points.shape[1], 'frame': 'actor', 'persistent': False}

    def read(self, observation, args):
        envs = selected_env_ids(args)
        actor, name = args['actor'], args['name']
        local = torch.stack([self.points[self.key(observation, actor, name, env)] for env in envs])
        actor_pose = observation.read(f'actor/{actor}/pose', env_ids=envs)
        local = local.to(actor_pose)
        return Pose.from_matrix(Pose(actor_pose).to_transformation_matrix()[:, None] @ Pose(local).to_transformation_matrix())[:]

    def close(self):
        self.points.clear()


def register(manager):
    service = manager.create_extension('grasp_annotations', 'plugin.interaction.grasp_annotations:GraspAnnotations')
    manager.register(FunctionTool(ToolSpec('interaction.register_grasp_points',
        'Register named actor-local grasp frames in this session without modifying physics or files.',
        category='interaction'), service.register))
    manager.register(FunctionTool(ToolSpec('interaction.grasp_points',
        'Read dynamically registered grasp frames transformed by the current actor pose.',
        category='calculation', execution=ExecutionSpec(access='observe')), service.read))
