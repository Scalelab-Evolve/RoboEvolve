"""Tasks performed at a stationary workbench."""

from task.base_task import BaseTask
from task.workbench import WorkbenchScene


class TabletopTask(WorkbenchScene, BaseTask):
    """Single-table, single-robot task with optional particle actors."""

    def add_cloth(self, name, category, model_ids, *, x, y, yaw, height, solver, placement_frame=None, **actor_options):
        """Place the garment center on the tabletop, optionally using another XY/yaw frame."""
        import torch
        from roboevolve.utils.pose import Pose, math_utils
        from plugin.randomizer import RandomClothPose
        info = self.assets[name] = self.asset_resources.describe_actor(
            "flexible", [f"{category}/{model}" for model in model_ids])
        plane = Pose(self.env_builder.scene_layout.observation().read("layout/actor/table/surface_pose"))
        if placement_frame is not None:
            plane.p[:, :2] = placement_frame.p[:, :2]
            plane.q = placement_frame.q
        centers = torch.tensor([entry.model["dimensions"]["local_center_offset"] for entry in info.entries])
        if self.randomize and getattr(type(self.env_builder), "supports_random_cloth_pose", False):
            pose = RandomClothPose(
                x=x,
                y=y,
                yaw=yaw,
                height=height,
                plane=plane,
                center_offsets=centers,
            )
        else:
            generator = torch.Generator(device="cpu").manual_seed(self.asset_seed)
            samples = torch.rand(self.asset_num_envs, 3, generator=generator) if self.randomize else torch.full((self.asset_num_envs, 3), .5)
            low, high = torch.tensor((x[0], y[0], yaw[0])), torch.tensor((x[1], y[1], yaw[1]))
            values = low + samples * (high - low)
            quaternion = math_utils.quat_from_euler_xyz(torch.zeros_like(values[:, 2]), torch.zeros_like(values[:, 2]), values[:, 2])
            local = Pose(torch.cat((values[:, :2], torch.full_like(values[:, :1], height), quaternion), dim=-1))
            local.p -= torch.einsum("nij,nj->ni", local.R, centers)
            pose = Pose.from_matrix(plane.to_transformation_matrix() @ local.to_transformation_matrix())
        self.cfg.observation_keys += (f"actor/{name}/particles/env",)
        return self.create_actor(type="cloth", name=name, res_path=[str(entry.path) for entry in info.entries],
                                 pose=pose, solver=solver, **actor_options)

    def particle_region_weights(self, actor, names):
        """Build centroid weights once; semantic vertex IDs remain asset-owned."""
        import torch
        models = [entry.model["deformable"] for entry in self.assets[actor].entries]
        weights = torch.zeros(len(models), len(names), max(model["particle_count"] for model in models))
        for env, model in enumerate(models):
            for region, name in enumerate(names):
                indices = model["semantic_regions"][name]
                weights[env, region, indices] = 1. / len(indices)
        return weights

    def add_fluid(self, name, container, *, volume_ml, **options):
        """Declare a fluid population owned by an already declared vessel."""
        self.cfg.observation_keys += (f"actor/{name}/particles/env",)
        return self.create_actor(name, actor_type="fluid", container=container, volume_ml=volume_ml, **options)
