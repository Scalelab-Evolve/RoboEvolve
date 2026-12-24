"""Tasks performed at a stationary workbench."""

from random import Random

from task.base_task import BaseTask
from task.workbench import WorkbenchScene


def object_label(category):
    """Convert asset category IDs to the object names used in placement instructions."""
    name = category.split("_", 1)[-1]
    labels = {"rubikscube": "puzzle cube", "toycar": "toy car",
              "playingcards": "playing cards", "woodenblock": "wooden block"}
    return labels.get(name, name.replace("-", " ").replace("_", " "))


class TabletopTask(WorkbenchScene, BaseTask):
    """Single-table, single-robot task with optional particle actors."""

    def asset_rng(self, namespace=None):
        """Sample one asset family per World before cloning. Keep the original seed keys."""
        return Random(self.asset_seed if namespace is None else f"{self.asset_seed}:{namespace}")

    def add_box(self, name, size, pose, *, fixed=False, points=None, color=(.35, .35, .35)):
        """Native primitive; pose is relative to the actual tabletop in each env."""
        from plugin.randomizer import SurfaceRelativePose
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.sim import CuboidCfg, RigidBodyPropertiesCfg, CollisionPropertiesCfg, MassPropertiesCfg, PreviewSurfaceCfg
        native = RigidObjectCfg(prim_path=f"{{ENV_REGEX_NS}}/{name}", spawn=CuboidCfg(
            size=tuple(size), rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=fixed),
            collision_props=CollisionPropertiesCfg(), mass_props=MassPropertiesCfg(mass=.05),
            visual_material=PreviewSurfaceCfg(diffuse_color=color), activate_contact_sensors=True))
        return self.create_actor(name, actor_type="rigid", ref_or_path=native, pose=SurfaceRelativePose(tuple(pose), on="table"),
                                 frame="env", points=points or {})

    def add_asset_parts(self, name, category, model_id, *, pose, support="stand"):
        """Place a tool and its separate bodies using each model's authored support transform."""
        from isaaclab.utils.math import pose_inv
        from plugin.randomizer import SurfaceRelativePose
        from roboevolve.scene.actor import configure_body
        from roboevolve.utils.pose import Pose

        resources = self.asset_resources
        info = resources.describe_actor("rigid", [f"{category}/{i}" for i in model_id])
        parts = info.for_env(0).model["parts"]

        def relative(part):
            offsets = [entry.model["parts"][part]["object_pose"] for entry in info.entries]
            # The asset catalog stores quaternions in wxyz order.
            return Pose(pose.new_tensor([(*o["p"], *o["q"][1:], o["q"][0]) for o in offsets])).to_transformation_matrix()

        def declare(key, batch, matrix):
            self.assets[key] = batch
            first = batch.for_env(0)
            prepared = resources.prepare_actor(resources.load_actor("rigid", first.path))
            return self.create_actor(key, actor_type="rigid",
                ref_or_path=str(prepared.resource.usd_path), resource_type="rigid",
                resource_paths=tuple(entry.path / "object.usd" for entry in batch.entries),
                pose=SurfaceRelativePose(tuple(Pose.from_matrix(matrix)[:].tolist()), on="table"), frame="env",
                points=first.metadata["points"], configure_prim=configure_body)

        support_pose = Pose(pose).to_transformation_matrix()
        object_pose = support_pose @ relative(support)
        actor = declare(name, info, object_pose)
        added = {}
        for part in parts:
            paths = [str(entry.path / entry.model["parts"][part]["path"]) for entry in info.entries]
            batch = resources.describe_actor("rigid", paths)
            matrix = support_pose if part == support else object_pose @ pose_inv(relative(part))
            added[part] = declare(part, batch, matrix)
        return actor, added

    def add_cloth(self, name, category, model_ids, *, x, y, yaw, height, solver, placement_frame=None, **actor_options):
        """Place the garment center on the tabletop, optionally using another XY/yaw frame."""
        import torch
        from roboevolve.utils.pose import Pose
        from plugin.randomizer import RandomClothPose
        info = self.assets[name] = self.asset_resources.describe_actor(
            "flexible", [f"{category}/{model}" for model in model_ids])
        plane = Pose(self.env_builder.scene_layout.observation().read("layout/actor/table/surface_pose"))
        if placement_frame is not None:
            plane.p[:, :2] = placement_frame.p[:, :2]
            plane.q = placement_frame.q
        centers = torch.tensor([entry.model["dimensions"]["local_center_offset"] for entry in info.entries])
        if not self.randomize:
            x, y, yaw = (sum(bounds) / 2 for bounds in (x, y, yaw))
        pose = RandomClothPose(x=x, y=y, yaw=yaw, height=height, plane=plane, center_offsets=centers)
        if not self.randomize or not getattr(type(self.env_builder), "supports_random_cloth_pose", False):
            keys = self.layout_keys(range(self.asset_num_envs)) if hasattr(self, "episode_ids") else {}
            pose = pose.sample(self.asset_num_envs, self.asset_seed, **keys)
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
