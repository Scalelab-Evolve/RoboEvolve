"""Point-cloud collision adapter for cuRobo V2's native scene checker."""
import hashlib
import json
import math
import torch
from roboevolve.utils.collision import voxel_mesh
from roboevolve.utils.pose import Pose


def workspace_cloud(points, resolution, pose, radius):
    """Conservative env-space crop around a moving planner base.

    ``pose`` maps env coordinates to the base. A sphere bounding all robot
    collision shapes fits in this env-axis-aligned cube for every base rotation.
    Quantizing the crop centre enables mesh reuse; one voxel of padding covers
    both centre quantization and the occupied cubes' half widths.
    """
    transform = Pose(points.new_tensor([*pose[:3], *pose[4:], pose[3]]))
    centre = transform.inv().p[0]
    cell = torch.floor(centre / resolution).to(torch.int64)
    anchor = (cell.to(points.dtype) + .5) * resolution
    keep = (points - anchor).abs().amax(dim=1) <= radius + resolution + 1e-6
    return points[keep], tuple(cell.tolist())


class PointCloudScene:
    def __init__(self, planner, workspace_radius=None):
        self.planner = planner
        if workspace_radius is not None and (not math.isfinite(workspace_radius) or workspace_radius <= 0):
            raise ValueError('collision workspace radius must be finite and positive')
        self.workspace_radius = workspace_radius
        self.geometry_key = None
        self.points = None
        self.key = None
        self.pose = None
        self.mesh = None

    def update(self, world):
        from curobo.scene import Scene as SceneCfg, Mesh
        from curobo.types import Pose
        if world is None:
            if self.key is not None:
                self.planner.clear_scene_cache()
                self.key = self.pose = self.mesh = None
            return
        if set(world) != {'id', 'timestamp', 'points', 'resolution', 'pose'}:
            raise ValueError('collision world requires id, timestamp, points, resolution, pose')
        geometry_key = (world['id'], world['timestamp'], world['resolution'])
        pose = tuple(world['pose'])  # cuRobo wxyz, env frame transformed into robot base
        if geometry_key != self.geometry_key:
            self.points = torch.tensor(world['points'], dtype=torch.float32).reshape(-1, 3)
            self.geometry_key = geometry_key
        points = self.points
        key = geometry_key
        if self.workspace_radius is not None:
            points, cell = workspace_cloud(points, float(world['resolution']), pose, self.workspace_radius)
            key = (*geometry_key, cell, self.workspace_radius)
        if key != self.key:
            vertices, faces = voxel_mesh(points, float(world['resolution']))
            # Clear the geometry cache too: reusing a mesh name would retain
            # the previous Warp mesh even after update_world().
            self.planner.clear_scene_cache()
            self.planner.scene_collision_checker.data.meshes.clear(clear_warp_cache=True)
            if vertices:
                name = 'background_' + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
                mesh = Mesh(name=name, pose=list(pose), vertices=vertices, faces=faces)
                self.planner.update_world(SceneCfg(mesh=[mesh]))
                self.mesh = name
            else:
                self.planner.update_world(SceneCfg())
                self.mesh = None
            self.key, self.pose = key, pose
        elif pose != self.pose:
            if self.mesh is not None:
                checker = self.planner.scene_collision_checker
                checker.update_obstacle_pose(self.mesh, Pose.from_list(list(pose)))
                if self.planner.graph_planner is not None:
                    self.planner.graph_planner.reset_buffer()
            self.pose = pose
