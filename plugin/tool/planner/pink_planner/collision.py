"""URDF link spheres against each other and occupied env-axis-aligned voxels."""

import numpy as np
import pinocchio as pin
from scipy.spatial import cKDTree

from plugin.tool.planner.curobo_planner.backend import _load_yaml

from .kinematics import transform


class CollisionChecker:
    def __init__(self, robot, kin, options, workspace_radius=None):
        if workspace_radius is not None and (not np.isfinite(workspace_radius) or workspace_radius <= 0):
            raise ValueError("Collision workspace radius must be finite and positive")
        self.workspace_radius = workspace_radius
        self.robot = robot
        spheres = kin.get("collision_spheres") or {}
        if isinstance(spheres, str):
            spheres = _load_yaml(spheres)["collision_spheres"]
        self.links = []
        labels, radii, self_radii = [], [], []
        buffer = kin.get("collision_sphere_buffer", 0.0)
        for link in kin.get("collision_link_names") or spheres:
            entries = [s for s in spheres.get(link, ()) if s["radius"] > 0.0]
            if not entries:
                continue
            if not robot.model.existFrame(link):
                raise ValueError(f"Missing collision frame {link!r}")
            centers = np.array([s["center"] for s in entries])
            self.links.append((robot.model.getFrameId(link), centers))
            for sphere in entries:
                labels.append(link)
                radii.append(sphere["radius"] + (buffer.get(link, 0.0) if isinstance(buffer, dict) else buffer))
                self_radii.append(sphere["radius"] + (kin.get("self_collision_buffer") or {}).get(link, 0.0))
        self.radii = np.array(radii)
        ignore = kin.get("self_collision_ignore") or {}
        self_check = options.get(
            "self_collision_check", options.get("motion_gen_kwargs", {}).get("self_collision_check", True)
        )
        pairs = [
            (i, j)
            for i, a in enumerate(labels)
            for j, b in enumerate(labels[:i])
            if self_check and a != b and b not in ignore.get(a, ()) and a not in ignore.get(b, ())
        ]
        self.i, self.j = np.asarray(pairs, dtype=int).reshape(-1, 2).T
        padded = np.array(self_radii)
        self.minimum_sq = (padded[self.i] + padded[self.j]) ** 2
        self.key = self.tree = None

    def update(self, world):
        if not world or not world["points"]:
            self.tree = self.key = None
            return
        if not self.links:
            raise ValueError("A collision world requires robot collision spheres")
        pose = world["pose"]
        env_to_base = transform(pose[:3], pose[3:])
        self.to_env = (self.robot.base * env_to_base).inverse()
        key = world.signature[:3]
        resolution = world["resolution"]
        if self.workspace_radius is not None:
            cell = np.floor(env_to_base.inverse().translation / resolution)
            key = (*key, tuple(cell))
        if key != self.key:
            points = np.asarray(world["points"])
            if self.workspace_radius is not None:
                # One voxel covers centre quantization and voxel half-width.
                anchor = (cell + 0.5) * resolution
                keep = np.max(np.abs(points - anchor), axis=1) <= self.workspace_radius + resolution + 1e-6
                points = points[keep]
            self.tree = cKDTree(points)
            self.half = 0.5 * resolution
            self.key = key

    def valid(self, q):
        if not np.isfinite(q).all() or np.any(q < self.robot.lower - 1e-8) or np.any(q > self.robot.upper + 1e-8):
            return False
        if not len(self.i) and self.tree is None:
            return True
        pin.framesForwardKinematics(self.robot.model, self.robot.data, q)
        placements = self.robot.data.oMf
        centers = np.vstack(
            [local @ placements[i].rotation.T + placements[i].translation for i, local in self.links]
        )
        delta = centers[self.i] - centers[self.j]
        if np.any(np.einsum("ij,ij->i", delta, delta) < self.minimum_sq):
            return False
        if self.tree is not None:
            points = centers @ self.to_env.rotation.T + self.to_env.translation
            hits = self.tree.query_ball_point(points, self.radii + np.sqrt(3.0) * self.half)
            for center, radius, indices in zip(points, self.radii, hits):
                if indices:
                    offset = np.maximum(np.abs(self.tree.data[indices] - center) - self.half, 0.0)
                    if np.any(np.sum(offset**2, axis=1) <= radius**2):
                        return False
        return True
