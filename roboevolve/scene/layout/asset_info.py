"""Read-only asset geometry and semantic annotations for scene declarations."""
from dataclasses import dataclass, field
from pathlib import Path

import torch
from isaaclab.utils.math import pose_inv

from roboevolve.scene.layout.layout_manager import ActorResource
from roboevolve.utils.pose import Pose


@dataclass
class AssetInfo:
    """Detached asset information; no scene ownership or runtime handles."""

    path: Path
    metadata: dict
    model: dict
    bbox: torch.Tensor
    bodies: dict[str, str]
    body_frames: dict[str, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def load(cls, kind, path, *, resources):
        """Use the caller-owned catalog; this query never creates a second manager."""
        return resources.describe_actor(kind, path)

    def joint(self, role):
        matches = [j for j in self.metadata["articulation"]["semantic_joints"]
                   if j["semantic_id"] == role]
        if len(matches) != 1:
            raise ValueError(f"{self.path}: expected one {role!r} joint")
        return matches[0]

    def single_joint_index(self):
        """Return zero only for assets declaring one enabled moving joint."""
        if self.metadata["articulation"]["enabled_nonfixed_joint_count"] != 1:
            raise NotImplementedError(f"{self.path}: select a joint by name for multi-joint assets")
        return 0

    def body_path(self, *, canonical=False, allow_root=False):
        """Runtime body path; canonical=True also requires identity body-to-annotation transform."""
        if not self.bodies and allow_root:
            # Static collision meshes may intentionally omit a RigidBodyAPI.  In
            # that case contact sensors address the actor root itself.
            return ""
        if len(self.bodies) != 1:
            raise ValueError(f"{self.path}: select a specific articulation link for contact sensing")
        name, path = next(iter(self.bodies.items()))
        if canonical:
            frame = self.body_frames.get(name)
            if frame is None or not torch.allclose(frame, torch.eye(4).to(frame), atol=1e-5, rtol=0):
                raise ValueError(f"{self.path}: native body and canonical annotations use different frames")
        return path

    def functional_index(self, point_id):
        rows = self.model["legacy"]["functional_matrix"]
        return [row if isinstance(row, str) else row["ref"] for row in rows].index(point_id)

    def bounds(self, pose, frame=None, *, env_ids=None):
        # A single model has the same geometry for every selected environment.
        matrix = Pose(pose).to_transformation_matrix()
        if frame is not None:
            matrix = pose_inv(frame) @ matrix
        corners = torch.cartesian_prod(*[self.bbox[:, i] for i in range(3)]).to(pose)
        points = corners @ matrix[:, :3, :3].transpose(-1, -2) + matrix[:, None, :3, 3]
        return points.amin(1), points.amax(1)

    def for_env(self, env_id):
        """A single asset applies to every env; batches select the assigned row."""
        return self


@dataclass
class AssetInfoBatch:
    """Explicit per-env geometry; never substitute the first model's bounds."""

    entries: tuple[AssetInfo, ...]

    def for_env(self, env_id):
        return self.entries[env_id]

    def body_path(self, *, canonical=False, allow_root=False):
        paths = {entry.body_path(canonical=canonical, allow_root=allow_root) for entry in self.entries}
        if len(paths) != 1:
            raise ValueError("Contact sensor requires one normalized body path across the asset batch")
        return paths.pop()

    def bounds(self, pose, frame=None, *, env_ids=None):
        ids = tuple(range(len(self.entries))) if env_ids is None else tuple(env_ids)
        bounds = [self.entries[env].bounds(pose[row:row+1], None if frame is None else frame[row:row+1])
                  for row, env in enumerate(ids)]
        return tuple(torch.cat([bound[axis] for bound in bounds]) for axis in (0, 1))


def canonical_body_path(resource, *, resources):
    """Validate the body frame; ActorResource returns its normalized runtime path."""
    from pxr import UsdGeom, UsdPhysics
    from roboevolve.utils.usd_structure import schema_prims

    path = resources.prepare_actor(resource).resource.usd_path if isinstance(resource, ActorResource) else resource.usd_path
    resource = resource.resource if isinstance(resource, ActorResource) else resource
    stage = resources.source_stage(path)
    root = stage.GetPrimAtPath(resource.source_prim_path)
    bodies = list(schema_prims(root, UsdPhysics.RigidBodyAPI))
    if len(bodies) != 1:
        raise ValueError(f"{resource.usd_path}: expected exactly one rigid body")
    matrix = torch.tensor(UsdGeom.XformCache().GetLocalToWorldTransform(bodies[0]), dtype=torch.float64).T
    if not torch.allclose(matrix, torch.eye(4, dtype=matrix.dtype), atol=1e-5, rtol=0):
        raise ValueError(f"{resource.usd_path}: native body and canonical annotations use different frames")
    return str(bodies[0].GetPath()).removeprefix(str(root.GetPath()))
