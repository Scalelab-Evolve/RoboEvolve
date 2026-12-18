"""Lazy static collision publication owned by BackgroundManager."""
import hashlib
import json
import math
import uuid
from pathlib import Path
import torch
from roboevolve.utils.collision import CollisionCloud, boxes_to_cloud


class BackgroundCollisionSource:
    def _init_collision(self):
        self._collision_signature = None
        self._collision_timestamp = 0
        self._collision_cloud = None
        self._collision_override = None
        self._collision_id = 'empty'
        self._collision_publication_id = uuid.uuid4().hex

    def _collision_binding(self):
        bindings = []
        for name in sorted(self._loaded):
            cfg = self._configs[name]
            if cfg.kind in {'3dgs', 'usd'}:
                bindings.append(dict(name=name, kind=cfg.kind, path=str(self._assets[name].path),
                                     pose=cfg.pose, scale=cfg.scale, collision=cfg.collision))
        return bindings

    def collision_descriptor(self):
        bindings = self._collision_binding()
        signature = json.dumps(bindings, sort_keys=True)
        if signature != self._collision_signature:
            self._collision_signature = signature
            self._collision_timestamp += 1
            self._collision_cloud = self._collision_override = None
            self._collision_id = hashlib.sha256(signature.encode()).hexdigest()
        return {'id': self._collision_id, 'timestamp': self._collision_timestamp,
                'frame': 'env', 'fields': ('points', 'resolution', 'timestamp')}

    def set_collision_timestamp(self, timestamp):
        """Publish changed source geometry on the next read, at a scene-edit boundary.

        Static simulation steps never call this. File changes alone deliberately
        do not invalidate collision data.
        """
        self.collision_descriptor()
        if type(timestamp) is not int or timestamp <= self._collision_timestamp:
            raise ValueError('collision timestamp must be a strictly increasing integer')
        self._collision_timestamp = timestamp
        self._collision_cloud = None

    def set_collision_cloud(self, points, *, resolution, timestamp):
        cloud = CollisionCloud.voxelize(points, resolution)
        self.set_collision_timestamp(timestamp)
        # Independent worlds may publish different clouds at the same version.
        # Keep a stable identity for this publisher so its backend can be reused.
        self._collision_id = 'published:' + self._collision_publication_id
        # Explicit publication takes ownership; future caller mutations cannot
        # silently change geometry without advancing the timestamp.
        self._collision_override = CollisionCloud(cloud.points.clone(), cloud.resolution)

    def collision_cloud(self):
        self.collision_descriptor()
        if self._collision_override is None and self._scene is not None and any(
                binding['kind'] == 'usd' for binding in self._collision_binding()):
            origins = self._scene.env_origins
            if bool((origins != 0).any()):
                raise ValueError('Shared world-space USD collision requires zero env origins; use an env-local 3DGS collision source for replicated environments')
        if self._collision_cloud is not None:
            return self._collision_cloud
        if self._collision_override is not None:
            self._collision_cloud = self._collision_override
            return self._collision_cloud
        from roboevolve.utils.pose import Pose
        clouds, resolutions = [], set()
        for binding in self._collision_binding():
            settings = binding['collision']
            resolution = float(settings.get('resolution', .05))
            resolutions.add(resolution)
            path = Path(binding['path'])
            transform = Pose(binding['pose'], device='cpu')
            scale = torch.tensor(binding['scale'])
            if 'boxes' in settings:
                # Boxes are authored in asset coordinates. Voxelize after
                # transforming individual boxes, not the entire scene bbox.
                boxes = torch.tensor(settings['boxes'], dtype=torch.float32).reshape(-1,2,3)
                indices = torch.tensor([(x,y,z) for x in (0,1) for y in (0,1) for z in (0,1)])
                corners = boxes[:,indices,torch.arange(3)] * scale
                corners = corners @ transform.R[0].T + transform.p[0]
                points = boxes_to_cloud(torch.stack((corners.amin(1),corners.amax(1)),1),resolution).points
            else:
                if settings.get('points_path'):
                    import numpy as np
                    source = Path(settings['points_path'])
                    source = source if source.is_absolute() else path.parent / source
                    points = torch.from_numpy(np.load(source, allow_pickle=False)).to(torch.float32)
                elif binding['kind'] == '3dgs':
                    from roboevolve.scene.sensor.sensors.utils.gaussian_ply import _load_gaussian_ply
                    splats = _load_gaussian_ply(path, max_points=-1, include_sh=False)
                    points = torch.from_numpy(splats.means[splats.opacities >= settings.get('opacity_threshold', .5)])
                else:
                    # USD collision geometry belongs to the physical world;
                    # a shared env-local cloud must be authored explicitly.
                    raise ValueError('USD background collision requires collision.boxes or points_path in env-aligned asset coordinates')
                points = (points * scale) @ transform.R[0].T + transform.p[0]
            # Exclusions are authored in env coordinates, after background pose/scale.
            # Filter source points before voxelization. Project their eventual solid
            # cell into each box so no surviving voxel protrudes into the workspace.
            centres = (torch.floor(points / resolution) + .5) * resolution
            keep = torch.ones(len(points), dtype=torch.bool)
            for box in settings.get('exclusion_boxes', ()):
                angle = math.radians(box.get('yaw_degrees', 0.))
                c, s = math.cos(angle), math.sin(angle)
                rotation = points.new_tensor(((c, -s, 0), (s, c, 0), (0, 0, 1)))
                local = (centres - points.new_tensor(box['center'])) @ rotation
                voxel_half = rotation.abs().sum(0) * (resolution / 2)
                keep &= ~(local.abs() <= points.new_tensor(box['size']) / 2 + voxel_half).all(-1)
            cloud = CollisionCloud.voxelize(points[keep], resolution)
            clouds.append(cloud.points)
        if len(resolutions) > 1:
            raise ValueError('active backgrounds must use the same collision resolution')
        resolution = next(iter(resolutions), .05)
        points = torch.unique(torch.cat(clouds), dim=0) if clouds else torch.empty((0,3))
        self._collision_cloud = CollisionCloud(points, resolution)
        return self._collision_cloud

    def available_keys(self):
        return ('collision/points', 'collision/resolution', 'collision/timestamp')

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        """Collision data is materialized lazily by read_observation."""

    def read_observation(self, key, *, env_ids=None):
        if key not in self.available_keys():
            raise KeyError(key)
        if self._scene is None:
            raise RuntimeError('Bind the Scene before reading collision observations')
        count = len(self._scene.env_origins) if env_ids is None else len(env_ids)
        if key == 'collision/timestamp':
            value = torch.tensor(self.collision_descriptor()['timestamp'], dtype=torch.int64)
        else:
            cloud = self.collision_cloud()
            value = cloud.points if key.endswith('/points') else torch.tensor(cloud.resolution)
        return value.unsqueeze(0).expand(count, *value.shape)
