"""Construction state and live layout sources sharing one Observation contract.

Only sources read native state. Policies receive Tensor observations plus catalog
identities. BuildView commits resolved interactions without spawning or stepping.
"""
from dataclasses import replace

import torch

from roboevolve.interface import CreateScene, ReplaceScene, PlaceScene
from roboevolve.observation import Observation
from roboevolve.utils.pose import Pose


def actor_geometry(resources, kind, paths, scale):
    if kind == "prim":
        return torch.zeros(len(paths), 2, 3), None, None
    entries = tuple(resources.load_actor(kind, path) for path in paths)
    boxes = resources.get_bboxes(entry.resource for entry in entries)
    surfaces = [entry.metadata.get("surface") for entry in entries]
    surface = (Pose([item["pose"] for item in surfaces], device="cpu")[:]
               if all(item is not None for item in surfaces) else None)
    bounds = (torch.tensor([item["bounds"] for item in surfaces], dtype=torch.float32)
              if surface is not None else None)
    return boxes, surface, bounds


def surface_pose(pose, local, scale):
    local = local.to(pose).clone()
    local[:, :3] *= scale.to(pose)
    return Pose.from_matrix(Pose(pose).to_transformation_matrix()
                           @ Pose(local).to_transformation_matrix())[:]


class BuildView:
    """Single authoritative construction graph, committed before native creation."""
    def __init__(self, resources, num_envs, *, seed=None):
        self.resources = resources
        self.num_envs = num_envs
        self.seed = seed
        self.revision = 0
        self.areas = []
        self.visuals = {}
        self.robot_placements = {}
        self._actors = {}
        self._robots = {}
        self._objects = {}
        self._cache = {}
        self._frozen = False
        self._result = {}

    @property
    def actors(self):
        return tuple(self._actors.values())

    def actor(self, name):
        return self._actors[name]

    def configure_actor(self, name, **options):
        self._require_mutable()
        declaration = self._actors[name]
        updated = replace(declaration, options={**declaration.options, **options})
        obj = self._objects['actor', name]
        if 'scale' in options:
            scale = torch.tensor(options['scale'], dtype=torch.float32).expand(self.num_envs, -1)
            bbox, surface, bounds = actor_geometry(self.resources, updated.actor_type, updated.res_path, scale)
            obj = {**obj, 'scale': scale, 'bbox': bbox, 'surface': surface,
                   'surface_bounds': None if bounds is None else bounds * scale[:, None, :2]}
        self._actors[name] = updated
        self._objects['actor', name] = obj
        self._changed()

    def _require_mutable(self):
        if self._frozen:
            raise RuntimeError("Construction view is frozen")

    def _changed(self):
        self.revision += 1
        self._cache.clear()

    def freeze(self):
        self._frozen = True
        return self.actors

    def run(self, tool, **args):
        """Drive a layout tool with construction observations, without a live Runtime."""
        operations = tool.function(self.observation(), args, resources=self.resources)
        response = None
        while True:
            try:
                command = operations.send(response)
            except StopIteration as done:
                return done.value
            response = self.execute(command)

    def execute(self, command, *, actor_poses=None):
        self._require_mutable()
        envs = tuple(range(self.num_envs)) if command.env_ids is None else command.env_ids
        if command.expected_revision not in (None, self.revision):
            raise RuntimeError("Stale layout interaction; read a fresh observation and resolve again")
        if envs != tuple(range(self.num_envs)):
            raise ValueError("Construction commands must describe the complete env assignment")
        actor_poses = actor_poses or {}
        if actor_poses and (not isinstance(command, CreateScene) or isinstance(command, ReplaceScene)):
            raise ValueError("Joint actor moves require a creation command")
        for name, pose in actor_poses.items():
            if (name not in self._actors or not isinstance(pose, Pose) or pose[:].shape != (self.num_envs, 7)
                    or not torch.isfinite(pose[:]).all()):
                raise ValueError(f"Joint placement needs one pose per env for existing actor {name!r}")
        if isinstance(command, CreateScene):
            pending_robots = {}
            all_names = [item.name for item in command.actors] + [item['name'] for item in command.robots]
            if len(set(all_names)) != len(all_names):
                raise ValueError("Duplicate scene component name")
            for options in command.robots:
                name = options['name']
                if any(key[1] == name for key in self._objects):
                    raise ValueError(f"Duplicate robot {name!r}")
                cfg = self.resources.load_robot(options['res_path']).make_robot_cfg(
                    **{key: value for key, value in options.items() if key != 'res_path'})
                pending_robots[name] = (cfg, self._native_object('robot', cfg))
            pending = {}
            for declaration in command.actors:
                if isinstance(command, ReplaceScene) and declaration.name not in self._actors:
                    raise ValueError(f"Cannot replace absent actor {declaration.name!r}")
                if declaration.name in pending or any(name == declaration.name and
                        (kind != 'actor' or not isinstance(command, ReplaceScene)) for kind, name in self._objects):
                    raise ValueError(f"Duplicate actor {declaration.name!r}")
                pose = declaration.pose
                scale = torch.tensor(declaration.options.get("scale", (1., 1., 1.))).expand(self.num_envs, -1)
                bbox, surface, bounds = actor_geometry(self.resources, declaration.actor_type, declaration.res_path, scale)
                pending[declaration.name] = (declaration, dict(
                    actor_type=declaration.actor_type, paths=tuple(map(str, declaration.res_path)),
                    pose=pose[:], bbox=bbox, scale=scale, surface=surface,
                    surface_bounds=None if bounds is None else bounds * scale[:, None, :2],
                    collision_spec=None,
                    exists=torch.ones(self.num_envs, dtype=torch.bool)))
            for name, pose in actor_poses.items():
                self._actors[name] = replace(self._actors[name], pose=pose)
                self._objects['actor', name] = {**self._objects['actor', name], "pose": pose[:]}
            for name, (declaration, obj) in pending.items():
                self._actors[name] = declaration
                self._objects['actor', name] = obj
            for name, (cfg, obj) in pending_robots.items():
                self._robots[name] = cfg
                self._objects['robot', name] = obj
            self.areas.extend(command.prohibit_areas)
            self._result = {"creation": {"accepted": True, "names": tuple(all_names)}}
        elif isinstance(command, PlaceScene):
            for name, rows in command.visuals.items():
                if ("actor", name) not in self._objects or len(rows) != self.num_envs:
                    raise ValueError(f"Expected a visual for each environment of {name!r}")
            pending = {}
            for kind, name, pose in command.placements:
                if (kind, name) not in self._objects:
                    raise KeyError(name)
                pending[kind, name] = pose[:]
            self.visuals.update(command.visuals)
            for key, pose in pending.items():
                self._objects[key] = {**self._objects[key], "pose": pose}
                if key[0] == 'robot':
                    self.robot_placements[key[1]] = Pose(pose)
                if key[0] == 'robot' and key[1] in self._robots:
                    self._robots[key[1]] = replace(self._robots[key[1]], pose=Pose(pose))
                if key[0] == 'actor' and key[1] in self._actors:
                    self._actors[key[1]] = replace(self._actors[key[1]], pose=Pose(pose))
            self._result = {"placement": {"accepted": True, "names": tuple(name for _, name in pending)}}
        else:
            raise TypeError(f"Unsupported construction interaction: {type(command).__name__}")
        self._changed()
        return self.observation()

    def add_native(self, kind, cfg):
        """Expose explicitly configured primitives/robots before native creation."""
        self._require_mutable()
        if any(name == cfg.name for _, name in self._objects):
            raise ValueError(f"Duplicate scene component {cfg.name!r}")
        self._objects[kind, cfg.name] = self._native_object(kind, cfg)
        self._changed()

    def robot(self, name):
        return self._robots[name]

    def _native_object(self, kind, cfg):
        value = cfg.pose if kind == "robot" or cfg.pose is not None else cfg.initial_pose
        pose = value if isinstance(value, Pose) else Pose(value, device="cpu")
        pose = Pose(pose[:].expand(self.num_envs, -1))
        bounds = torch.zeros(2, 3) if kind == "actor" and cfg.actor_type == "prim" else cfg.metadata.get("layout_bbox")
        if bounds is None and cfg.asset_path is not None:
            resource = self.resources.load(cfg.asset_path, name="layout_" + cfg.name)
            bounds = self.resources.get_bbox(resource, include_root_transform=False)
        if bounds is None:
            size = cfg.native_cfg.spawn.size
            if size is None:
                raise ValueError(f"{cfg.name}: declare layout_bbox for native geometry")
            half = torch.tensor(size) / 2
            bounds = torch.stack((-half, half))
        return dict(actor_type=cfg.actor_type if kind == 'actor' else 'robot',
            paths=(), pose=pose[:], bbox=torch.as_tensor(bounds, dtype=torch.float32).expand(self.num_envs, -1, -1),
            scale=torch.tensor(cfg.scale if kind == 'actor' else (1., 1., 1.)).expand(self.num_envs, -1),
            collision_spec=cfg.metadata.get('layout_collision') if kind == 'robot' else None,
            surface=None, surface_bounds=None, exists=torch.ones(self.num_envs, dtype=torch.bool))

    def metadata(self):
        return {"scene_layout": {"building": True, "revision": self.revision, "seed": self.seed,
            "num_envs": self.num_envs, "assets_root": str(self.resources.assets_root),
            "areas": tuple(self.areas), "objects": {
                f"{kind}/{name}": {"actor_type": obj['actor_type'], "paths": obj['paths'],
                                   "has_surface": obj['surface'] is not None,
                                   "collision_spec": obj['collision_spec']}
                for (kind, name), obj in self._objects.items()}}, **self._result}

    def available_keys(self):
        return tuple(f"{kind}/{name}/{field}" for (kind, name), obj in self._objects.items()
                     for field in ('pose', 'bbox', 'scale', 'exists',
                                   *(('collision_poses',) if obj['collision_spec'] is not None else ()),
                                   *(('surface_pose', 'surface_bounds') if obj['surface'] is not None else ())))

    def read_observation(self, key, *, env_ids=None):
        if key not in self._cache:
            kind, name, field = key.split('/')
            obj = self._objects[kind, name]
            if field == 'collision_poses':
                geometry = self.resources.get_robot_collision_geometry(obj['collision_spec'])
                self._cache[key] = geometry.initial_poses[None].expand(self.num_envs, -1, -1)
            else:
                self._cache[key] = (surface_pose(obj['pose'], obj['surface'], obj['scale'])
                                    if field == 'surface_pose' else obj[field])
        value = self._cache[key]
        return value if env_ids is None else value.index_select(0, torch.tensor(env_ids, device=value.device))

    def observation(self):
        revision = self.revision
        def read(key):
            if revision != self.revision:
                raise RuntimeError("Stale construction observation; acquire the current revision")
            return self.read_observation(key)
        return Observation(providers={"layout/" + key: lambda key=key: read(key)
                                      for key in self.available_keys()},
                           metadata=self.metadata(), batch_size=self.num_envs)


class RuntimeLayoutSource:
    """Read live placement facts at the owning world; never sample a layout."""
    def __init__(self, world, *, areas=()):
        self.world = world
        self.areas = list(areas)
        self._signature = None
        self._objects = {}

    def _refresh(self):
        world = self.world
        actors = tuple(actor for actor in world.actor_manager.values() if actor.cfg.actor_type != 'fluid')
        robots = tuple(world.robot_manager.values())
        signature = tuple((kind, obj.name, id(obj.cfg)) for kind, objects in
                          (('actor', actors), ('robot', robots)) for obj in objects)
        if signature == self._signature:
            return
        objects = {}
        for kind, group in (('actor', actors), ('robot', robots)):
            for obj in group:
                cfg = obj.cfg
                paths = cfg.resource_paths if kind == 'actor' else ()
                if paths:
                    bbox, surface, bounds = actor_geometry(world.layout_manager, cfg.resource_type, paths, cfg.scale)
                else:
                    bounds = cfg.metadata.get('layout_bbox')
                    if bounds is None and cfg.asset_path is not None:
                        resource = world.layout_manager.load(cfg.asset_path, name='layout_' + cfg.name)
                        bounds = world.layout_manager.get_bbox(resource, include_root_transform=False)
                    if bounds is None:
                        size = cfg.native_cfg.spawn.size
                        if size is None:
                            raise ValueError(f"{cfg.name}: declare layout_bbox for native geometry")
                        half = torch.tensor(size) / 2
                        bounds = torch.stack((-half, half))
                    bbox = torch.as_tensor(bounds, dtype=torch.float32).expand(world.cfg.scene.num_envs, -1, -1)
                    surface, bounds = None, None
                objects[kind, obj.name] = (obj, bbox, surface, bounds)
        self._objects, self._signature = objects, signature

    def metadata(self):
        self._refresh()
        world = self.world
        return {"revision": world.revision, "seed": world.cfg.seed,
            "num_envs": world.cfg.scene.num_envs, "assets_root": str(world.layout_manager.assets_root),
            "areas": tuple(self.areas), "background_collision": True, "objects": {
                f"{kind}/{name}": {"actor_type": obj.cfg.resource_type if kind == 'actor' else 'robot',
                    "paths": tuple(map(str, obj.cfg.resource_paths)) if kind == 'actor' else (),
                    "has_surface": surface is not None,
                    "collision_spec": obj.cfg.metadata.get('layout_collision') if kind == 'robot' else None}
                for (kind, name), (obj, _, surface, _) in self._objects.items()}}

    def available_keys(self):
        self._refresh()
        return tuple(f"{kind}/{name}/{field}" for (kind, name), (obj, _, surface, _) in self._objects.items()
                     for field in ('pose', 'bbox', 'scale', 'exists',
                                   *(('collision_poses',) if kind == 'robot' and obj.cfg.metadata.get('layout_collision') is not None else ()),
                                   *(('surface_pose', 'surface_bounds') if surface is not None else ())))

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        """Layout facts are refreshed when read; no batch preparation is needed."""

    def read_observation(self, key, *, env_ids=None):
        self._refresh()
        kind, name, field = key.split('/')
        obj, bbox, local, bounds = self._objects[kind, name]
        count = self.world.cfg.scene.num_envs
        ids = tuple(range(count)) if env_ids is None else tuple(env_ids)
        if field == 'collision_poses':
            geometry = self.world.layout_manager.get_robot_collision_geometry(obj.cfg.metadata['layout_collision'])
            poses = torch.stack([self.world.robot_manager.read_observation(
                f'{name}/link/{link}/pose', env_ids=ids) for link in geometry.links], dim=1)
            root = self.read_observation(f'robot/{name}/pose', env_ids=ids)
            matrices = Pose(poses.reshape(-1, 7)).to_transformation_matrix().reshape(len(ids), -1, 4, 4)
            local = torch.linalg.inv(Pose(root).to_transformation_matrix())[:, None] @ matrices
            return Pose.from_matrix(local.reshape(-1, 4, 4))[:].reshape(len(ids), -1, 7)
        if field == 'pose':
            if kind == 'actor':
                return obj.get_poses(ids, frame='env')[:]
            pose = obj._as_tensor(obj.native.data.root_pose_w)[list(ids)].clone()
            pose[:, :3] -= self.world.scene.env_origins[list(ids)]
            return pose
        if field == 'surface_pose':
            return obj.get_surface_poses(ids)[:]
        if field == 'surface_bounds':
            value = bounds * torch.tensor(obj.cfg.scale)[:2]
            return value.index_select(0, torch.tensor(ids, device=value.device))
        if field == 'bbox':
            return bbox.index_select(0, torch.tensor(ids, device=bbox.device))
        if field == 'scale':
            return torch.tensor(obj.cfg.scale if kind == 'actor' else (1., 1., 1.), dtype=torch.float32).expand(len(ids), -1)
        if field == 'exists':
            present = set(obj.present_env_ids) if kind == 'actor' else set(range(count))
            return torch.tensor([env in present for env in ids], dtype=torch.bool)
        raise KeyError(key)
