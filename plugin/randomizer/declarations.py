"""Deferred, env-independent asset and pose declarations for EnvBuilder."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import torch

from plugin.randomizer.layout import Layout, PlacementError, convex_hull, polygons_intersect
from .collision import actor_parts, include_parts, transform_parts
from roboevolve.utils.pose import Pose
from roboevolve.interface import ActorDeclaration


@dataclass(frozen=True)
class RandomActor:
    """Choose from a catalog pattern or an explicit asset list, once per env."""
    pattern: str | Sequence[str | Path] | None = None
    candidates: tuple[str | Path, ...] = ()
    replace: bool = True
    group: str | None = None

    def choices(self, resources, actor_type):
        if self.candidates and self.pattern is not None:
            raise ValueError("Pass an asset pattern or candidates, not both")
        source = self.candidates or self.pattern
        if isinstance(source, str):
            return resources.actor_candidates(actor_type, source)
        if source is None or not isinstance(source, Sequence) or not source:
            raise ValueError("RandomActor requires a nonempty pattern or asset list")
        choices = tuple(dict.fromkeys(resources.resolve_actor_path(actor_type, item) for item in source))
        if not choices:
            raise ValueError("RandomActor requires at least one asset")
        return choices


@dataclass(frozen=True)
class RandomPose:
    """Ranges in the support plane frame; z=None rests the bbox on the plane.

    Without a support, coordinates are env-local. Quaternions are xyzw and
    yaw is in radians. A scalar denotes a fixed coordinate.
    """
    x: Any = 0.0
    y: Any = 0.0
    z: Any = None
    quaternion: tuple[float, ...] = (0., 0., 0., 1.)
    yaw: tuple[float, float] = (0., 0.)
    on: str | None = None
    clearance: float = 0.0
    z_offset: float = 0.0
    collision_z_min: float = 0.0
    collision_z_max: float | None = None
    # If the footprint touches this XY box, separate along +Y before checking.
    separate_y: Any = None
    separation_gap: float = 0.0
    # Keep XY in the support frame and rest the object on this flat fixture.
    riser: str | None = None

    independent_sampling = False

    def position_range(self, bounds, bboxes):
        x, y = interval(self.x), interval(self.y)
        return ((x[0], y[0]), (x[1], y[1]))


def episode_generators(task_id, episode_ids, count):
    """Keep placement retries independent of asset choices and neighbouring rows."""
    from .slots import episode_ids_for_world, episode_rng

    if (task_id is None) != (episode_ids is None):
        raise ValueError("task_id and episode_ids must be supplied together")
    if episode_ids is None:
        return None, None
    ids = episode_ids_for_world(None, count, assigned=episode_ids)
    streams = [episode_rng(task_id, eid) for eid in ids]
    return streams, [torch.Generator().manual_seed(stream.getrandbits(63)) for stream in streams]


@dataclass(frozen=True)
class RandomClothPose:
    """Per-env cloth placement in a precomposed table/robot plane.

    The regular RandomPose declaration cannot express the model-specific center
    correction and custom placement frame used by tabletop cloth tasks. Keeping
    those inputs declarative lets persistent worlds resample the cloth without
    rebuilding the solver or renderer.
    """

    x: Any
    y: Any
    yaw: Any
    height: float
    plane: Any
    center_offsets: Any

    def sample(self, num_envs, seed, *, env_ids=None, task_id=None, episode_ids=None):
        """Index geometry by World row and random draws by the selected episode IDs."""
        from roboevolve.utils.pose import math_utils

        low, high = (torch.tensor(end, dtype=torch.float32) for end in
                     zip(interval(self.x), interval(self.y), interval(self.yaw)))
        rows = list(range(num_envs) if env_ids is None else env_ids)
        _, generators = episode_generators(task_id, episode_ids, len(rows))
        if generators is None:
            gen = torch.Generator().manual_seed(1234 if seed is None else int(seed))
            draws = torch.rand((num_envs, 3), generator=gen, dtype=torch.float32)[rows]
        else:
            draws = torch.stack([torch.rand(3, generator=gen, dtype=torch.float32) for gen in generators])
        values = low + draws * (high - low)
        zeros = torch.zeros_like(values[:, 2])
        quaternion = math_utils.quat_from_euler_xyz(zeros, zeros, values[:, 2])
        local = Pose(torch.cat((values[:, :2], torch.full_like(values[:, :1], float(self.height)), quaternion), dim=-1))
        centers = torch.as_tensor(self.center_offsets, dtype=local.p.dtype, device=local.p.device).reshape(-1, 3)
        if centers.shape[0] != num_envs:
            raise ValueError("RandomClothPose requires one center offset per environment")
        local.p -= torch.einsum("nij,nj->ni", local.R, centers[rows])
        plane = self.plane if isinstance(self.plane, Pose) else Pose(self.plane, device="cpu")
        values = plane[:].to(local.p)
        if values.shape[0] not in (1, num_envs):
            raise ValueError("RandomClothPose plane requires one pose or one pose per environment")
        return Pose.from_matrix(Pose(values.expand(num_envs, 7)[rows], device=local.p.device).to_transformation_matrix()
                                @ local.to_transformation_matrix())


@dataclass(frozen=True)
class SurfaceRelativePose:
    """Initial native-primitive pose relative to an already resolved support."""
    pose: tuple[float, ...]
    on: str

    def resolve(self, entries, poses):
        surfaces = [entry.metadata.get("surface") for entry in entries[self.on]]
        if any(surface is None for surface in surfaces):
            raise ValueError(f"Support {self.on!r} has no surface metadata")
        plane = poses[self.on].to_transformation_matrix() @ Pose(
            [surface["pose"] for surface in surfaces], device="cpu").to_transformation_matrix()
        return Pose.from_matrix(plane @ Pose(self.pose, device="cpu").to_transformation_matrix())


def interval(value):
    if isinstance(value, (float, int)):
        return float(value), float(value)
    if len(value) != 2:
        raise ValueError("A random range must contain (low, high).")
    return tuple(float(v) for v in value)


class SceneLayout:
    """Resolve all resource choices and support layouts before USD creation."""
    def __init__(self):
        self.actors: list[ActorDeclaration] = []
        self.areas: list[tuple[str, Any, str | None]] = []

    def resolve(self, resources, *, num_envs, seed=None, supports=None, occupied=(), check_fixed=False,
                resources_by_actor=None, background_collision=None, task_id=None, episode_ids=None, env_ids=None, retry_pair=None):
        streams, pose_generators = episode_generators(task_id, episode_ids, num_envs)
        if streams is not None:
            seed = 0  # No draws from the legacy batch generator in keyed layouts.
        occupied = list(occupied)
        rng = torch.Generator(device="cpu")
        rng.seed() if seed is None else rng.manual_seed(int(seed))
        asset_rng = torch.Generator(device="cpu")
        asset_rng.seed() if seed is None else asset_rng.manual_seed((int(seed) + 1) % (2**63))
        entries, poses, requests = {}, {}, {}
        sampled_groups = {}
        scales_by_name = {geometry[0]: geometry[3] for geometry in occupied}
        for name, (batch, pose) in (supports or {}).items():
            entries[name], poses[name] = batch, pose
        for actor in self.actors:
            if resources_by_actor is not None and actor.name in resources_by_actor:
                entries[actor.name] = resources_by_actor[actor.name]
            else:
                if isinstance(actor.res_path, RandomActor):
                    candidates = actor.res_path.choices(resources, actor.actor_type)
                    if not actor.res_path.replace and num_envs > len(candidates):
                        raise ValueError("Not enough distinct actor candidates for the selected envs")
                    signature = (tuple(candidates), actor.res_path.replace)
                    previous = sampled_groups.get(actor.res_path.group)
                    if previous is not None:
                        if previous[0] != signature:
                            raise ValueError(f'Asset group {actor.res_path.group!r} has inconsistent candidate sets')
                        paths = previous[1]
                    else:
                        if streams is not None:
                            indices = [stream.randrange(len(candidates)) for stream in streams]
                            if not actor.res_path.replace and len(set(indices)) != num_envs:
                                raise ValueError("Independent episode choices conflict with replace=False")
                        elif actor.res_path.replace:
                            indices = torch.randint(len(candidates), (num_envs,), generator=asset_rng).tolist()
                        else:
                            indices = torch.randperm(len(candidates), generator=asset_rng)[:num_envs].tolist()
                        paths = tuple(candidates[i] for i in indices)
                        if actor.res_path.group is not None:
                            sampled_groups[actor.res_path.group] = (signature, paths)
                elif isinstance(actor.res_path, (tuple, list)):
                    if len(actor.res_path) != num_envs:
                        raise ValueError("Explicit actor resources require one path per env")
                    paths = tuple(actor.res_path)
                else:
                    paths = (actor.res_path,) * num_envs
                entries[actor.name] = tuple(resources.load_actor(actor.actor_type, path) for path in paths)
            physics = {entry.metadata.get("physics", "rigid") for entry in entries[actor.name]}
            if len(physics) != 1:
                raise ValueError(f"Actor {actor.name!r} variants must share a physics kind.")
            scales = {tuple(actor.options.get("scale", entry.metadata.get("scale", (1.,1.,1.))))
                      for entry in entries[actor.name]}
            if len(scales) != 1:
                raise ValueError("Actor variants must share scale; bake per-model scale into object.usd.")
            scales_by_name[actor.name] = scales.pop()
            request = actor.pose
            if request is None:
                request = [entry.metadata.get("pose", (0., 0., 0., 0., 0., 0., 1.)) for entry in entries[actor.name]]
            if isinstance(request, dict):
                request = RandomPose(**request)
            if isinstance(request, RandomPose):
                requests[actor.name] = request
            else:
                pose = (request if isinstance(request, Pose) else Pose(request, device="cpu"))[:]
                if pose.shape not in ((1, 7), (num_envs, 7)):
                    raise ValueError("Poses must describe one pose or one explicit row per env")
                if check_fixed:
                    requests[actor.name] = Pose(pose.expand(num_envs, -1))
                else:
                    poses[actor.name] = Pose(pose.expand(num_envs, -1).clone())

        exclusions = {actor.name: tuple(actor.options.get("collision_exclusions", ()))
                      for actor in self.actors}
        risers = {pose.riser for pose in requests.values() if isinstance(pose, RandomPose) and pose.riser is not None}
        pending = dict(requests)
        while pending:
            def plane_key(name, request):
                plane = ((request.on, request.collision_z_min, request.collision_z_max)
                         if isinstance(request, RandomPose) else (None, 0., None))
                independent = isinstance(request, RandomPose) and request.independent_sampling
                return (*plane, exclusions[name], name if independent else None)
            supports = tuple(dict.fromkeys(plane_key(name, request) for name, request in pending.items()))
            ready = [key for key in supports if key[0] is None or (key[0] in poses and key[0] not in pending)]
            if not ready:
                raise ValueError(f"Missing or cyclic placement supports: {supports!r}")
            for support, z_min, z_max, collision_exclusions, independent_asset in ready:
                if support is None:
                    plane = Pose(Pose.identity(device="cpu")[:].expand(num_envs, -1).clone())
                    bounds = ((-1e6, -1e6), (1e6, 1e6))
                else:
                    support_entries = entries[support]
                    surfaces = [entry.metadata.get("surface") for entry in support_entries]
                    if any(value is None for value in surfaces):
                        raise ValueError(f"Support {support!r} has no surface metadata.")
                    local = Pose([value["pose"] for value in surfaces], device="cpu")
                    local.p = local.p * torch.as_tensor(scales_by_name.get(support, (1., 1., 1.)))
                    plane = Pose.from_matrix(poses[support].to_transformation_matrix() @ local.to_transformation_matrix())
                    bounds = [value["bounds"] for value in surfaces]
                layout_rng = torch.Generator() if independent_asset is not None else rng
                layout = Layout(plane_poses=plane, bounds=bounds, generator=layout_rng, z_min=z_min, z_max=z_max,
                                row_generators=pose_generators)
                if background_collision is not None:
                    layout.set_background_collision(background_collision)
                if support is not None:
                    for env, surface_metadata in enumerate(surfaces):
                        for area in surface_metadata.get("prohibit_areas", ()):
                            layout.add_prohibit_area(f"{env}:{area['name']}", area["polygon"], env_ids=(env,))
                for name, polygon, area_support in self.areas:
                    if area_support == support:
                        layout.add_prohibit_area(name, polygon)
                riser_tops = {}
                for geometry in occupied:
                    occupied_name, bbox, live_pose, scale = geometry[:4]
                    present_rows = geometry[4] if len(geometry) >= 5 else range(num_envs)
                    if occupied_name == support or occupied_name in collision_exclusions:
                        continue
                    indices = torch.tensor([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
                    corners = bbox[..., indices, torch.arange(3)] * torch.tensor(scale)
                    relative = torch.linalg.inv(plane.to_transformation_matrix()) @ live_pose.to_transformation_matrix()
                    transformed = torch.einsum("nij,nkj->nki", relative[:, :3, :3], corners) + relative[:, None, :3, 3]
                    if occupied_name in risers and len(present_rows) == num_envs:
                        riser_tops[occupied_name] = transformed[:, :, 2].amax(dim=1)
                    parts = (transform_parts(geometry[5], Pose.from_matrix(relative), scale)
                             if len(geometry) > 5 else (None,)*num_envs)
                    for env in present_rows:
                        layout.add_occupied(env, convex_hull(transformed[env, :, :2]),
                            (float(transformed[env, :, 2].min()), float(transformed[env, :, 2].max())),
                            collision_parts=parts[env])
                names = [name for name, request in pending.items()
                         if plane_key(name, request) == (support, z_min, z_max, collision_exclusions, independent_asset)]
                for name in names:
                    request = pending[name]
                    bboxes = resources.get_bboxes(entry.resource for entry in entries[name])
                    parts = actor_parts(resources, entries[name])
                    bboxes = include_parts(bboxes, parts)
                    if isinstance(request, Pose):
                        layout.add_asset(name, bboxes, scale=scales_by_name[name], fixed_poses=request[:], collision_parts=parts)
                        continue
                    z_offset = request.z_offset
                    if request.riser is not None:
                        if support is None or request.z is not None or request.riser not in riser_tops:
                            raise ValueError(f"{name}: a riser needs a support plane and a fixture present in every selected env")
                        z_offset = riser_tops[request.riser] + z_offset
                    layout.add_asset(name, bboxes, scale=scales_by_name[name], base_rotation=request.quaternion,
                                     yaw_range=request.yaw, clearance=request.clearance,
                                     position_range=request.position_range(bounds, bboxes),
                                     z_range=None if request.z is None else interval(request.z),
                                     z_offset=z_offset, separate_y=request.separate_y,
                                     separation_gap=request.separation_gap, collision_parts=parts)
                if independent_asset is None or pose_generators is not None:
                    poses.update(layout.randomize(retry_pair=retry_pair, world_env_ids=env_ids).poses)
                else:
                    # Preserve each world row's draws even when a neighbour retries or is absent.
                    ids = range(num_envs) if env_ids is None else env_ids
                    rows = []
                    for row, env_id in enumerate(ids):
                        row_seed = (rng.initial_seed() + int(env_id)) % (2**63)
                        sample = layout.randomize((row,), seed=row_seed)
                        rows.append(sample.poses[independent_asset][:])
                    poses[independent_asset] = Pose(torch.cat(rows))
                for name in names:
                    pending.pop(name)
                    bbox = resources.get_bboxes(entry.resource for entry in entries[name])
                    parts = actor_parts(resources, entries[name])
                    occupied.append((name, include_parts(bbox, parts), poses[name], scales_by_name[name],
                                     tuple(range(num_envs)), parts))
        # Absolute env poses have no `on` declaration. They must still respect
        # forbidden regions on live supports, including supports moved in this batch.
        for name, request in requests.items():
            if isinstance(request, Pose) or request.on is None:
                self._check_support_areas(name, entries, poses, scales_by_name[name], resources)
        return entries, poses

    def _check_support_areas(self, name, entries, poses, scale, resources):
        bbox = resources.get_bboxes(entry.resource for entry in entries[name])
        indices = torch.tensor([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
        corners = bbox[..., indices, torch.arange(3)] * torch.tensor(scale)
        failed = set()
        for support, batch in entries.items():
            if support == name or support not in poses:
                continue
            for env, entry in enumerate(batch):
                surface = entry.metadata.get("surface")
                if surface is None:
                    continue
                polygons = [area["polygon"] for area in surface.get("prohibit_areas", ())]
                polygons.extend(polygon for _, polygon, on in self.areas if on == support)
                if not polygons:
                    continue
                local = Pose(surface["pose"], device="cpu")
                plane = poses[support].to_transformation_matrix()[env] @ local.to_transformation_matrix()[0]
                relative = torch.linalg.inv(plane) @ poses[name].to_transformation_matrix()[env]
                points = corners[env] @ relative[:3, :3].T + relative[:3, 3]
                footprint = convex_hull(points[:, :2])
                if any(polygons_intersect(footprint, torch.as_tensor(polygon, dtype=footprint.dtype))
                       for polygon in polygons):
                    failed.add(env)
        if failed:
            raise PlacementError(name, tuple(sorted(failed)), 1)


def actor_parameters(res_path, pose, *, random_actor=None, random_pose=None):
    """Normalize independent asset and placement options at a public boundary."""
    if isinstance(random_actor, bool) or isinstance(random_pose, bool):
        raise TypeError('Use an explicit RandomActor/RandomPose declaration, not a boolean')
    if random_actor is not None:
        if isinstance(res_path, RandomActor):
            raise ValueError("Asset randomization was specified twice")
        res_path = (random_actor if isinstance(random_actor, RandomActor) else
                    RandomActor(random_actor))
    if random_pose is not None:
        if isinstance(pose, RandomPose):
            raise ValueError("Pose randomization was specified twice")
        if isinstance(random_pose, RandomPose):
            pose = random_pose
        elif isinstance(random_pose, dict):
            pose = RandomPose(**random_pose)
        else:
            raise TypeError("random_pose must be a RandomPose or ranges mapping")
    if isinstance(pose, dict):
        pose = RandomPose(**pose)
    return res_path, pose
