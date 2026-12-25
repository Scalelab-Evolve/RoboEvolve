"""Batch layout and random placement on fixed planes.

The layout layer computes poses only.  It does not create USD prims, mutate a
stage, or own Actor/Robot state.  Geometry is evaluated in the local XY frame
of each plane and returned as world-frame :class:`~roboevolve.utils.pose.Pose`
objects.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch
from isaaclab.utils import math as math_utils

from roboevolve.utils.indexing import select_env_ids
from roboevolve.utils.pose import Pose
from .collision import parts_intersect, prism


def _tensor(value: Any, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # ``torch.as_tensor`` preserves a Tensor's device when no target is
    # requested; passing both explicitly is intentional here because Layout
    # accepts CPU configuration tensors while the plane may live on CUDA.
    result = torch.as_tensor(value, device=device, dtype=dtype)
    return result


def _validate_polygon(polygon: Any, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    result = _tensor(polygon, device=device, dtype=dtype)
    if not torch.isfinite(result).all() or result.ndim != 2 or result.shape[1] != 2 or result.shape[0] < 3:
        raise ValueError("A polygon requires shape (N, 2) with N >= 3.")
    if torch.linalg.vector_norm(result[1:] - result[:-1], dim=-1).eq(0).any():
        raise ValueError("A polygon cannot contain adjacent duplicate points.")
    if torch.linalg.vector_norm(result[0] - result[-1]) == 0:
        raise ValueError("A polygon cannot repeat its first point as the last point.")
    area = torch.sum(result[:, 0] * torch.roll(result[:, 1], -1) - result[:, 1] * torch.roll(result[:, 0], -1))
    if abs(float(area)) <= 1e-8:
        raise ValueError("A polygon must have non-zero area.")
    return result


def _cross(origin: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])


def convex_hull(points: torch.Tensor) -> torch.Tensor:
    """Return the monotonic-chain convex hull of ``(N, 2)`` points.

    Layout is a low-frequency operation, so this small dependency-free
    implementation deliberately keeps the polygon result on the input device
    while using Python only for sorting the at-most-eight bbox corners.
    """

    unique = sorted({(float(x), float(y)) for x, y in points.detach().cpu().tolist()})
    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], point) <= 1e-10:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], point) <= 1e-10:
            upper.pop()
        upper.append(point)
    result = lower[:-1] + upper[:-1]
    return torch.as_tensor(result, device=points.device, dtype=points.dtype)


def _inflate_polygon(polygon: torch.Tensor, margin: float) -> torch.Tensor:
    if margin <= 0:
        return polygon
    # The hull is counter-clockwise.  Offset every edge along its outward
    # (right-hand) normal and intersect adjacent offset lines.  Moving a
    # vertex radially is insufficient for a square: it would leave the edge
    # only ``margin / sqrt(2)`` away and could violate clearance.
    previous = torch.roll(polygon, shifts=1, dims=0)
    following = torch.roll(polygon, shifts=-1, dims=0)
    edge_previous = polygon - previous
    edge_following = following - polygon
    normal_previous = torch.stack((edge_previous[:, 1], -edge_previous[:, 0]), dim=-1)
    normal_following = torch.stack((edge_following[:, 1], -edge_following[:, 0]), dim=-1)
    normal_previous = normal_previous / torch.linalg.vector_norm(normal_previous, dim=-1, keepdim=True).clamp_min(1e-12)
    normal_following = normal_following / torch.linalg.vector_norm(normal_following, dim=-1, keepdim=True).clamp_min(1e-12)
    lines = torch.stack((normal_previous, normal_following), dim=1)
    right_sides = torch.stack(
        (torch.sum(normal_previous * previous, dim=-1) + margin,
         torch.sum(normal_following * polygon, dim=-1) + margin),
        dim=-1,
    )
    return torch.linalg.solve(lines, right_sides.unsqueeze(-1)).squeeze(-1)


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return _cross(a, b, c)


def _on_segment(a: tuple[float, float], b: tuple[float, float], p: tuple[float, float], eps: float = 1e-9) -> bool:
    return (
        abs(_orientation(a, b, p)) <= eps
        and min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def _segments_intersect(a: tuple[float, float], b: tuple[float, float],
                        c: tuple[float, float], d: tuple[float, float]) -> bool:
    ab_c, ab_d = _orientation(a, b, c), _orientation(a, b, d)
    cd_a, cd_b = _orientation(c, d, a), _orientation(c, d, b)
    if ((ab_c > 1e-9 and ab_d < -1e-9) or (ab_c < -1e-9 and ab_d > 1e-9)) and \
            ((cd_a > 1e-9 and cd_b < -1e-9) or (cd_a < -1e-9 and cd_b > 1e-9)):
        return True
    return any((_on_segment(a, b, c), _on_segment(a, b, d), _on_segment(c, d, a), _on_segment(c, d, b)))


def _contains(point: tuple[float, float], polygon: torch.Tensor) -> bool:
    values = [(float(x), float(y)) for x, y in polygon.detach().cpu().tolist()]
    inside = False
    for index, first in enumerate(values):
        second = values[(index + 1) % len(values)]
        if _on_segment(first, second, point):
            return True
        if (first[1] > point[1]) != (second[1] > point[1]):
            x_at_y = (second[0] - first[0]) * (point[1] - first[1]) / (second[1] - first[1]) + first[0]
            if point[0] < x_at_y:
                inside = not inside
    return inside


def polygons_intersect(first: torch.Tensor, second: torch.Tensor) -> bool:
    """Return whether two simple polygons touch or overlap."""

    first_values = [(float(x), float(y)) for x, y in first.detach().cpu().tolist()]
    second_values = [(float(x), float(y)) for x, y in second.detach().cpu().tolist()]
    for index, a in enumerate(first_values):
        b = first_values[(index + 1) % len(first_values)]
        for other, c in enumerate(second_values):
            d = second_values[(other + 1) % len(second_values)]
            if _segments_intersect(a, b, c, d):
                return True
    return _contains(first_values[0], second) or _contains(second_values[0], first)


@dataclass(frozen=True)
class LayoutAsset:
    """One fixed asset slot in a :class:`Layout`."""

    name: str
    bbox: torch.Tensor
    resource: Any = None
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    base_rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    yaw_range: tuple[float, float] = (0.0, 0.0)
    clearance: float = 0.0
    z_offset: float | torch.Tensor = 0.0
    position_range: Any = None
    z_range: Any = None
    fixed_poses: torch.Tensor | None = None
    separate_y: Any = None
    separation_gap: float = 0.0
    collision_parts: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "bbox", _tensor(self.bbox, device="cpu"))
        object.__setattr__(self, "scale", tuple(float(value) for value in self.scale))
        rotation = _tensor(self.base_rotation, device="cpu")
        object.__setattr__(self, "base_rotation", tuple((rotation / torch.linalg.vector_norm(rotation)).tolist()))
        for name in ("position_range", "z_range"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _tensor(value))
        if self.fixed_poses is not None:
            object.__setattr__(self, "fixed_poses", Pose(_tensor(self.fixed_poses, device="cpu"))[:])


@dataclass(frozen=True)
class ProhibitArea:
    name: str
    polygon: torch.Tensor
    env_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class LayoutResult:
    env_ids: tuple[int, ...]
    poses: Mapping[str, Pose]
    footprints: Mapping[str, tuple[torch.Tensor, ...]]
    attempts: Mapping[str, tuple[int, ...]]


class PlacementError(RuntimeError):
    def __init__(self, asset_name: str, env_ids: tuple[int, ...], attempts: int, *, detail: str = "") -> None:
        self.asset_name = asset_name
        self.env_ids = env_ids
        self.attempts = attempts
        # Only initialized native results are exposed, keyed by local Layout row.
        self.accepted = {}
        super().__init__(
            f"Unable to place asset {asset_name!r} in envs {env_ids!r} after {attempts} attempts{detail}."
        )


def pair_retry_draws(seed, env_id):
    """Four more draws of the companion batch, then eight draws of the pair."""
    import random
    rng = random.Random(f'{seed}:{env_id}:paired placement')
    for index in range(12):
        yield index >= 4, rng.getrandbits(63)


class Layout:
    """Batch randomizer for a fixed plane and a fixed asset set."""

    def __init__(self, *, plane_poses: Pose | Any, bounds: Any,
                 z_min: float = 0., z_max: float | None = None,
                 seed: int | None = None, generator: torch.Generator | None = None,
                 row_generators: list[torch.Generator] | None = None,
                 device: str | torch.device | None = None, dtype: torch.dtype = torch.float32) -> None:
        if isinstance(plane_poses, Pose):
            poses = plane_poses.clone()
        else:
            pose_device = device or "cpu"
            poses = Pose(torch.as_tensor(plane_poses, device=pose_device, dtype=dtype))
        self.z_min, self.z_max = float(z_min), z_max
        self._background_boxes = {}
        self._plane_poses = poses
        self._device = poses.p.device
        self._dtype = poses.p.dtype if poses.p.is_floating_point() else dtype
        bounds = _tensor(bounds, device=self._device, dtype=self._dtype)
        self._bounds = bounds
        if generator is None:
            generator = torch.Generator(device=self._device)
            if seed is None:
                # ``torch.seed()`` reseeds the process-global generator.  A
                # Layout owns its RNG and must not perturb unrelated callers.
                generator.seed()
            else:
                generator.manual_seed(int(seed))
        else:
            if seed is not None:
                generator.manual_seed(int(seed))
        self._generator = generator
        self._row_generators = row_generators
        if row_generators is not None and len(row_generators) != self.num_envs:
            raise ValueError("Expected one pose generator per environment")
        self._assets: dict[str, LayoutAsset] = {}
        self._occupied = {}
        self._areas: dict[str, ProhibitArea] = {}
        self._last_rejection: str | None = None

    @property
    def num_envs(self) -> int:
        return self._plane_poses.p.shape[0]

    @property
    def plane_poses(self) -> Pose:
        return self._plane_poses.clone()

    @property
    def bounds(self) -> torch.Tensor:
        return self._bounds.clone()

    @property
    def assets(self) -> tuple[LayoutAsset, ...]:
        return tuple(self._assets.values())

    @property
    def prohibit_areas(self) -> tuple[ProhibitArea, ...]:
        return tuple(self._areas.values())

    def add_asset(self, name: str, bbox: Any, *, resource: Any = None,
                  scale: Sequence[float] = (1.0, 1.0, 1.0),
                  base_rotation: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
                  yaw_range: Sequence[float] = (0.0, 0.0),
                  clearance: float = 0.0, z_offset: float | torch.Tensor = 0.0,
                  position_range: Any = None, z_range: Any = None,
                  fixed_poses: torch.Tensor | None = None, separate_y: Any = None,
                  separation_gap: float = 0.0, collision_parts=None) -> LayoutAsset:
        if name in self._assets:
            raise ValueError(f"Layout asset already exists: {name!r}.")
        asset = LayoutAsset(name, _tensor(bbox, device="cpu"), resource,
                            tuple(scale), tuple(base_rotation), tuple(yaw_range), clearance, z_offset,
                            position_range, z_range, fixed_poses, separate_y, separation_gap, collision_parts)
        self._assets[name] = asset
        return asset

    def remove_asset(self, name: str) -> LayoutAsset:
        try:
            return self._assets.pop(name)
        except KeyError as exc:
            raise KeyError(f"Unknown layout asset: {name!r}") from exc

    def add_prohibit_area(self, name: str, polygon: Any, *, env_ids: Iterable[int] | None = None) -> ProhibitArea:
        if name in self._areas:
            raise ValueError(f"Prohibit area already exists: {name!r}.")
        selected = None if env_ids is None else select_env_ids(env_ids, self.num_envs)
        area = ProhibitArea(name, _validate_polygon(polygon, device=self._device, dtype=self._dtype), selected)
        self._areas[name] = area
        return area

    def prohibit_area(self, name: str, polygon: Any, *, env_ids: Iterable[int] | None = None) -> ProhibitArea:
        """Register a forbidden polygon using the concise layout API name."""
        return self.add_prohibit_area(name, polygon, env_ids=env_ids)

    def remove_prohibit_area(self, name: str) -> ProhibitArea:
        try:
            return self._areas.pop(name)
        except KeyError as exc:
            raise KeyError(f"Unknown prohibit area: {name!r}") from exc

    def add_occupied(self, env_id: int, polygon: Any, height: tuple[float, float], *, collision_parts=None):
        polygon = _tensor(polygon, device=self._device, dtype=self._dtype)
        self._occupied.setdefault(env_id, []).append((polygon, height, collision_parts, 0.))

    def set_background_collision(self, cloud):
        """Project solid voxel boxes intersecting the plane's local height slab.

        Keep disconnected cells separate: cabinet shelves above/below the slab
        and the cavity between its side panels do not become one convex hull.
        The cloud and plane poses must be expressed in the same frame.
        """
        boxes = cloud.boxes().to(device=self._device, dtype=self._dtype)
        ids = torch.tensor([(x,y,z) for x in (0,1) for y in (0,1) for z in (0,1)], device=self._device)
        corners = boxes[:, ids, torch.arange(3, device=self._device)]
        for env in range(self.num_envs):
            local = (corners - self._plane_poses.p[env]) @ self._plane_poses.R[env]
            low, high = local.amin(1), local.amax(1)
            selected = high[:,2] > self.z_min + 1e-6
            if self.z_max is not None:
                selected &= low[:,2] < self.z_max - 1e-6
            # Preserve height so overhead cells do not block objects below them.
            # Each rotated voxel keeps its own conservative box.
            self._background_boxes[env] = torch.stack((low[selected], high[selected]), 1)

    def randomize(self, env_ids: Any = None, *, max_attempts: int = 100,
                  seed: int | None = None, retry_pair=None, world_env_ids=None) -> LayoutResult:
        selected = select_env_ids(env_ids, self.num_envs)
        if seed is not None:
            self._generator.manual_seed(int(seed))
        if not self._assets:
            return LayoutResult(selected, MappingProxyType({}), MappingProxyType({}), MappingProxyType({}))

        occupied = {env_id: list(self._occupied.get(env_id, ())) for env_id in selected}
        results = {}
        previous = None
        for asset in self._assets.values():
            try:
                data, hulls, counts = self._place_asset(asset, selected, occupied, max_attempts)
            except PlacementError as error:
                if previous is None or tuple(retry_pair or ()) != (previous.name, asset.name):
                    raise
                data, hulls, counts = self._recover_pair(previous, asset, results[previous.name],
                    selected, occupied, max_attempts, error, world_env_ids)
            results[asset.name] = (data, list(hulls), counts)
            previous = asset
        return LayoutResult(selected, MappingProxyType({n: Pose(v[0]) for n, v in results.items()}),
            MappingProxyType({n: tuple(v[1]) for n, v in results.items()}),
            MappingProxyType({n: tuple(v[2]) for n, v in results.items()}))

    def _recover_pair(self, primary, companion, primary_result, selected, occupied,
                      max_attempts, error, world_env_ids):
        """Reuse original occupied tuples, including SAT parts and both clearances."""
        accepted = dict(error.accepted)
        for row in error.env_ids:
            if self._row_generators is None:
                rng = self._generator
                env = world_env_ids[row] if world_env_ids is not None else row
            else:
                # The episode stream already identifies the row, even after a reorder.
                rng = self._row_generators[row]
                env = 0
            state = rng.get_state()
            try:
                for redraw_primary, retry_seed in pair_retry_draws(rng.initial_seed(), env):
                    rng.manual_seed(retry_seed)
                    # The immediately preceding asset is the last native obstacle on this failed row.
                    obstacles = {row: list(occupied[row][:-1] if redraw_primary else occupied[row])}
                    try:
                        if redraw_primary:
                            partner = self._place_asset(primary, (row,), obstacles, max_attempts)
                        pose, hull, count = self._place_asset(companion, (row,), obstacles, max_attempts)
                    except PlacementError:
                        continue
                    if redraw_primary:
                        i = selected.index(row)
                        primary_result[0][i], primary_result[1][i], primary_result[2][i] = (
                            partner[0][0], partner[1][0], partner[2][0])
                    occupied[row] = obstacles[row]
                    accepted[row] = pose[0], hull[0], count[0]
                    break
                else:
                    raise error
            finally:
                rng.set_state(state)
        return (torch.stack([accepted[i][0] for i in selected]), [accepted[i][1] for i in selected],
                [accepted[i][2] for i in selected])

    def random_pose(self, env_ids: Any = None, *, max_attempts: int = 100,
                    seed: int | None = None) -> LayoutResult:
        """Alias for :meth:`randomize` emphasizing the returned world poses."""
        return self.randomize(env_ids, max_attempts=max_attempts, seed=seed)

    def _place_asset(self, asset: LayoutAsset, selected: tuple[int, ...],
                     occupied: dict[int, list[torch.Tensor]], max_attempts: int):
        if asset.fixed_poses is not None:
            max_attempts = 1  # Retrying an unchanged explicit pose cannot remove a collision.
        count = len(selected)
        pending = list(range(count))
        accepted_pose = torch.empty((count, 7), device=self._device, dtype=self._dtype)
        accepted_hulls: list[torch.Tensor | None] = [None] * count
        accepted_counts = [0] * count
        corners = self._bbox_corners(asset)
        local_base_q = torch.as_tensor(asset.base_rotation, device=self._device, dtype=self._dtype)
        ranges = self._bounds if asset.position_range is None else asset.position_range.to(self._bounds)
        offsets = torch.as_tensor(asset.z_offset, device=self._device, dtype=self._dtype).expand(self.num_envs)

        def draw(*shape):
            if self._row_generators is None:
                return torch.rand((len(pending), *shape), generator=self._generator,
                                  device=self._device, dtype=self._dtype)
            if asset.fixed_poses is not None:
                return torch.zeros((len(pending), *shape), device=self._device, dtype=self._dtype)
            return torch.stack([torch.rand(shape, generator=self._row_generators[selected[row]],
                                           device=self._device, dtype=self._dtype) for row in pending])

        for attempt in range(1, max_attempts + 1):
            if not pending:
                break
            env_tensor = torch.as_tensor([selected[index] for index in pending], device=self._device, dtype=torch.long)
            n = len(pending)
            yaw_low, yaw_high = asset.yaw_range
            yaw = draw()
            yaw = yaw * (yaw_high - yaw_low) + yaw_low
            yaw_q = math_utils.quat_from_euler_xyz(
                torch.zeros_like(yaw), torch.zeros_like(yaw), yaw
            )
            plane_q = self._plane_poses.q[env_tensor]
            q = math_utils.quat_mul(plane_q, math_utils.quat_mul(yaw_q, local_base_q.expand(n, -1)))
            fixed = None if asset.fixed_poses is None else asset.fixed_poses.to(q)[env_tensor]
            if fixed is not None:
                q = fixed[:, 3:]
            rotation = math_utils.matrix_from_quat(q)
            selected_corners = corners.expand(n, -1, -1) if corners.ndim == 2 else corners[env_tensor]
            rotated = torch.einsum("nij,nkj->nki", rotation, selected_corners)
            plane_rotation = self._plane_poses.R[env_tensor]
            axes = plane_rotation.transpose(-1, -2)
            projected = torch.einsum("nij,nkj->nki", axes, rotated)
            normal_projection = projected[..., 2]
            z = offsets[env_tensor] - normal_projection.amin(dim=-1)
            if asset.z_range is not None:
                z_low, z_high = asset.z_range.to(z)
                z = z_low + draw() * (z_high - z_low)
            xy = draw(2)
            selected_ranges = ranges if ranges.ndim == 2 else ranges[env_tensor]
            low, high = selected_ranges[..., 0, :], selected_ranges[..., 1, :]
            xy = low + xy * (high - low)
            if fixed is not None:
                local = torch.einsum("nij,nj->ni", axes, fixed[:, :3] - self._plane_poses.p[env_tensor])
                xy, z = local[:, :2], local[:, 2]
            hulls = [convex_hull(projected[row, :, :2] + xy[row]) for row in range(n)]
            if asset.separate_y is not None:
                low, high = torch.as_tensor(asset.separate_y, device=self._device, dtype=self._dtype)
                obstacle = torch.stack((low, torch.stack((high[0], low[1])), high,
                                        torch.stack((low[0], high[1]))))
                for row, hull in enumerate(hulls):
                    if polygons_intersect(hull, obstacle):
                        shift = high[1] + asset.separation_gap - hull[:, 1].min()
                        xy[row, 1] += shift
                        hull[:, 1] += shift

            origin = self._plane_poses.p[env_tensor]
            basis = plane_rotation
            positions = origin + torch.einsum("nij,nj->ni", basis, torch.cat((xy, z[:, None]), dim=-1))
            candidate_pose = torch.cat((positions, q), dim=-1)
            next_pending: list[int] = []
            for row, slot in enumerate(pending):
                env_id = selected[slot]
                candidate = _inflate_polygon(hulls[row], float(asset.clearance))
                height = (float(z[row] + normal_projection[row].min()),
                          float(z[row] + normal_projection[row].max()))
                parts = None
                if asset.collision_parts is not None and asset.collision_parts[env_id] is not None:
                    relative = axes[row] @ rotation[row]
                    translation = torch.cat((xy[row], z[row:row+1]))
                    scale = candidate_pose.new_tensor(asset.scale)
                    parts = tuple(vertices.to(candidate_pose)*scale @ relative.T + translation
                                  for vertices in asset.collision_parts[env_id])
                valid = self._valid_candidate(candidate, env_id, occupied, height, parts, float(asset.clearance))
                if valid:
                    accepted_pose[slot] = candidate_pose[row]
                    accepted_hulls[slot] = hulls[row]
                    accepted_counts[slot] = attempt
                    occupied[env_id].append((candidate, height, parts, float(asset.clearance)))
                else:
                    next_pending.append(slot)
            pending = next_pending
        if pending:
            failed = tuple(selected[index] for index in pending)
            detail = f" ({self._last_rejection})" if self._last_rejection else ""
            error = PlacementError(asset.name, failed, max_attempts, detail=detail)
            error.accepted = {env: (accepted_pose[i].clone(), accepted_hulls[i], accepted_counts[i])
                              for i, env in enumerate(selected) if accepted_counts[i]}
            raise error
        return accepted_pose, tuple(accepted_hulls), accepted_counts

    def _valid_candidate(self, candidate: torch.Tensor, env_id: int,
                         occupied: Mapping[int, Sequence[Any]], height: tuple[float, float],
                         parts=None, clearance=0.) -> bool:
        bounds = self._bounds if self._bounds.ndim == 2 else self._bounds[env_id]
        xmin, ymin = (float(value) for value in bounds[0])
        xmax, ymax = (float(value) for value in bounds[1])
        values = candidate.detach().cpu()
        if bool((values[:, 0] < xmin).any() or (values[:, 0] > xmax).any() or
                (values[:, 1] < ymin).any() or (values[:, 1] > ymax).any()):
            self._last_rejection = "outside support bounds"
            return False
        boxes = self._background_boxes.get(env_id)
        if boxes is not None and len(boxes):
            lo, hi = candidate.amin(0), candidate.amax(0)
            nearby = boxes[(boxes[:, 0, :2] <= hi).all(1) & (boxes[:, 1, :2] >= lo).all(1)
                           & (boxes[:, 0, 2] < height[1]-1e-6) & (boxes[:, 1, 2] > height[0]+1e-6)]
            for low, high in nearby:
                x0, y0 = low[:2]
                x1, y1 = high[:2]
                polygon = torch.stack((torch.stack((x0,y0)),torch.stack((x1,y0)),
                                       torch.stack((x1,y1)),torch.stack((x0,y1))))
                if polygons_intersect(candidate, polygon):
                    self._last_rejection = "background collision"
                    return False
        for area in self._areas.values():
            if area.env_ids is None or env_id in area.env_ids:
                if polygons_intersect(candidate, area.polygon):
                    self._last_rejection = f"prohibit area {area.name}"
                    return False
        for previous, previous_height, other_parts, other_clearance in occupied[env_id]:
            if (height[0] >= previous_height[1]-1e-6 or height[1] <= previous_height[0]+1e-6
                    or not polygons_intersect(candidate, previous)):
                continue
            if parts is None and other_parts is None:
                return False
            first = (prism(candidate, height),) if parts is None else parts
            second = (prism(previous, previous_height),) if other_parts is None else other_parts
            margin = (clearance if parts is not None else 0.) + (other_clearance if other_parts is not None else 0.)
            if parts_intersect(first, second, margin):
                self._last_rejection = "occupied collision"
                return False
        return True

    def _bbox_corners(self, asset: LayoutAsset) -> torch.Tensor:
        bbox = asset.bbox.to(device=self._device, dtype=self._dtype)
        indices = torch.tensor([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)],
                               device=self._device)
        corners = bbox[..., indices, torch.arange(3, device=self._device)]
        scale = torch.as_tensor(asset.scale, device=self._device, dtype=self._dtype)
        return corners * scale


__all__ = [
    "Layout",
    "LayoutAsset",
    "LayoutResult",
    "PlacementError",
    "ProhibitArea",
    "convex_hull",
    "polygons_intersect",
]
