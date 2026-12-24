"""Fixed ArtVIP kitchen tasks; the USD assembly is declared before cloning."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import ConvexHull

from plugin.check import Check
from plugin.check.check import _select_observation
from plugin.perception import gripper_opening
from plugin.randomizer import Layout
from plugin.tool.check import height_tolerance, stable_pose_window
from roboevolve.utils.pose import Pose

ASSETS = Path(__file__).resolve().parents[2] / "assets/objects"
DEFAULT_LIQUID_SOLVER = "warp_pbf"
COOKWARE_BURNER_TOLERANCE = 0.045
COOKWARE_HEIGHT_TOLERANCE = 0.012
COOKWARE_TILT_TOLERANCE = 0.15
MAX_STABILITY_UPDATES = 20
COOKWARE_SETTLE_STEPS = 20
COUNTER_SURFACE = "room/Scene/model_LargeCabinet/body/E_body_146/E_mesa_32/P_62f4450dde957457"


class KitchenCheck(Check):
    """Keep process milestones, but revalidate completion on each observation."""

    def __init__(self, *, task, dropped=None, blocked=None, **kwargs):
        super().__init__(add_terminals=False, **kwargs)
        self.clear_history = task.clear_history
        self.dropped = dropped
        self.blocked = blocked or {}
        self._dropped_rows = frozenset()

    def finish_step(self, observation, *, world_id=None, env_ids=None):
        selected = self._normalize_env_ids(env_ids, world_id)
        finished = tuple(env for env in selected if self.process_nodes[self.query(env, world_id)].success)
        if finished:
            self._transition_world(world_id, finished, observation)
        return super().finish_step(observation, world_id=world_id, env_ids=selected)

    def evaluate(self, observation=None, **kwargs):
        result = super().evaluate(observation, **kwargs)
        scores = [round(100 * progress, 10) for progress in result.progress]
        process = scores if self.process_check_score is None else result.metadata["process_scores"]
        return replace(result, metadata={**result.metadata, "scores": scores, "process_scores": process})

    def reset(self, env_ids=None, *, world_id=None):
        super().reset(env_ids, world_id=world_id)
        key = self._world_key(world_id)
        selected = self._normalize_env_ids(env_ids, world_id)
        self._dropped_rows -= {(key, env) for env in selected}
        self.clear_history(SimpleNamespace(world_id=world_id or getattr(self, "_obs_world", key), env_ids=selected))

    def unbind_world(self, world_id):
        if world_id in self._world_states:
            self.reset(world_id=world_id)
        super().unbind_world(world_id)
        self._dropped_rows = frozenset(row for row in self._dropped_rows if row[0] != world_id)

    def _transition_world(self, world_id, env_ids, observation, hyperparameters=None):
        key = self._world_key(world_id)
        total = self._world_env_nums[key]
        states = self._world_states[key]
        if world_id is None:
            self._obs_world = observation.metadata.get("world_id", key)
        # Re-enter the actual last earned process node *before* checking drops
        # and blocked conditions. Otherwise a terminal row can freeze at 100.
        predecessors = self._success_predecessors.setdefault(key, {})
        for env in env_ids:
            if env in predecessors:
                states[env] = predecessors.pop(env)
        active = tuple(env for env in env_ids if (key, env) not in self._dropped_rows)
        if active and self.dropped is not None:
            obs = _select_observation(observation, active, total)
            self._dropped_rows |= {
                (key, env) for env, dropped in zip(active, self.dropped(obs), strict=True) if dropped
            }
            active = tuple(env for env in active if (key, env) not in self._dropped_rows)
        grouped = defaultdict(list)
        for env in active:
            if states[env] in self.blocked:
                grouped[states[env]].append(env)
        blocked = set()
        for node, rows in grouped.items():
            obs = _select_observation(observation, tuple(rows), total)
            blocked.update(env for env, invalid in zip(rows, self.blocked[node](obs), strict=True) if invalid)
        active = tuple(env for env in active if env not in blocked)
        if active:
            super()._transition_world(world_id, active, observation, hyperparameters)
        # A1/A5 monitor violations throughout, but the clean bonus belongs
        # only to a currently successful placement.
        if self.step_check is not None:
            for env in env_ids:
                if not self.process_nodes[states[env]].success:
                    self._world_step_scores.get(key, {}).pop(env, None)
        return self._states_world(world_id, env_ids)


def optional_field(obs, key):
    """Read an optional channel from a partial observation or recording."""
    try:
        return obs.read(key)
    except KeyError:
        return None


def finger_pad_points(obs):
    """Three samples per inner ALOHA finger pad in environment coordinates."""
    fingers = Pose(torch.stack([
        obs.read(f"robot/robot/link/{arm}_link{i}/pose")
        for arm in ("fl", "fr") for i in (7, 8)
    ], dim=1))
    # Inner pad faces from the mobile ALOHA collision meshes, mirrored on link8.
    pad = fingers.p.new_tensor([[.040, -.022, 0], [.055, -.025, 0], [.070, -.025, 0]])
    side = fingers.p.new_tensor([1, -1, 1, -1])
    pads = pad.expand(4, -1, -1).clone()
    pads[:, :, 1] *= side[:, None]
    points = fingers.p[:, :, None] + pads @ fingers.R.transpose(-1, -2)
    return points.flatten(1, 2)


def touching_fingers(obs, name):
    points = optional_field(obs, f"sensor/{name}_fingers/contact_pos_w")
    if points is None:
        return obs.read(f"actor/{name}/pose").new_zeros(len(obs.env_ids), dtype=torch.bool)
    return points.isfinite().all(-1).flatten(1).any(-1)


def hold_steps(seconds, control_dt):
    """Number of sampled control intervals needed to cover an explicit duration."""
    return min(math.ceil(seconds / control_dt), MAX_STABILITY_UPDATES)


def stable_poses(obs, poses, valid, history, *, steps=20):
    return stable_pose_window(obs, poses, valid, history, steps=steps)


def cookware_released(obs, name):
    """Both grippers are open and none of their pads touches the cookware."""
    touching = touching_fingers(obs, name)
    left = gripper_opening(obs, "robot", "left")
    right = gripper_opening(obs, "robot", "right")
    return (left > 0.5).all(dim=-1) & (right > 0.5).all(dim=-1) & ~touching


class KitchenLayoutSampler(Layout):
    """Plugin placement plane for the kitchen work surfaces."""

    def __init__(self, seed):
        # Match SceneLayout's env-local plane when no support actor is specified.
        super().__init__(
            plane_poses=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            bounds=((-1e6, -1e6), (1e6, 1e6)),
            seed=seed,
            device="cpu",
        )

    def add_box_on_surface(self, name, size, *, center, half_range, floor, yaw, z_offset=0.0):
        x, y = center
        dx, dy = half_range
        half = torch.as_tensor(size, device="cpu", dtype=torch.float32) / 2
        self.add_asset(
            name,
            torch.stack((-half, half)),
            position_range=((x - dx, y - dy), (x + dx, y + dy)),
            yaw_range=yaw,
            z_offset=floor + z_offset,
        )


def planar(x, y, z, yaw):
    return [x, y, z, 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


def rotate_about(pose, center, yaw):
    """Rotate a settled assembly without changing relative poses."""
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("z", yaw)
    xyz = rotation.apply([pose[0] - center[0], pose[1] - center[1], 0.0])
    quat = rotation * Rotation.from_quat(pose[3:])
    return [center[0] + xyz[0], center[1] + xyz[1], pose[2], *quat.as_quat()]


@dataclass(frozen=True)
class Pot:
    description: str
    bottom: float
    footprint: float
    handles: tuple
    contact: dict
    burner_top: tuple


STOCK = Pot(
    "silver stockpot", 0.057396, 0.130,
    ((0, 0.158, 0.026), (0, -0.158, 0.026)),
    dict(radius=0.1425, x_limit=0.0505, y_limit=0.1682, z_limits=(0.0175, 0.0358)),
    (0.842438, 0.842412),
)

POTS = {
    "silver_stockpot": STOCK,
    "wide_steel_pot": Pot(
        "wide silver pot", 0.00005, 0.088,
        ((0.005, 0.156, 0.086), (-0.003, -0.156, 0.086)),
        dict(radius=0.1146, x_limit=0.044, y_limit=0.158, z_limits=(0.0765, 0.0935)),
        (0.84182, 0.84182),
    ),
    "teal_shallow_pot": Pot(
        "shallow teal pot with two handles", 0.00005, 0.070,
        ((0.0, 0.1055, 0.077), (0.0, -0.1055, 0.077)),
        dict(radius=0.0741, x_limit=0.032, y_limit=0.110, z_limits=(0.0484, 0.0811)),
        (0.83772, 0.83926),
    ),
}


def pot_path(model):
    return str(ASSETS / "rigid/kitchen" / model / "object.usda")


ITEMS = ("pepper", "spice_packet", "trash_roll")
ISLAND = ASSETS / "articulation/kitchen"


TABLE_BOUNDS = ((-2.6304, 1.4345), (-0.4262, 2.2345))
RESTING_ORIENTATION = {"pepper": "upright with the lid up", "spice_packet": "flat", "trash_roll": "on its side"}


def solid_hull_center(hull):
    """Estimate the COM of a uniform solid hull, independent of face winding."""
    origin = hull.points.mean(axis=0)
    faces = hull.points[hull.simplices]
    volumes = np.abs(np.linalg.det(faces - origin))
    center = np.average((faces.sum(axis=1) + origin) / 4, weights=volumes, axis=0)
    return torch.tensor(center, dtype=torch.float32)


def drawer_item_geometry(directory, names, scales=None):
    sizes, centers = {}, {}
    for name in names:
        metadata = json.loads((directory / name / "metadata.json").read_text())
        scale = scales[name] if scales is not None else 1.0
        sizes[name] = tuple(size * scale for size in metadata["size"])
        # The packet and roll use a centered box and cylinder respectively.
        vertices = metadata.get("convex_vertices")
        centers[name] = solid_hull_center(ConvexHull(vertices)) * scale if vertices else torch.zeros(3)
    return sizes, centers


def countertop_placement(task, obs, names):
    """Check footprint, resting pose and separation from all four fingers."""
    poses = torch.stack([obs.read(f"actor/{name}/pose")[i] for i, name in enumerate(names)])
    rotations = Pose(poses).R
    half = poses.new_tensor([task.sizes[name] for name in names]) / 2
    extent = (rotations.abs() @ half[..., None]).squeeze(-1)
    lo, hi = poses.new_tensor(TABLE_BOUNDS)
    valid = ((poses[:, :2] - extent[:, :2] > lo) & (poses[:, :2] + extent[:, :2] < hi)).all(-1)
    for i, name in enumerate(names):
        z = rotations[i, 2]
        height = extent[i, 2]
        if name == "trash_roll":
            # Cylinder axis is local Y. Its bounding box corners are not supports.
            valid[i] &= z[1].abs() < math.sin(math.radians(10))
            height = half[i, 1] * z[1].abs() + (half[i, (0, 2)] * z[[0, 2]]).norm()
        else:
            up = z[2] if name == "pepper" else z[2].abs()
            valid[i] &= up > math.cos(math.radians(10))
        valid[i] &= (poses[i, 2] - height - task.table_height).abs() <= height_tolerance(height, .010) + 1e-7
        contacts = obs.read(f"sensor/{name}_fingers/contact_pos_w")[i]
        valid[i] &= ~contacts.isfinite().all(-1).any()
    offsets = torch.stack([task.centers[name] for name in names]).to(poses)
    poses[:, :3] += (rotations @ offsets[..., None]).squeeze(-1)
    return poses, valid


def stable_countertop_placement(obs, poses, valid, history):
    return stable_pose_window(obs, poses, valid, history, steps=20, distance=0.010, angle_deg=1.0)


def drawers_shut(obs, indices):
    settled = []
    for index in indices:
        key = f"actor/drawer_{index}"
        closed = obs.read(f"{key}/qpos")[:, 0].abs() < 0.012
        velocity = optional_field(obs, f"{key}/qvel")
        if velocity is not None:
            closed &= velocity[:, 0].abs() < 0.02
        settled.append(closed)
    return torch.stack(settled).all(0)


def drawer_geometry():
    return [
        json.loads((ISLAND / f"island_drawer_{i}/metadata.json").read_text())["geometry"] for i in range(3)
    ]


def add_drawer_item(rng, layout, spec, lane, name, size):
    """Keep the complete rotated footprint inside the measured cavity and its own lane."""
    (left, back), (right, front) = spec["interior_xy"]
    x, y, z = spec["origin"]
    width, depth, _ = size
    pitch = (right - left) / 3
    # Choose orientation first. Only use the remaining travel after projecting
    # all four corners, including the long side of the packet and the roll.
    for _ in range(64):
        yaw = rng.uniform(-math.pi / 6, math.pi / 6)
        c, s = math.cos(yaw), abs(math.sin(yaw))
        extent_x = (width * c + depth * s) / 2
        extent_y = (depth * c + width * s) / 2
        if 2 * extent_x + 0.006 < pitch and 2 * extent_y + 0.008 < front - back:
            break
    dx = pitch / 2 - extent_x - 0.003
    dy = (front - back) / 2 - extent_y - 0.004
    if min(dx, dy) < 0:
        raise ValueError(f"{name} does not fit inside drawer lane {lane}")
    center = (x + left + (lane + 0.5) * pitch, y + (front + back) / 2)
    layout.add_box_on_surface(
        name,
        size,
        center=center,
        half_range=(dx, dy),
        floor=z + spec["floor"],
        yaw=(yaw, yaw),
        z_offset=0.001,
    )
