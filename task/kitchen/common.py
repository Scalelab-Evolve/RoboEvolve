"""Fixed ArtVIP kitchen tasks; the USD assembly is declared before cloning."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import torch

from plugin.check import Check
from plugin.check.check import _select_observation
from plugin.perception import gripper_opening
from plugin.randomizer import Layout
from roboevolve.utils.pose import Pose

ASSETS = Path(__file__).resolve().parents[2] / "assets/objects"
DEFAULT_LIQUID_SOLVER = "warp_pbf"
COOKWARE_BURNER_TOLERANCE = 0.045
COOKWARE_HEIGHT_TOLERANCE = 0.012
COOKWARE_TILT_TOLERANCE = 0.15
MAX_STABILITY_UPDATES = 20
COOKWARE_SETTLE_STEPS = 20
MAX_REST_SPEED = 0.04
MAX_REST_ANGULAR_SPEED = 0.5
BURNER_SURFACE = "room/Scene/model_LargeCabinet/body/E_body_146/E_Gasstoves_30/P_3159d4d9fa960d67"
BOARD_SURFACE = "chopping_board/Board/E_Component96_1/P_4b58f0312118b0fb"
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


def hands_clear(obs, centers):
    """Check both ALOHA tool centers, independent of which arm did the work."""
    clear = centers.new_ones(len(centers), dtype=torch.bool)
    for arm in ("fl", "fr"):
        wrist = optional_field(obs, f"robot/robot/link/{arm}_link6/pose")
        if wrist is not None:
            frame = Pose(wrist)
            tcp = frame.p + 0.146 * frame.R[:, :, 0]
            clear &= (tcp - centers).norm(dim=-1) > 0.12
    return clear


def supported(obs, sensor):
    """The filter on this sensor selects only the intended support surface."""
    points = obs.read(f"sensor/{sensor}/contact_pos_w")
    return points.isfinite().all(-1).flatten(1).any(-1)


def touching_fingers(obs, name):
    points = optional_field(obs, f"sensor/{name}_fingers/contact_pos_w")
    if points is None:
        return obs.read(f"actor/{name}/pose").new_zeros(len(obs.env_ids), dtype=torch.bool)
    return points.isfinite().all(-1).flatten(1).any(-1)


def hold_steps(seconds, dt, stride):
    """Convert a duration to physics steps, capped at 20 observation updates."""
    return min(math.ceil(seconds / dt), MAX_STABILITY_UPDATES * stride)


def stable_poses(obs, poses, valid, history, *, steps=20, dt=1 / 60, distance=0.002,
                 alignment=0.9998, updates=False, rolling=False):
    """Check consecutive poses [env, body, xyz+xyzw], including finite-difference speeds."""
    clock = obs.metadata
    step = int(clock.get("physics_step", clock.get("revision", 0)))
    stride = max(1, round(clock.get("control_dt", dt) / dt)) if "physics_step" in clock else 1
    window = min(MAX_STABILITY_UPDATES, steps if updates else math.ceil(steps / stride))
    result = []
    for i, env in enumerate(obs.env_ids):
        key = clock["world_id"], env
        pose = poses[i]
        if not valid[i] or not pose.isfinite().all() or (pose[:, 3:].norm(dim=-1) - 1).abs().amax() > 0.001:
            history.pop(key, None)
            result.append(False)
            continue
        initial = pose[None] if rolling else pose
        start, last, count, anchor, previous = history.get(key, (step, step, 0, initial, pose))
        delta = step - last
        elapsed = max(1, delta) * dt
        moved = (pose[:, :3] - anchor[..., :3]).norm(dim=-1).amax() > distance
        rotated = (pose[:, 3:] * anchor[..., 3:]).sum(-1).abs().amin() < alignment
        fast = (pose[:, :3] - previous[:, :3]).norm(dim=-1).amax() > MAX_REST_SPEED * elapsed
        spinning = (pose[:, 3:] * previous[:, 3:]).sum(-1).abs().amin() < math.cos(MAX_REST_ANGULAR_SPEED * elapsed / 2)
        if delta not in (0, stride) or moved or rotated or fast or spinning:
            start, count, anchor = step, 0, initial
        elif delta:
            count = min(count + 1, MAX_STABILITY_UPDATES)
            if rolling:
                # Compare each new pose with every sample in the hold interval.
                # An older pose must not reset an already settled window.
                anchor = torch.cat((anchor, initial))[-window:]
        history[key] = start, step, count, anchor.clone(), pose.clone()
        result.append(count >= MAX_STABILITY_UPDATES or (count if updates else step - start) >= steps)
    return result


def contacts_on_opposite_pot_handles(obs, name, pose, *, radius, x_limit, y_limit, z_limits):
    """Require at least one pad per hand on opposite, exposed handles."""
    sensor = f"sensor/{name}_fingers"
    points = optional_field(obs, f"{sensor}/contact_pos_w")
    if points is None or not points.isfinite().all(-1).any():
        return pose.new_zeros(len(pose), dtype=torch.bool)
    points = points.reshape(len(pose), 4, 3)
    origin = obs.read(f"{sensor}/pos_w").reshape(len(pose), 1, 3)
    local = (points - origin) @ Pose(pose).R
    x, y, z = local.unbind(-1)
    on_handle = (
        (local[..., :2].norm(dim=-1) > radius)
        & (x.abs() < x_limit)
        & (y.abs() < y_limit)
        & (z > z_limits[0])
        & (z < z_limits[1])
    )
    positive = (on_handle & (y > 0)).reshape(-1, 2, 2).any(dim=-1)
    negative = (on_handle & (y < 0)).reshape(-1, 2, 2).any(dim=-1)
    return (positive[:, 0] & negative[:, 1]) | (negative[:, 0] & positive[:, 1])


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


ISLAND_SURFACE = "room/Scene/model_cupboard/E_body_2/P_30656fbe40f796c9"
TABLE_BOUNDS = ((-2.6304, 1.4345), (-0.4262, 2.2345))
RESTING_ORIENTATION = {"pepper": "upright with the lid up", "spice_packet": "flat", "trash_roll": "on its side"}


def countertop_placement(task, obs, names, *, pad_sensors=False):
    """Check the target's full footprint and support in the authored object frame."""
    poses = torch.stack([obs.read(f"actor/{name}/pose")[i] for i, name in enumerate(names)])
    rotations = Pose(poses).R
    half = poses.new_tensor([task.sizes[name] for name in names]) / 2
    extent = (rotations.abs() @ half[..., None]).squeeze(-1)
    lo, hi = poses.new_tensor(TABLE_BOUNDS)
    valid = ((poses[:, :2] - extent[:, :2] > lo) & (poses[:, :2] + extent[:, :2] < hi)).all(-1)
    valid &= hands_clear(obs, poses[:, :3])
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
        valid[i] &= (poses[i, 2] - height - task.table_height).abs() < 0.004
        if valid[i]:
            valid[i] &= supported(obs, f"{name}_island")[i]
            if pad_sensors:
                valid[i] &= ~touching_fingers(obs, name)[i]
    return poses, valid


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
