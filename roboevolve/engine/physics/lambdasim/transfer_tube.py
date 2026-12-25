"""Resample the ALOHA rack without rebuilding the scene."""

import torch

from roboevolve.utils.pose import Pose


def _normalize_allowed_slots(allowed_source_slots, num_wells: int) -> list[int] | None:
    if allowed_source_slots is None:
        return None
    if not isinstance(allowed_source_slots, (list, tuple)) or not allowed_source_slots:
        raise ValueError("allowed_source_slots must be a non-empty sequence of integers")
    normalized = []
    for slot in allowed_source_slots:
        if isinstance(slot, bool) or not isinstance(slot, int) or not 0 <= slot < num_wells:
            raise ValueError(
                f"allowed_source_slots entries must be integers in [0, {num_wells - 1}], got {slot!r}"
            )
        if slot not in normalized:
            normalized.append(slot)
    return normalized


def reset_transfer_tube(task, world, seed: int, *, allowed_source_slots=None) -> dict:
    """Follow AutobioTransferTubeTask.architecture without rebuilding the world."""
    if not task.agilex or not task.randomize:
        return {}

    info = task.assets["rack"]
    wells = torch.tensor([p["matrix"] for p in info.metadata["points"]["functional"]])
    count = world.num_envs
    rng = torch.Generator().manual_seed(seed)
    pool = _normalize_allowed_slots(allowed_source_slots, len(wells))
    if pool is None:
        slots = torch.randint(len(wells), (count,), generator=rng)
    else:
        pool_t = torch.tensor(pool, dtype=torch.long)
        slots = pool_t[torch.randint(len(pool), (count,), generator=rng)]
    side = 2 * torch.randint(2, (count,), generator=rng) - 1
    jitter = 0.03 * torch.rand(count, 2, generator=rng) - 0.015

    # Apply the offset along the table axes, not the rotated rack's axes.
    view = task.env_builder.scene_layout.observation()
    surface = Pose(view.read("layout/actor/table/surface_pose"))
    robot = Pose(view.read("layout/robot/robot/pose"))
    actors = world.actor_manager
    target = actors.get("target_rack").get_poses(frame="env")[:].to(surface.p)
    width = float(info.bbox[1, 1] - info.bbox[0, 1])
    jitter[:, 0] += side * (1.25 * width)
    source = target.clone()
    source[:, :3] += (surface.R[:, :, :2] @ jitter.to(target).unsqueeze(-1)).squeeze(-1)
    tube = Pose.from_matrix(
        Pose(source).to_transformation_matrix() @ wells[slots].to(source)
    )

    actors.get("source_rack").set_poses(Pose(source), frame="env")
    actors.get("tube").set_poses(tube, frame="env")
    task.source_slot = slots
    task.left_source = (
        ((source[:, :3] - target[:, :3]) * robot.R[:, :, 1]).sum(-1) > 0
    ).cpu()
    task.target_slot = torch.tensor(task.expert_slots)[
        torch.randint(len(task.expert_slots), (count,), generator=rng)
    ]
    world.update_reset_state()
    return {
        "repositioned_actors": ["source_rack", "tube"],
        "source_slots": slots.tolist(),
        "left_source": task.left_source.tolist(),
    }
