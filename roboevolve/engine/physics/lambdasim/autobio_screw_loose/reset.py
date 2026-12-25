"""Re-sample occupied wells without moving the compiled static rack."""
import torch

from roboevolve.utils.pose import Pose


def reset_screw_wells(task, world, seed):
    if not task.randomize or not task.agilex:
        return {}
    # Preserve the rack's original neighboring pair: the task centered this pair
    # in the shared dual-arm workspace when constructing the fixed geometry.
    points = task.assets["rack"].metadata["points"]["functional"]
    wells = torch.tensor([p["matrix"] for p in points], dtype=torch.float32)
    candidates = getattr(task, "_lambdasim_wells", None)
    if candidates is None:
        distances = torch.cdist(task.initial_well.cpu(), wells[:, :2, 3])
        indices = distances.argmin(1)
        if not torch.allclose(wells[indices, :2, 3], task.initial_well.cpu(), atol=1e-6):
            raise ValueError("Initial rack well is not an authored functional point")
        candidates = task._lambdasim_wells = indices.unique()
    rng = torch.Generator().manual_seed(seed)
    choice = torch.rand(world.num_envs, generator=rng).argsort().remainder(len(candidates))
    slots = candidates[choice]
    rack = world.actor_manager.get("rack").get_poses(frame="env")[:].cpu()
    transform = Pose(rack).to_transformation_matrix() @ wells[slots]
    tube = Pose.from_matrix(transform)[:]
    tube[:, 3:] = tube.new_tensor((0., 0., -2**-.5, 2**-.5))
    for name in ("tube", "cap"):
        world.actor_manager.get(name).set_poses(Pose(tube), frame="env")
    task.initial_well = wells[slots, :2, 3].clone()
    world.update_reset_state()
    return {"screw_well_indices": slots.tolist(), "repositioned_actors": ["tube", "cap"]}
