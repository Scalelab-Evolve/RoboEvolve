"""AutoBio tube placement tolerances in the frame of the target rack."""
from types import SimpleNamespace

import torch

from task.autobio.autobio_transfer_tube import AutobioTransferTubeTask


def test_tube_must_enter_one_bore_and_be_released():
    task = AutobioTransferTubeTask.__new__(AutobioTransferTubeTask)
    task.agilex = True
    task.rack_top = 0.06
    task.left_source = torch.tensor([False, True, False, False, False, False, True, False, False, False])
    count = len(task.left_source)
    rack = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]).repeat(count, 1)
    wells = rack[:, None].repeat(1, 2, 1)
    wells[:, 1, 0] = 0.04
    tube = wells[:, 1].clone()
    tube[0, 0] += 0.0012  # Just inside the bore.
    tube[1, 2] += 0.0019
    tube[2, 0] += 0.0013  # Just outside the bore.
    tube[3, 2] += 0.0021
    # Tip centered and tilt below two degrees, but the axis misses the opening at deck height.
    tube[5, 0] = torch.nan
    # For the final two tubes, the tip and deck offsets both fit. Only tilt differs.
    tube[8:, 0] -= 0.0011
    for i, degrees in ((4, 1.5), (8, 1.9), (9, 2.1)):
        half = torch.deg2rad(torch.tensor(degrees)) / 2
        tube[i, 4], tube[i, 6] = half.sin(), half.cos()

    joints = torch.ones(count, 4)
    joints[6, 0] = joints[7, 2] = 0.5  # One finger still holding the tube.
    arms = {arm: dict(gripper_joints=[arm + "1", arm + "2"], gripper_scale=(0., 1.))
            for arm in ("left", "right")}
    robot = dict(joint_names=["left1", "left2", "right1", "right2"], arms=arms)
    data = {"actor/target_rack/pose": rack, "actor/target_rack/point/functional/env": wells,
            "actor/tube/pose": tube, "robot/robot/qpos": joints}
    obs = SimpleNamespace(env_ids=range(count), metadata={"robots": {"robot": robot}},
                          read=lambda key, **kwargs: data[key])
    assert task._tube_transferred(obs).nonzero().flatten().tolist() == [0, 1, 8]
