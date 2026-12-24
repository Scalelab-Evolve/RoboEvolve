"""Chassis commands in the mobile ALOHA tasks and existing navigation tasks."""
from types import SimpleNamespace

import torch

from roboevolve.scene.robot.controller import ChassisController


class Robot:
    def __init__(self):
        pose = torch.zeros(2, 7)
        pose[:, -1] = 1
        self.native = SimpleNamespace(
            data=SimpleNamespace(root_link_pose_w=pose, root_link_vel_w=torch.zeros(2, 6)),
            write_root_link_velocity_to_sim_index=self.write,
        )

    def write(self, root_velocity):
        self.native.data.root_link_vel_w.copy_(root_velocity)

    @staticmethod
    def _as_tensor(value):
        return value

    @staticmethod
    def _env_ids(ids, count, device):
        return torch.arange(count, device=device) if ids is None else torch.as_tensor(ids, device=device)

    @staticmethod
    def _mask(mask, shape, device):
        return torch.ones(shape, dtype=torch.bool, device=device) if mask is None else mask


def test_policy_speed_and_idle_frame():
    controller = ChassisController(Robot(), SimpleNamespace(env_origins=torch.zeros(2, 3)), hold_target=False)
    controller.set_twist(torch.tensor([[.2, -.5]]), env_ids=(1,))
    controller.step(1 / 60)
    torch.testing.assert_close(controller.velocity()[:, [0, 5]], torch.tensor([[0., 0.], [.2, -.5]]))
    controller.step(1 / 60)
    assert not controller.velocity().any()


def test_mobile_approach_preserves_final_heading_and_ground_height():
    controller = ChassisController(Robot(), SimpleNamespace(env_origins=torch.zeros(2, 3)), hold_target=False)
    controller.set_target(torch.tensor([.12, .004, .15, 0., 0., 0., 1.]))
    controller.step(.02)
    assert (controller.command[:, 0] > 0).all()
    assert not controller.command[:, 1].any()
    assert not controller.target[:, 2].any()
    controller.step(.02)
    assert not controller.command.any()


def test_persistent_controller_keeps_acceleration_and_target():
    controller = ChassisController(Robot(), SimpleNamespace(env_origins=torch.zeros(2, 3)))
    controller.set_twist(torch.tensor([.2, .5]))
    controller.step(.02)
    torch.testing.assert_close(controller.command[0], torch.tensor([.008, .028]))
    controller.step(.02)
    torch.testing.assert_close(controller.command[0], torch.tensor([.016, .056]))


def test_policy_frame_does_not_finish_a_navigation_target():
    controller = ChassisController(Robot(), SimpleNamespace(env_origins=torch.zeros(2, 3)), hold_target=False)
    controller.set_twist(torch.tensor([[.1, .3]]), env_ids=(1,))
    controller.step(1 / 60)
    assert not controller.position_arrived.any()
