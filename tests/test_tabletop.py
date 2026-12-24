"""Tabletop placement, expert contact geometry and terminal checks."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from plugin.interaction.layout import place_objects
from plugin.randomizer.declarations import RandomPose
from plugin.randomizer.layout import Layout, PlacementError
from plugin.skill.cloth import cloth_contact_pose
from plugin.skill.fluid import pour_vessel_pose
from roboevolve.utils.pose import Pose
from task.tabletop.open_laptop import OpenLaptopTask
from task.tabletop.turn_switch import TurnSwitchTask


@pytest.mark.parametrize("yaw, arm", [(-45, "left"), (-0.1, "left"), (0, "left"), (0.1, "right"), (45, "right")])
@pytest.mark.parametrize("x", [-0.2, 0.2])
@pytest.mark.parametrize("roll", [0, 1])
@pytest.mark.parametrize("contact_toggles", [False, True])
def test_switch_press(yaw, arm, x, roll, contact_toggles):
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    frame = torch.tensor([[[c, 0, s, x], [s, 0, -c, -0.1], [0, 1, 0, 0.8], [0, 0, 0, 1]]], dtype=torch.float64)
    parent = Pose.from_matrix(frame)[:]
    contact = parent.clone()
    contact[:, :3] += 0.03 * frame[:, :3, 0]
    qpos = torch.zeros(1, 1, dtype=frame.dtype)
    data = {"actor/switch/point/contact/env": contact[:, None], "actor/switch/link/base/pose": parent,
            "actor/switch/qpos": qpos, "actor/switch/qlimits": frame.new_tensor([[[0., 0.3]]])}
    info = Mock(metadata={"points": {"contact": [{"base": "base"}]}})
    info.single_joint_index.return_value = 0
    info.joint.return_value = dict(parent_link="/base", child_link="/rocker", default_q=0.,
                                   reference_frame={"matrix": torch.eye(4).tolist()})
    skill = Mock()
    offset = 0.15557 - 0.146
    skill.get_forward_offset.return_value = offset
    skill.get_grasp_pose.return_value = contact
    skill.select_path.side_effect = lambda candidates, **kwargs: candidates[:, roll]
    skill.get_tcp_pose.return_value = contact
    moves = []

    def approach(target_pose, **kwargs):
        assert kwargs["arm"] == arm
        moves.append(target_pose)
        if contact_toggles or len(moves) == 5:
            qpos.fill_(0.98 * 0.3)

    skill.move_to_pose_local.side_effect = approach
    task = object.__new__(TurnSwitchTask)
    task.robot_name = "aloha-agilex"
    task.assets = {"switch": SimpleNamespace(for_env=lambda env: info)}
    task.start = lambda *args, **kwargs: (skill, SimpleNamespace(read=data.__getitem__), Mock())
    task.run_session(SimpleNamespace(env_id=0))

    skill.get_forward_offset.assert_called_once_with(arm=arm, frame="fingertip", reference="tcp")
    skill.follow_path.assert_not_called()
    assert len(moves) == (2 if contact_toggles else 6)  # Includes retraction.
    for i, target in enumerate(moves[:-1]):
        pose = Pose(target)
        tip = pose.p + offset * pose.R[:, :, 0]
        press = i * 0.98 * 0.3 / 4
        radial = math.cos(press) * frame[:, :3, 0] + math.sin(press) * frame[:, :3, 1]
        torch.testing.assert_close(tip, parent[:, :3] + 0.03 * radial)


def test_open_laptop_requires_settled_lid_and_supported_base():
    task = object.__new__(OpenLaptopTask)
    task.hinge, task.base_link, task.fix_base = "hinge", "base", True
    task._success_opening = math.radians(100)
    opening = dict(closed_qpos=2.4, qpos_per_opening_radian=-1.)
    info = SimpleNamespace(metadata={"articulation": {"lid_opening": opening}})
    task.assets = {"laptop": SimpleNamespace(for_env=lambda env: info)}
    table = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]).repeat(4, 1)
    base = table.clone()
    base[3, 2] = 0.02
    data = {"actor/laptop/qpos": 2.4 - torch.deg2rad(torch.tensor([[105.], [60.], [105.], [105.]])),
            "actor/laptop/qlimits": torch.tensor([[[0., 2.4]]]).repeat(4, 1, 1),
            "actor/laptop/qvel": torch.tensor([[0.], [0.], [0.1], [0.]]),
            "actor/laptop/link/base/pose": base, "actor/table/surface_pose": table}
    obs = SimpleNamespace(env_ids=range(4), metadata={"actors": {"laptop": {"joint_names": ["hinge"]}}},
                          read=lambda key, **kwargs: data[key])
    assert task._lid_opened(obs).tolist() == [True, False, True, True]
    assert task._lid_settled(obs).tolist() == [True, False, False, False]


@pytest.mark.parametrize("options", [{}, {"retry_pair": ("object", "stapler")}])
def test_place_objects_forwards_optional_retry_pair(monkeypatch, options):
    resolve = Mock()
    monkeypatch.setattr("plugin.randomizer.scene.resolve_place", resolve)
    actors = {"object": RandomPose(x=(-0.1, 0.1)), "stapler": RandomPose()}
    args = {"env_ids": (3, 1), "actors": actors, **options}
    command = next(place_objects.function(None, args, resources=None))
    placements = tuple(("actor", name, pose) for name, pose in actors.items())
    resolve.assert_called_once_with(None, None, placements, env_ids=(3, 1), **options)
    assert command is resolve.return_value


def test_cabinet_retry_keeps_accepted_row_and_rng():
    plane = Pose.identity(device="cpu")[:].expand(2, -1)
    rng = torch.Generator()
    layout = Layout(plane_poses=plane, bounds=((-1., -1.), (1., 1.)), generator=rng)
    box = ((-0.01,) * 3, (0.01,) * 3)
    layout.add_asset("object", box, position_range=((-0.1, 0.), (0.1, 0.)))
    original = layout.randomize(seed=3).poses["object"][:]
    layout.add_asset("stapler", box, position_range=((0., 0.), (0., 0.)))

    # With seed 3, only environment 1 has a collision.
    with pytest.raises(PlacementError) as error:
        layout.randomize(seed=3, max_attempts=1)
    assert error.value.env_ids == (1,)
    state = rng.get_state()
    repaired = layout.randomize(seed=3, max_attempts=1, retry_pair=("object", "stapler"))
    assert torch.equal(repaired.poses["object"][0], original[0])
    assert torch.equal(repaired.poses["stapler"][0], error.value.accepted[0][0])
    assert abs(repaired.poses["object"].p[1, 0]) >= 0.02
    assert torch.equal(rng.get_state(), state)


def test_cloth_grasp_mirrors_tangents_at_selected_patch():
    particles = torch.tensor([[[0., 0., .02], [.5, .5, .1], [.2, .4, .04]]])
    frame = Pose.identity(device="cpu")[:]
    left = Pose(cloth_contact_pose(particles, [0, 2], frame))
    right = Pose(cloth_contact_pose(particles, [0, 2], frame, mirror=True))
    torch.testing.assert_close(left.p, torch.tensor([[.1, .2, .03]]))
    torch.testing.assert_close(right.p, left.p)
    torch.testing.assert_close(left.R[:, :, 0], torch.tensor([[0., 0., -1.]]))
    torch.testing.assert_close(right.R, left.R * torch.tensor([1., -1., -1.]))


def test_pour_tilts_toward_receiver_and_keeps_mouth_above_rim():
    source = Pose.identity(device="cpu")[:].repeat(2, 1)
    source[:, :3] = torch.tensor([[-.3, 0., .2], [0., .3, .2]])
    receiver = Pose.identity(device="cpu")[:].expand(2, -1)
    bottle = dict(opening_center_local_m=(0., 0., .15))
    cup = dict(center_local_m=(0., 0., .05), opening_normal_local=(0., 0., 1.),
               opening_center_local_m=(0., 0., .1), opening_radius_m=.04)
    goal = Pose(pour_vessel_pose(source, receiver, bottle, cup, tilt_degrees=90.,
                                 mouth_depth_fraction=.5, rim_clearance=.03))
    mouth = goal.p + goal.R @ torch.tensor(bottle["opening_center_local_m"])
    torch.testing.assert_close(goal.R[:, :, 2], torch.tensor([[1., 0., 0.], [0., -1., 0.]]))
    torch.testing.assert_close(mouth, torch.tensor([[-.02, 0., .13], [0., .02, .13]]))
