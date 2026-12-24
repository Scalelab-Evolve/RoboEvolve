"""ALOHA episodes keep language, commands and validation local to each environment."""
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pytest
import torch

from plugin.dataset.aloha_validation import TRAINING_CAMERAS, validate_episode
from plugin.dataset.common.collection import DatasetCollection
from plugin.dataset.hdf5 import Hdf5Dataset
from roboevolve.runtime.session import SessionInterpreter
from script.collect_data import execute_session
from rollout_aloha import baseline_actions


@pytest.mark.parametrize("task,finished,budget", [
    ("autobio_transfer_tube", 482, 600),
    ("turn_switch", 217, 320),
    ("open_microwave", 160, 160),
])
def test_alpha_replay_keeps_command_budget(task, finished, budget):
    decimation = 25 if task.startswith("autobio_") else 4
    report = {"steps": finished, "decimation": decimation}
    targets = np.array([[0.] * 16, [1.] * 16], dtype=np.float32)
    episode = {"index/physics_step_count": np.array([1, 3]) * decimation,
               "data/robot/robot": {"target_qpos": targets}}
    commands = baseline_actions(task, episode, report)
    assert all(len(values) == budget for values in commands.values())
    np.testing.assert_array_equal(commands["left_arm_joint_state"][[0, 1, 2, -1], 0], [0., .5, 1., 1.])


def test_episode_rows_survive_reordering(tmp_path):
    root = tmp_path / "run"
    choices = [[f"Environment {env}, instruction {i}" for i in range(4)] for env in range(2)]
    frames = {f"sensor/{name}/rgb": torch.zeros(2, 4, 8, 3, dtype=torch.uint8) for name in TRAINING_CAMERAS}
    frames["robot/robot/qpos"] = torch.zeros(2, 16)
    with Hdf5Dataset(root, video=False, training_robot="aloha-agilex") as writer:
        for step, envs in enumerate(((0, 1), (1, 0))):
            rows = []
            for env in envs:
                row = dict(world_id="w", env_id=env, episode_id=0, instruction=choices[env][0])
                if step == 0:
                    row["instructions"] = choices[env]
                rows.append(row)
            commands = torch.tensor(envs, dtype=torch.float32).view(2, 1).repeat(1, 16)
            if step == 1:
                commands[0, 0] = float("nan")
            frames["robot/robot/target_qpos"] = commands
            writer.write(step, frames, {"rows": rows, "worlds": [dict(world_id="w", simulation_time=step / 4)]})
        writer.finish_episodes([dict(row, success=True, outcome="success") for row in rows])

    episodes = json.loads((root / "metadata.json").read_text())["episodes"]
    good, invalid = episodes
    assert good["success"] and good["complete"]
    assert not invalid["success"] and "target_qpos" in invalid["training_error"]
    for episode in episodes:
        env = episode["env_id"]
        with h5py.File(root / episode["data"]) as data:
            assert data["instructions"].asstr()[:].tolist() == choices[env]
            assert episode["description"] == data.attrs["description"] == choices[env][0]
            assert data["data/robot/robot/target_qpos"][:, 1].tolist() == [env, env]


def test_mobile_stream_validation(tmp_path):
    robot = "aloha-agilex-mobile"
    widths = {"qpos": 16, "target_qpos": 16, "chassis/pose": 7, "chassis/velocity": 6, "chassis/command": 2}
    with h5py.File(tmp_path / "mobile.hdf5", "w", driver="core", backing_store=False) as episode:
        for name in TRAINING_CAMERAS:
            episode.create_dataset(f"data/sensor/{name}/rgb", (2, 4, 8, 3), dtype="u1")
        for field, width in widths.items():
            episode.create_dataset(f"data/robot/robot/{field}", (2, width), dtype="f4")
        times = episode.create_dataset("index/simulation_time", data=[0.1, 0.2])
        validate_episode(episode, robot, 2)

        for field in widths:
            values = episode[f"data/robot/robot/{field}"]
            values[1, 0] = np.nan
            with pytest.raises(ValueError, match=field):
                validate_episode(episode, robot, 2)
            values[1, 0] = 0
        for end in (0.1, 0.0, np.inf, np.nan):
            times[1] = end
            with pytest.raises(ValueError, match="strictly increasing"):
                validate_episode(episode, robot, 2)


def test_arm_and_navigation_boundaries(monkeypatch):
    manager = Mock()
    closed = Event()
    manager.close_commands.side_effect = lambda instance: closed.set()
    offsets = []

    def execute(interpreter, session, **kwargs):
        interpreter.on_action(SimpleNamespace(duration=8, control_groups=["arm"], envs=[0]))
        # One navigation command streams multiple single-tick targets.
        for _ in range(3):
            interpreter.on_action(SimpleNamespace(duration=1, control_groups=["chassis"], envs=[1]))
        interpreter.on_tool_end([1])
        return {"status": "completed"}

    def serve(instance):
        idle = manager.open_commands.call_args.kwargs["on_idle"]
        while not closed.wait(0.001):
            idle()

    monkeypatch.setattr(SessionInterpreter, "execute", execute)
    manager.serve_commands.side_effect = serve
    session = SimpleNamespace(observation_patterns=["robot/*"])
    execute_session(manager, "collector", Mock(), session, on_state=Mock(),
                    on_motion=lambda env, offset: offsets.append((env, offset)))
    assert offsets == [(0, 1), (0, 8), (1, 1), (1, 0)]
    manager.submit.assert_not_called()


@pytest.mark.parametrize("stride, decimation, dt", [(6, 4, 1 / 240), (6, 1, 1 / 60), (2, 25, 0.002)])
def test_forced_frames_preserve_sampling_clock(tmp_path, stride, decimation, dt):
    key = "robot/robot/target_qpos"
    command = torch.zeros(1, 16)
    observation = SimpleNamespace(read_many=lambda keys, **kwargs: {key: command})
    data = dict(path=str(tmp_path), robot=True, every_n_steps=stride, max_pending=2,
                datasets={"frames": dict(type="hdf5", keys=[key], options={"video": False})})
    row = dict(world_id="w", env_id=0, episode_id=0)
    # A command ends between scheduled samples. The last step is also off the grid.
    last = 2 * stride + 2
    with DatasetCollection({"data": data}, available_keys=[key]) as writer:
        for step in range(1, last + 1):
            command.fill_(step)
            tick = step * decimation
            world = dict(world_id="w", simulation_time=tick * dt, physics_step_count=tick)
            writer.save(observation, metadata={"rows": [row], "worlds": [world]}, force=step in (2, last))
        writer.finish_episodes([dict(row, success=True, outcome="success")])

    expected = np.array([1, 2, 1 + stride, 1 + 2 * stride, last])
    with h5py.File(tmp_path / "frames/data/episode0.hdf5") as episode:
        assert episode.attrs["complete"]
        np.testing.assert_array_equal(episode["index/physics_step_count"][:], expected * decimation)
        np.testing.assert_allclose(episode["index/simulation_time"][:], expected * decimation * dt)
        np.testing.assert_array_equal(episode[f"data/{key}"][:, 0], expected)
