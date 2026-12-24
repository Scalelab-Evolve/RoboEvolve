"""GPU regression. Run explicitly with pytest tests/rollout_aloha.py in the simulator environment.

Set XPOLICYLAB_PATH to the XPolicyLab checkout and ROLLOUT_VIDEOS to an output
directory. Each case collects an expert episode and replays its targets over
the real WebSocket client. Use -k to select a task, backend or seed.
Each video tiles four 640 x 480 views. The policy receives only head and wrist images.
ROLLOUT_MATRIX selects render (default), physics, ovrtx or all. Physics cases
change the physics backend with Isaac RTX fixed. OVRTX uses the task's default
physics and one rendering worker to limit memory.

For strict comparisons, point ROLLOUT_BASELINE at reference recordings arranged
as <task>/<seed>/episode0.hdf5 and <task>/<seed>/eval.json. The latter is the
single-episode eval report from replaying those targets. The Alpha comparison
uses 320 actions for the switch, 600 for tube transfer and 160 otherwise.
Set max_steps in the report for a different budget. Only the default physics
backend is checked for exact agreement with Alpha. Without a baseline the
eval checks the policy protocol and requires the switch to be flipped.
"""
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import av
import h5py
import numpy as np
import pytest
import yaml

from plugin.dataset.aloha_validation import validate_episode
from task.registry import ALOHA_TASKS


# Launch seeds, before scene selection draws the per-world seed.
SEEDS = {
    "turn_switch": (1255779184, 446269139, 1800619717),
    "open_laptop": (832090545, 1843607621, 160655264),
    "open_microwave": (1940197108, 57088640, 2011663473),
    "put_object_cabinet": (1512642805, 933316904, 502247296),
    "put_bottles_dustbin_mobile": (603763183, 1766834415, 49764062),
    "place_pizza_oven_mobile": (615611141, 2037014292, 261542195),
    "autobio_screw_loose": (787701991, 634227528, 1643165560),
    "autobio_transfer_tube": (2069528595, 816687384, 631025857),
    "pour_drink": (930672591, 846908002, 1153911220),
    "fold_cloth": (2047143167, 1265979500, 1439715549),
}
WIDTH, HEIGHT = 640, 480


def overrides(setting, *, collect):
    if setting == "ovrtx":
        # During eval, fetch all four views together. Switching between three policy
        # cameras and four video cameras would rebuild the OVRTX worker every frame.
        pipeline = "true" if collect else "false"
        profile = "backend:ovrtx,engines:1,pipeline:" + pipeline + ",batch:auto,quality:true"
        return ["--set", "render=${oc.create:{" + profile + "}}"]
    if setting.startswith("solver_"):
        return ["--physics", setting.removeprefix("solver_")]
    return []


def settings(task, matrix):
    particles = task in ("pour_drink", "fold_cloth")
    if matrix in ("render", "all"):
        yield "isaac_rtx"
    if matrix in ("physics", "all"):
        yield "solver_newton_mjwarp" if particles else "solver_lambdasim"
        if not task.startswith("autobio_"):
            yield "solver_physx"
    if matrix in ("render", "ovrtx", "all"):
        yield "ovrtx"


def cases():
    assert SEEDS.keys() == ALOHA_TASKS.keys()
    matrix = os.environ.get("ROLLOUT_MATRIX", "render")
    if matrix not in ("render", "physics", "ovrtx", "all"):
        raise ValueError(f"Unknown ROLLOUT_MATRIX: {matrix}")
    for task, seeds in SEEDS.items():
        assert len(set(seeds)) == 3
        for setting in settings(task, matrix):
            for seed in seeds:
                yield task, setting, seed


def physics_backend(task, setting):
    if setting.startswith("solver_"):
        return setting.removeprefix("solver_")
    if task.startswith("autobio_"):
        return "mujoco-autobio"
    return "lambdasim" if task in ("pour_drink", "fold_cloth") else "newton_mjwarp"


def clock(task, setting):
    if task == "autobio_screw_loose" and setting == "solver_lambdasim":
        return 1 / 600, 10
    if task.startswith("autobio_"):
        return .002, 25
    if task == "fold_cloth" and not setting.startswith("solver_"):
        return 1 / 60, 1
    return 1 / 240, 4


def save_video(source, target, frames):
    with av.open(str(source)) as reader:
        stream, = reader.streams.video
        assert (stream.width, stream.height) == (2 * WIDTH, 2 * HEIGHT)
        count = 0
        for frame in reader.decode(video=0):
            assert not frame.is_corrupt
            pixels = frame.to_ndarray(format="rgb24").reshape(2, HEIGHT, 2, WIDTH, 3)
            assert (np.ptp(pixels, axis=(1, 3, 4)) > 0).all(), "Blank camera tile"
            count += 1
        assert count == frames > 0
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(source, target)


def check_recording(episode, task, history, setting):
    stride = 2 if task.startswith("autobio_") else 6
    dt, decimation = clock(task, setting)
    robot = "aloha-agilex-mobile" if task.endswith("_mobile") else "aloha-agilex"
    ticks = episode["index/physics_step_count"][:]
    validate_episode(episode, robot, len(ticks))
    for camera in ("head", "left", "right", "third_view"):
        assert episode[f"data/sensor/{camera}_camera/rgb"].shape == (len(ticks), HEIGHT, WIDTH, 3)
    assert episode.attrs["complete"] and np.all(ticks % decimation == 0)
    steps = ticks // decimation
    np.testing.assert_allclose(episode["index/simulation_time"][:], ticks * dt, rtol=0, atol=1e-8)
    assert steps[-1] == len(history)
    regular = set(range(1, len(history) + 1, stride))
    starts = {i for i, label in enumerate(history, 1) if label.endswith(":0000")}
    ends = {i - 1 for i in starts} | {len(history)}
    assert regular <= set(steps) <= regular | starts | ends
    assert set(steps) - regular - {len(history)}, "Missing intermediate command boundaries"
    return steps


def replay_actions(episode, steps, limit):
    # Interpolate arm targets at the control rate. Chassis velocities are held.
    data = episode["data/robot/robot"]
    x = np.arange(1, limit + 1)
    q = np.stack([np.interp(x, steps, v) for v in data["target_qpos"][:].T], axis=1).astype(np.float32)
    actions = dict(left_arm_joint_state=q[:, :6], left_ee_joint_state=q[:, 6:7],
                   right_arm_joint_state=q[:, 8:14], right_ee_joint_state=q[:, 14:15])
    if "chassis" in data:
        indices = np.maximum(0, np.searchsorted(steps, x, side="right") - 1)
        actions["chassis_velocity"] = data["chassis/command"][:][indices].astype(np.float32)
    return actions


def baseline_actions(task, reference, expected):
    # Early success changes the observed step count, not the command budget.
    budget = {"turn_switch": 320, "autobio_transfer_tube": 600}.get(task, 160)
    limit = expected.get("max_steps", budget)
    assert 0 < expected["steps"] <= limit
    steps = reference["index/physics_step_count"][:] // expected["decimation"]
    return replay_actions(reference, steps, limit)


class Replay:
    def __init__(self, actions, *, width=WIDTH, height=HEIGHT):
        self.image_shape = (height, width, 3)
        self.actions = actions
        self.state = {key: value.shape[1:] for key, value in actions.items()}
        if "chassis_velocity" in actions:
            self.state.update(chassis_pose=(7,), chassis_velocity=(6,))
        self.calls = self.resets = 0
        self.result = None

    def reset(self):
        self.resets += 1

    def infer(self, obs):
        assert obs["env_idx"] == 0 and obs["instruction"]
        assert set(obs["vision"]) == {"cam_head", "cam_left", "cam_right"}
        for key in ("cam_head", "cam_left", "cam_right"):
            rgb = obs["vision"][key]["color"]
            assert rgb.shape == self.image_shape and rgb.dtype == np.uint8 and np.ptp(rgb) > 0
        assert {k: v.shape for k, v in obs["state"].items()} == self.state
        assert all(np.isfinite(v).all() for v in obs["state"].values())
        i = self.calls
        self.calls += 1
        return [{key: value[i] for key, value in self.actions.items()}]

    def on_trial_end(self, result):
        self.result = result


async def evaluate(policy, args, checkout):
    from XPolicyLab.client_server.ws.model_server import PolicyServer, PolicyServerConfig

    server = PolicyServer(policy, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    try:
        url = urlsplit(server.url)
        limit = len(policy.actions["left_arm_joint_state"])
        cmd = [sys.executable, "-m", "script.eval_policy", *args, "--eval-video", "--checkout", checkout,
               "--host", url.hostname, "--port", str(url.port), "--max-steps", str(limit)]
        await asyncio.to_thread(subprocess.run, cmd, check=True, timeout=5400)
    finally:
        await server.stop()


@pytest.mark.parametrize("task,setting,seed", cases())
def test_rollout(task, setting, seed, monkeypatch):
    checkout = Path(os.environ["XPOLICYLAB_PATH"]).resolve()
    monkeypatch.syspath_prepend(checkout)
    videos = Path(os.environ["ROLLOUT_VIDEOS"]) / setting
    common = ["--headless", "--task", task, "--seed", str(seed),
              "--num-envs", "1", "--num-scenes", "1", "--set", f"sensor.camera.width={WIDTH}",
              "--set", f"sensor.camera.height={HEIGHT}", "--set", "sensor.camera.third_view.enabled=true"]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        report = root / "report.json"
        frames = root / "collect/datasets/frames"
        subprocess.run([sys.executable, "-m", "script.collect_data", *common, *overrides(setting, collect=True),
                        "--dataset", "hdf5",
                        "--set", "data.datasets.frames.options.video=true",
                        "--trajectory-dir", root / "collect", "--report", report], check=True, timeout=5400)
        expert = json.loads(report.read_text())
        assert expert["session_completed"] and expert["task"] == task
        config, = (root / "collect/configs/worlds").glob("*.yml")
        world = yaml.safe_load(config.read_text())
        physics = physics_backend(task, setting)
        renderer = "ovrtx" if setting == "ovrtx" else "isaac_rtx"
        assert world["launch"]["physics"] == physics
        assert world["render"]["backend"] == renderer
        with h5py.File(frames / "data/episode0.hdf5") as episode:
            save_video(frames / "video/episode0.mp4", videos / "collect" / task / f"{seed}.mp4",
                       episode.attrs["frames"])
            assert bool(episode.attrs["success"]) == expert["success"]
            steps = check_recording(episode, task, expert["history"], setting)
            ticks = episode["index/physics_step_count"][:]
            if "ROLLOUT_BASELINE" in os.environ:
                baseline = Path(os.environ["ROLLOUT_BASELINE"]) / task / str(seed)
                expected, = json.loads((baseline / "eval.json").read_text())
                with h5py.File(baseline / "episode0.hdf5") as reference:
                    ref_ticks = reference["index/physics_step_count"][:]
                    ref_success = bool(reference.attrs["success"])
                    policy = Replay(baseline_actions(task, reference, expected))
            else:
                expected = None
                policy = Replay(replay_actions(episode, steps, len(expert["history"])))
        shutil.rmtree(root / "collect")
        args = [*common, *overrides(setting, collect=False), "--trajectory-dir", root / "eval",
                "--report", root / "eval.json"]
        asyncio.run(evaluate(policy, args, checkout))
        result, = json.loads((root / "eval.json").read_text())
        assert result["physics"] == physics
        dt, decimation = clock(task, setting)
        assert result["physics_dt"] == pytest.approx(dt) and result["decimation"] == decimation
        assert result["scene_id"] == expert["scene_selection"]["scene_id"]
        assert result["status"] == "completed" and policy.resets == 1
        assert policy.result["envs"] == result["envs"]
        assert policy.calls == result["inference_calls"] == result["steps"] > 0
        stride = 2 if task.startswith("autobio_") else 6
        count = len(range(1, result["steps"] + 1, stride)) + int((result["steps"] - 1) % stride != 0)
        save_video(root / "eval/video/episode0.mp4", videos / "eval" / task / f"{seed}.mp4", count)
        status = result["envs"]["0"]["status"]
        if expected is not None and not setting.startswith("solver_"):
            assert result["envs"] == expected["envs"]
            for key in ("steps", "inference_calls", "physics_dt", "decimation", "scene_id"):
                assert result[key] == expected[key]
            assert expert["success"] == ref_success
            np.testing.assert_array_equal(ticks, ref_ticks)
        else:
            assert expert["success"], expert["episodes"]
            assert status in ("success", "failure", "truncated")
            if task == "turn_switch":
                assert status == "success"
