"""Single-observation diagnostics; all runtime control is an Interaction."""
import torch
from roboevolve.interface import Pause, DrawFrames
from roboevolve.plugin.plugin_manager import ExecutionSpec, tool
from plugin.common.batch import selected_env_ids
from plugin.perception.read import env_field
from roboevolve.observation.observation import _copy
from roboevolve.observation.utils.values import is_packed_points


@tool("debug.pause", category="skill", execution=ExecutionSpec(access="observe"))
def pause(observation, args):
    return Pause(args.get("reason", "checkpoint"))


@tool("debug.snapshot", category="skill", execution=ExecutionSpec(access="observe"))
def snapshot(observation, args):
    keys = tuple(env_field(key) for key in args["keys"])
    return {key: _copy(value) for key, value in observation.read_many(keys, env_ids=selected_env_ids(args)).items()}


@tool("debug.inspect", category="skill", execution=ExecutionSpec(access="observe"))
def inspect(observation, args):
    values = observation.read_many(tuple(env_field(key) for key in args["keys"]), env_ids=selected_env_ids(args))
    print(f"[inspect] {args.get('label', '')} " + str({k: (dict(points=v[0][:].detach().cpu().tolist(), starts=v[1].cpu().tolist())
        if is_packed_points(v) else v.detach().cpu().tolist()) for k, v in values.items()}), flush=True)
    return values


@tool("debug.draw_frames", category="skill", execution=ExecutionSpec(access="observe"))
def draw_frames(observation, args):
    if "failure" in args:
        frames = args["failure"].frames
        if not frames:
            raise ValueError("Planning failure has no target frames")
        poses, labels, envs = [], [], []
        for index, frame in enumerate(frames):
            current = observation.read(frame.ee_key)[frame.env_id:frame.env_id + 1]
            values = torch.cat((frame.start_pose, current, frame.target_pose), dim=0)
            envs.extend((frame.env_id,) * 3)
            poses.append(values)
            suffix = f"_{index}" if len(frames) > 1 else ""
            labels.extend(name + suffix for name in ("StartEE", "ActualEE", "FailedTargetEE"))
        return DrawFrames(torch.cat(poses), labels, args.get("size", .12), frame_env_ids=envs)
    if "action" in args:
        action = args["action"]
        envs = selected_env_ids(args)
        current = observation.read(action.metadata["ee_key"], env_ids=envs)
        poses = torch.stack((action.metadata["start_pose"], current, action.metadata["target_pose"]), dim=1)
        names = ("StartEE", "ActualEE", "TargetEE")
    else:
        envs = selected_env_ids(args)
        poses, names = args["poses"], tuple(args["labels"])
        if isinstance(poses, torch.Tensor) and len(envs) == 1 and poses.ndim == 2:
            poses = poses.unsqueeze(0)
    if not isinstance(poses, torch.Tensor) or poses.shape != (len(envs), len(names), 7):
        raise ValueError("draw_frames requires [N,labels,7] for a multi-env batch, or [labels,7] for one env")
    labels = tuple(name if len(envs) == 1 else f"{name}_env_{env}" for env in envs for name in names)
    return DrawFrames(poses.reshape(-1, 7), labels, args.get("size", .12),
                      frame_env_ids=tuple(env for env in envs for _ in names))


@tool("debug.clear_frames", category="skill", execution=ExecutionSpec(access="observe"))
def clear_frames(observation, args):
    """Remove all debug coordinate frames in this World without stepping physics."""
    unexpected = args.keys() - {"env_ids"}
    if unexpected:
        raise TypeError(f"Unexpected debug.clear_frames arguments: {sorted(unexpected)}")
    return DrawFrames(torch.empty((0, 7)), (), frame_env_ids=())


def register(manager):
    for definition in (pause, snapshot, inspect, draw_frames, clear_frames):
        manager.register(definition)
