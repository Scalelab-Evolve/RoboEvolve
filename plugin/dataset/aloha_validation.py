"""Validate the camera and control streams of ALOHA training episodes."""
import numpy as np


TRAINING_CAMERAS = ("head_camera", "left_camera", "right_camera")
TRAINING_ROBOTS = ("aloha-agilex", "aloha-agilex-mobile")


def validate_fields(data, robot, frames):
    if robot not in TRAINING_ROBOTS:
        raise ValueError(f"Unknown ALOHA training robot {robot!r}")
    if frames < 1:
        raise ValueError("Training episode has no frames")
    for camera in TRAINING_CAMERAS:
        rgb = data[f"sensor/{camera}/rgb"]
        if (rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[0] != frames
                or rgb.shape[-1] != 3 or min(rgb.shape[1:3]) < 1):
            raise ValueError(f"Invalid RGB stream for {camera}: {rgb.shape}, {rgb.dtype}")
        if rgb.shape != data["sensor/head_camera/rgb"].shape:
            raise ValueError(f"RGB dimensions differ for {camera}")
    # Both AgileX models expose six arm joints and two fingers per side.
    widths = {"qpos": 16, "target_qpos": 16}
    if robot == "aloha-agilex-mobile":
        widths.update({"chassis/command": 2, "chassis/pose": 7, "chassis/velocity": 6})
    for key, width in widths.items():
        field = data[f"robot/robot/{key}"]
        if field.shape != (frames, width) or field.dtype.kind != "f":
            raise ValueError(f"Invalid {key}: expected {frames} x {width} floating values")
    return widths


def validate_episode(hdf, robot, frames):
    widths = validate_fields(hdf["data"], robot, frames)
    # Inspect one finalized trajectory at a time so an invalid row cannot reject its peers.
    for key in widths:
        if not np.isfinite(hdf[f"data/robot/robot/{key}"][:]).all():
            raise ValueError(f"Non-finite values in {key}")
    time = hdf["index/simulation_time"]
    if time.shape != (frames,) or time.dtype.kind != "f":
        raise ValueError("simulation_time must contain one floating timestamp per frame")
    timestamps = time[:]
    if not np.isfinite(timestamps).all() or not (timestamps[1:] > timestamps[:-1]).all():
        raise ValueError("simulation_time must be finite and strictly increasing")
