"""Expand low-rate ALOHA targets onto the simulator control clock."""

import numpy as np

FINGERS = ("left_ee_joint_state", "right_ee_joint_state")
OPENING = 0.045


def control_ticks(state, grippers, actions, ticks):
    # Interpolate in policy units, starting from measured arms and commanded fingers.
    previous = dict(state)
    previous.update(zip(FINGERS, grippers.reshape(2, 2).mean(axis=1) / OPENING, strict=True))
    start = 0
    for index, action in enumerate(actions, 1):
        stop = round(index * ticks / len(actions))
        target = {key: np.asarray(value, dtype=np.float32) for key, value in action.items()}
        for key in FINGERS:
            opening = (np.asarray(action[key], dtype=np.float64) / OPENING).astype(np.float32)
            target[key] = np.where(opening < 0.15, 0.0, np.where(opening > 0.85, 1.0, opening))
        for step in range(1, stop - start + 1):
            weight = step / (stop - start)
            row = {
                key: value
                if key == "chassis_velocity" or stop - start == 1
                else previous[key] + (value - previous[key]) * weight
                for key, value in target.items()
            }
            for key in FINGERS:
                row[key] = row[key].astype(np.float64) * OPENING
            yield row
        start, previous = stop, target
