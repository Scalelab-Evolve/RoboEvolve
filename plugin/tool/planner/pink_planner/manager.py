"""Host-side binding of the Pink service to a robot description."""

from collections.abc import Mapping
from pathlib import Path

from plugin.tool.planner.curobo_planner.manager import CuroboPlannerManager


def pink_description(robot):
    """Select arm groups and resolve mobile ALOHA's inherited asset paths."""
    if callable(getattr(robot, "describe", None)):
        robot = robot.describe()
    if not isinstance(robot, Mapping):
        return robot
    groups = []
    for group in robot["control_groups"]:
        if group.get("planner", "pink_planner") not in ("curobo_planner", "pink_planner"):
            continue
        group = {**group, "planner": "pink_planner"}
        # Mobile ALOHA inherits the fixed robot's arm descriptors. Only the
        # fixed asset ships a combined sphere/ignore table for both arms.
        if robot.get("mobile_base") and group.get("planner_config"):
            path = Path(group["planner_config"])
            if path.parent.name == "aloha-agilex":
                root = path.parent.parent / "aloha-agilex-mobile"
                if group["name"] in ("left_arm", "right_arm"):
                    group["planner_config"] = str(root / path.name)
                group["options"] = {
                    "urdf_path": str(root / "urdf" / "aloha-mobile.urdf"),
                    **group.get("options", {}),
                }
        groups.append(group)
    return {**robot, "control_groups": tuple(groups)}


class PinkPlannerManager(CuroboPlannerManager):
    """A standalone manager with the same plan/plan_batch and pool protocol."""

    def __init__(self, robot_cfg=None, **kwargs):
        super().__init__(pink_description(robot_cfg), backend="pink", **kwargs)
