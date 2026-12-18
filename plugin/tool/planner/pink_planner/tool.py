"""Reuse TCP conversion, bounded IK and ActionCommand handling for Pink."""

from plugin.tool.planner.curobo_planner.tool import CuroboPlannerTool

from .manager import PinkPlannerManager, pink_description


class PinkPlannerTool(CuroboPlannerTool):
    manager_type = PinkPlannerManager
    tool_name = "pink_planner"

    def __init__(self, robot_cfg, **kwargs):
        super().__init__(pink_description(robot_cfg), **kwargs)
