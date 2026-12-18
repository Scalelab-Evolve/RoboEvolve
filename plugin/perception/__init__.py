"""Perception tools use the shared PluginManager and Session observation boundary."""
from plugin.perception.read import ReadObservation, DescribeRobot, DescribeActor
from plugin.perception.read import gripper_opening, joint_state, touching
from .perception_manager import PerceptionManager, PerceptionRoute

def register(manager):
    """Register direct Observation reads and explicit robot descriptions."""
    reader = manager.register(ReadObservation())
    manager.register(DescribeRobot())
    manager.register(DescribeActor())
    return reader

__all__ = ["register", "PerceptionManager", "PerceptionRoute", "gripper_opening", "joint_state", "touching"]
