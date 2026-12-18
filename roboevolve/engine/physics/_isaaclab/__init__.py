"""Shared physics-side Isaac Lab implementation; not a selectable backend."""
from .backend import IsaacLabPhysics, bind_isaaclab_physics, manager_name

__all__ = ["IsaacLabPhysics", "bind_isaaclab_physics", "manager_name"]
