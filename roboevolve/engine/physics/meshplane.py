"""Per-vessel constant-volume surfaces, integrated on the scene physics clock."""
import importlib.util
import logging
from pathlib import Path

import numpy as np


def load_meshplane(upstream):
    spec = importlib.util.spec_from_file_location("meshplane", Path(upstream) / "meshplane.so")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def mean_specific_force(previous_velocity, velocity, elapsed):
    """Mean world acceleration relative to gravity over the measured interval."""
    gravity_support = np.array((0.0, 0.0, 9.81))
    if previous_velocity is None or elapsed <= 0:
        return gravity_support
    return gravity_support + (velocity - previous_velocity) / elapsed


def _is_surface_integration_error(error):
    error_type = type(error)
    return (
        error_type.__module__ == "pyo3_runtime"
        and error_type.__name__ == "PanicException"
        and any(
            f"Err` value: {kind} {{" in str(error)
            for kind in ("MaxNumStepReached", "StepSizeUnderflow", "StiffnessDetected")
        )
    )


class TubeLiquids:
    """The task reads planes for immersion checks. Only the fluid actor advances them."""

    def __init__(self, native, meshes, volumes, *, identities=None, damping=0.03):
        self.native = native
        self.identities = tuple(range(len(meshes))) if identities is None else tuple(identities)
        self.geometry = dict(zip(self.identities, zip(meshes, volumes, strict=True), strict=True))
        self.damping = damping
        self.reset()

    def reset(self):
        self.surfaces = {}
        self.velocities = None
        self.physics_steps = 0
        self.failure = None

    def initialize(self, rotations, dt):
        self.reset()
        for key, rotation in zip(self.identities, rotations, strict=True):
            mesh, volume = self.geometry[key]
            up = np.array(rotation[2], dtype=np.float64)
            plane = self.native.MeshPlane(mesh)
            plane.set_plane_normal(*up)
            low, high, _ = plane.get_plane_distance_range()
            distance = plane.solve_plane_distance(volume, (low + high) / 2)
            dynamics = self.native.SurfaceDynamics(up, dt, self.damping, self.damping)
            self.surfaces[key] = plane, dynamics, volume, distance

    def _integrate(self, dynamics, dt, force, length):
        initial = dynamics.state.copy()
        try:
            dynamics.step(force, length)
        except BaseException as error:
            if not _is_surface_integration_error(error):
                raise
            logging.getLogger(__name__).warning("Retrying liquid integration with two half steps: %s", error)
            retry = self.native.SurfaceDynamics(dynamics.normal, dt / 2, self.damping, self.damping)
            retry.state = initial
            retry.step(force, length)
            retry.step(force, length)
            dynamics.state = retry.state

    def step(self, dt, rotations, velocities):
        if self.failure is not None:
            return
        for i, key in enumerate(self.identities):
            plane, dynamics, volume, distance = self.surfaces[key]
            # Ignore the initial contact impulse on reset.
            if self.velocities is not None:
                force = rotations[i].T @ mean_specific_force(self.velocities[i], velocities[i], dt)
                geometry = plane.calculate_plane(distance)
                length = 3 * np.sqrt(geometry.half_height * geometry.half_width)
                try:
                    self._integrate(dynamics, dt, force, length)
                except BaseException as error:
                    if not _is_surface_integration_error(error):
                        raise
                    self.failure = (key, str(error))
                    return
            plane.set_plane_normal(*dynamics.normal)
            distance = plane.solve_plane_distance(volume, distance)
            self.surfaces[key] = plane, dynamics, volume, distance
        self.velocities = velocities.copy()
        self.physics_steps += 1

    def plane(self, index):
        _, dynamics, _, distance = self.surfaces[index]
        return np.asarray(dynamics.normal), distance
