"""Alphacore IPC lifecycle adapter; scene compilation remains an explicit input."""
from __future__ import annotations

from ..backend import PhysicsBackend, StepResult, UnsupportedCapabilityError


class AlphacorePhysics(PhysicsBackend):
    backend_id = "alphacore"
    capabilities = frozenset({"affine_dynamics", "deformable_surface", "line_fem"})

    def __init__(self, *, problem, physics_dt: float, decimation: int = 1,
                 solver_config=None, bindings=None, scene_data_factory=None):
        super().__init__(physics_dt=physics_dt, decimation=decimation)
        self.problem = problem
        self.solver_config = solver_config
        self.bindings = bindings
        self.scene_data_factory = scene_data_factory
        if scene_data_factory is not None:
            self.capabilities = self.capabilities | {"scene_data"}
        self.state = None
        self.controls = None
        self.solver = None
        self._scene_data = None

    def _initialize(self) -> None:
        from solid_dynamics.ipc import IPCSolver, IPCSolverConfig

        self.state = self.problem.create_state(bindings=self.bindings)
        self.controls = self.problem.create_controls()
        self.solver = IPCSolver(
            self.problem, self.state,
            self.solver_config if self.solver_config is not None else IPCSolverConfig(),
        )
        try:
            if self.scene_data_factory is not None:
                self._scene_data = self.scene_data_factory(self)
        except BaseException:
            self.solver.close()
            self.solver = None
            raise

    def _step(self):
        return self._advance(self.decimation)

    def _step_single(self):
        return self._advance(1)

    def _advance(self, steps) -> StepResult:
        reports = []
        for _ in range(steps):
            report = self.solver.step(dt=self.physics_dt, controls=self.controls)
            reports.append(report)
            if not report.state_committed:
                raise RuntimeError(f"IPC did not commit the requested step: {report!r}")
        # Nonconverged but committed iterates are valid reports, not silent success.
        return StepResult(steps, self.physics_dt * steps, tuple(reports))

    def _forward(self) -> None:
        # Geometry is derived lazily from accepted state. External state writes must
        # use reset(state=...) to clear IPC history; forward is not a reset alias.
        if self.solver.needs_reset:
            raise RuntimeError("IPC requires an explicit reset after a failed mutation")

    def _reset(self, env_ids, *, state):
        if env_ids is not None:
            raise UnsupportedCapabilityError("IPC is single-world; selected-env reset needs an env solver pool")
        if self.solver is None:
            raise RuntimeError("IPC initialization did not finish; close and construct a new adapter")
        # Controls have no public reset operation; replace them with initial targets.
        controls = self.problem.create_controls()
        if state is None:
            self.solver.restore_initial()
        else:
            self.solver.reset(state)
        self.controls = controls

    def get_state(self):
        self._require_ready()
        return self.state

    def get_scene_data_source(self):
        self._require_ready()
        if self._scene_data is None:
            raise UnsupportedCapabilityError(
                "Provide scene_data_factory with stable body/geometry IDs; IPC has no implicit scene mapping"
            )
        return self._scene_data

    def _close(self) -> None:
        if self.solver is not None:
            self.solver.close()
        self._scene_data = self.solver = self.controls = self.state = None
        self.bindings = self.problem = None
