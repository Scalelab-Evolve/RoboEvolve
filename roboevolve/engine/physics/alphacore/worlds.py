"""Independent IPC worlds and their common scene publication."""
from __future__ import annotations

from ...contracts import SceneFrame, SceneLayout
from ..backend import PhysicsBackend, StepResult


class CombinedSceneData:
    """Concatenate physics-owned sources; no renderer formats or global state."""
    def __init__(self, sources, *, check_ready=lambda: None):
        self.sources = tuple(sources)
        self.check_ready = check_ready
        self._key = self._frame = None
        self._revision = 0

    def read(self):
        import torch

        self.check_ready()
        frames = [source.read() for source in self.sources]
        key = tuple((f.layout, f.transform_revision, f.geometry_revision) for f in frames)
        if key != self._key:
            for frame in frames:
                frame.ready.wait()
            layout = SceneLayout(
                tuple(key for f in frames for key in f.layout.transform_ids),
                tuple(item for f in frames for item in f.layout.geometries),
                affine_transforms=any(f.layout.affine_transforms for f in frames),
            )
            transforms = torch.cat([f.transforms for f in frames])
            if transforms.is_cuda:
                torch.cuda.synchronize(transforms.device)
            self._revision += 1
            self._frame = SceneFrame(layout, transforms,
                {key: value for f in frames for key, value in f.geometry.items()},
                self._revision, self._revision, owner=tuple(frames))
            self._key = key
        return self._frame


class AlphacoreWorldPool(PhysicsBackend):
    """One IPC solver per env; logical elapsed time is independent of env count."""
    backend_id = "alphacore"

    def __init__(self, worlds):
        self.worlds = tuple(worlds)
        if not self.worlds:
            raise ValueError("At least one Alphacore world is required")
        first = self.worlds[0]
        super().__init__(physics_dt=first.physics_dt, decimation=first.decimation)
        if any((w.physics_dt, w.decimation) != (self.physics_dt, self.decimation) for w in self.worlds):
            raise ValueError("Worlds must use the same timestep and decimation")
        self.capabilities = frozenset.intersection(*(w.capabilities for w in self.worlds)) | {"subset_reset"}
        self._source = None

    def _initialize(self):
        try:
            for world in self.worlds:
                world.initialize()
            self._source = CombinedSceneData(
                [w.get_scene_data_source() for w in self.worlds], check_ready=self._require_ready)
        except BaseException:
            self._close()
            raise

    def _step(self):
        return self._advance(self.decimation)

    def _step_single(self):
        return self._advance(1)

    def _advance(self, steps):
        results = [w.step(steps=steps) for w in self.worlds]
        first = results[0]
        if any((r.physics_steps, r.simulated_dt) != (first.physics_steps, first.simulated_dt) for r in results):
            raise RuntimeError("Worlds advanced by different amounts")
        return StepResult(first.physics_steps, first.simulated_dt, tuple(r for result in results for r in result.reports))

    def _forward(self):
        for world in self.worlds:
            world.forward()

    def _reset(self, env_ids, *, state):
        from roboevolve.utils.indexing import select_env_ids

        if self.phase == "recovery_required" and env_ids is not None:
            raise RuntimeError("Reset all worlds after an incomplete batch step")
        ids = select_env_ids(env_ids, len(self.worlds))
        if state is not None and len(state) != len(ids):
            raise ValueError("Supply one state for each selected env")
        for row, env in enumerate(ids):
            self.worlds[env].reset(state=None if state is None else state[row])

    def get_state(self):
        self._require_ready()
        return tuple(w.get_state() for w in self.worlds)

    def get_scene_data_source(self):
        self._require_ready()
        return self._source

    def _close(self):
        errors = []
        try:
            for world in self.worlds:
                try:
                    world.close()
                except Exception as exc:
                    errors.append(exc)
        finally:
            self._source = None
        if errors:
            raise ExceptionGroup('Alphacore world cleanup failed', errors)
