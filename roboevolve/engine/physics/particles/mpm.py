"""Implicit MPM liquids coupled to live vessel poses and the scene's physics clock."""

import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from isaaclab.utils.math import quat_box_minus

from roboevolve.utils.pose import Pose, quaternion_slerp

PARTICLE_SPACING = .0035
PARTICLE_ML = PARTICLE_SPACING**3 * 1e6
MPM_DT = 1 / 240
VOXEL_SIZE = .006
WATER_VOXEL_SIZE = .003
WATER_SPACING = WATER_VOXEL_SIZE / 2
WATER_PARTICLE_ML = WATER_SPACING**3 * 1e6
WATER_COLLIDER_MARGIN = WATER_VOXEL_SIZE / 2
WATER_MPM_DT = 1 / 800
PROJECTED_WATER_MPM_DT = 1 / 480
LIQUID_MAX_SPEED = 6.
GRID_SCALES = (1., 1.001, .999, 1.0005, .9995)
# Disabled Newton slots stay finite so particle observations can keep a fixed shape.
INACTIVE_PARTICLE_Z = -100.
PARTICLE_HISTORY = ('particle_elastic_strain', 'particle_transform', 'particle_qd_grad',
                    'particle_stress', 'particle_Jp')


def sample_particle_fill(source, count, device, rim_z, *, horizontal_radius=None, surface_margin=None):
    import newton
    from isaaclab.utils.warp import sample_particles_in_cavity

    (mesh,) = source.meshes(newton.Mesh)
    clearance = WATER_COLLIDER_MARGIN + WATER_SPACING / 2 if surface_margin is None else surface_margin
    points = sample_particles_in_cavity(
        mesh.vertices, mesh.indices, WATER_SPACING, device=device, jitter=0.0,
        surface_margin=clearance, min_ray_hits=5, water_level=rim_z - clearance)
    if horizontal_radius is not None:
        points = points[np.linalg.norm(points[:, :2], axis=1) < horizontal_radius]
    if len(points) < count:
        raise ValueError(f"{source.names} cavity has room for {len(points)} liquid particles, expected {count}")
    # Smaller fills use the lowest samples from the same fixed lattice.
    return points[np.argsort(points[:, 2], kind="stable")[:count]]


@dataclass(frozen=True)
class MeshSource:
    path: Path
    names: tuple[str, ...] = ()

    @lru_cache(maxsize=128)
    def meshes(self, mesh_type):
        from pxr import Usd, UsdGeom, UsdPhysics
        from scipy.spatial import ConvexHull

        stage = Usd.Stage.Open(str(self.path))
        transforms = UsdGeom.XformCache()
        meshes, seen = [], set()
        from roboevolve.utils.usd_structure import schema_prims
        for prim in schema_prims(stage.GetPseudoRoot(), UsdPhysics.CollisionAPI):
            name = prim.GetName()
            if self.names and name not in self.names:
                continue
            if not prim.IsA(UsdGeom.Mesh):
                continue
            if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
            mesh = UsdGeom.Mesh(prim)
            matrix = np.asarray(transforms.GetLocalToWorldTransform(prim))
            points = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
            convex = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == 'convexHull'
            if convex:
                hull = ConvexHull(points)
                faces = hull.simplices.copy()
                a, b, c = points[faces].transpose(1, 0, 2)
                flip = (np.cross(b-a, c-a) * hull.equations[:, :3]).sum(axis=1) < 0
                faces[flip] = faces[flip, ::-1]
            else:
                faces, offset = [], 0
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = indices[offset:offset+count]
                    faces.extend((face[0], face[i], face[i+1]) for i in range(1, count - 1))
                    offset += count
                faces = np.asarray(faces)
                left_handed = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
                if left_handed != (np.linalg.det(matrix[:3, :3]) < 0):
                    faces = faces[:, ::-1]
            meshes.append(mesh_type(points.astype(np.float32), faces.flatten().astype(np.int32),
                                    compute_inertia=False, is_solid=convex))
            seen.add(name)
        if not meshes or set(self.names) - seen:
            raise ValueError(f'{self.path}: missing requested MPM colliders {set(self.names) - seen}')
        return meshes


class ImplicitMPM:
    """One Newton solver owns a shared grid with spatially separated replicas."""

    def __init__(self, origins, poses, vessel_meshes, fixed_meshes, fills, *, density, viscosity,
                 fill_counts=None, minimum_spacing=None, particle_water=False, collider_basis='S2',
                 packing_fraction=None, project_contacts=False):
        import newton
        import warp as wp
        from newton.solvers import SolverImplicitMPM

        self.wp = wp
        self.origins = origins
        self.poses = poses
        self.revision = 0
        self.failures = {}
        self.retries = 0
        self.refined_steps = 0
        self.regrids = 0
        self.grid_expanded = False
        self.use_step_graph = False
        self._guard_graph = None
        self._graph_dt = None
        self._step_graph = None
        self.particle_water = particle_water
        self.project_contacts = project_contacts
        self.step_limit = WATER_MPM_DT if particle_water else MPM_DT
        # Contact projection allows longer substeps for dish water. Dense
        # fills need the smaller timestep to preserve their resting height.
        if particle_water and project_contacts and packing_fraction is None:
            self.step_limit = PROJECTED_WATER_MPM_DT
        self.spacing = WATER_SPACING if particle_water else PARTICLE_SPACING
        self.device = wp.get_device(str(origins.device))
        # Newton captures its rheology loop. Use a Warp-owned CUDA stream so
        # capture also works when the caller uses Torch's null/default stream.
        self.stream = wp.Stream(self.device)
        self.torch_stream = wp.stream_to_torch(self.stream)
        self.fills = {name: torch.as_tensor(points, dtype=torch.float32, device=origins.device)
                      for name, points in fills.items()}
        self.vessels = tuple(vessel_meshes)
        self.fill_slices = {}
        offset = 0
        for name, fill in self.fills.items():
            if name not in self.vessels or fill.ndim != 2 or fill.shape[-1] != 3 or not len(fill):
                raise ValueError(f'Invalid initial fill for {name!r}')
            self.fill_slices[name] = slice(offset, offset + len(fill))
            offset += len(fill)
        if not self.fill_slices:
            raise ValueError('The kitchen MPM system requires at least one filled vessel')
        self.particle_count = offset
        self.fill_frames = tuple(self.vessels.index(name) for name in self.fills)
        self.active_flag = int(newton.ParticleFlags.ACTIVE)
        self.model_properties = newton.ModelFlags.MODEL_PROPERTIES
        self.fill_counts = {name: np.full(len(origins), len(fill), dtype=np.int64)
                            for name, fill in self.fills.items()}
        self.active = None
        if fill_counts is not None:
            self._set_fill_counts(list(range(len(origins))), fill_counts)

        self.previous_poses = poses().clone()
        positions = self._fill_world(self.previous_poses).cpu().numpy()
        solver_poses = self._solver_poses(self.previous_poses).cpu().numpy()
        body_meshes = {name: source.meshes(newton.Mesh) for name, source in vessel_meshes.items()}
        fixed = [mesh for source in fixed_meshes for mesh in source.meshes(newton.Mesh)]
        builder = newton.ModelBuilder()
        builder.particle_max_velocity = LIQUID_MAX_SPEED
        SolverImplicitMPM.register_custom_attributes(builder)
        vessel_collider = newton.ModelBuilder.ShapeConfig(
            density=0., mu=0. if particle_water else .05, margin=WATER_COLLIDER_MARGIN if particle_water else 0.)
        fixed_collider = (newton.ModelBuilder.ShapeConfig(density=0., mu=.20, margin=WATER_COLLIDER_MARGIN)
                          if particle_water else vessel_collider)
        for env, origin in enumerate(origins.cpu().numpy()):
            builder.begin_world()
            builder.add_ground_plane(cfg=fixed_collider)
            origin_pose = wp.transform(wp.vec3(0.) if particle_water else wp.vec3(origin), wp.quat_identity())
            for mesh in fixed:
                builder.add_shape_mesh(body=-1, xform=origin_pose, mesh=mesh, cfg=fixed_collider)
            for index, name in enumerate(self.vessels):
                pose = solver_poses[env, index]
                transform = wp.transform(wp.vec3(pose[:3]), wp.quat(pose[3:]))
                body = builder.add_link(xform=transform, is_kinematic=True, label=f'{name}_{env}')
                for mesh in body_meshes[name]:
                    builder.add_shape_mesh(body=body, mesh=mesh, cfg=vessel_collider)
            count = self.particle_count
            flags = None if self.active is None else (self.active[env] * self.active_flag).tolist()
            builder.add_particles([wp.vec3(p) for p in positions[env]], [wp.vec3(0.)] * count,
                                  [density * self.spacing**3] * count, radius=[self.spacing / 2] * count,
                                  flags=flags)
            builder.end_world()

        with self._solver_stream():
            model = builder.finalize(device=self.device)
            model.mpm.friction.fill_(0.)
            model.mpm.tensile_yield_ratio.fill_(1.)
            model.mpm.viscosity.fill_(viscosity)
            self.flags = wp.to_torch(model.particle_flags).view(len(origins), self.particle_count)
            if particle_water:
                # Isaac Lab teapot-fill: S2 grid contact avoids post-step projection impulses.
                model.mpm.damping.fill_(.001)
                model.mpm.yield_pressure.fill_(1.e15)
                config = SolverImplicitMPM.Config(
                    voxel_size=WATER_VOXEL_SIZE, grid_type='sparse',
                    # Without grid padding each particle contributes at most one
                    # occupied cell. Reserve all slots, including inactive fills.
                    max_active_cell_count=max(8192, count) if len(origins) == 1 else -1,
                    max_lower_node_count=128 if len(origins) == 1 else -1,
                    max_iterations=100, tolerance=1.e-4, collider_basis=collider_basis, strain_basis='P0',
                    transfer_scheme='pic', integration_scheme='pic', air_drag=.001,
                    collider_velocity_mode='forward', separate_worlds=False)
            else:
                config = SolverImplicitMPM.Config(voxel_size=VOXEL_SIZE, max_iterations=50, tolerance=.001,
                    warmstart_mode='particles', collider_basis='pic', collider_velocity_mode='backward',
                    separate_worlds=False)
            self.model, self.config = model, config
            self.grid_index = 0
            self.solver = SolverImplicitMPM(model, config=config)
            self.state = model.state()
            self.density_pressure = None
            if packing_fraction is not None:
                from .mpm_density_pressure import LiquidDensityPressure

                source_body, = self.fill_frames
                self.density_pressure = LiquidDensityPressure(
                    model, self.particle_count, self.active_flag, self.spacing, packing_fraction,
                    bodies_per_env=len(self.vessels), source_body=source_body,
                    source_points=self.fills[self.vessels[source_body]])
            self.spacing_constraint = None
            if minimum_spacing is not None:
                from .mpm_particle_spacing import ParticleSpacing

                self.spacing_constraint = ParticleSpacing(model, self.particle_count, self.active_flag, minimum_spacing)
            self.positions = wp.to_torch(self.state.particle_q).view(len(origins), self.particle_count, 3)
            self.velocities = wp.to_torch(self.state.particle_qd).view_as(self.positions)
            self.body_poses = wp.to_torch(self.state.body_q).view(len(origins), len(self.vessels), 7)
            self.body_velocities = wp.to_torch(self.state.body_qd).view(len(origins), len(self.vessels), 6)
            self.particle_state = (self.positions, self.velocities, *(
                wp.to_torch(getattr(self.state.mpm, name)) for name in PARTICLE_HISTORY))
            self.step_backup = tuple(torch.empty_like(value) for value in self.particle_state)
            self.slow_particles = torch.empty_like(self.flags, dtype=torch.bool)
            self.keep_particle_history = newton.StateFlags.NONE
            self.rest_positions = self.positions.clone()
            self.rest_velocities = torch.zeros_like(self.velocities)
            self.committed_envs = set()
            self.solver.reset(self.state)
            self._checkpoint()

    @contextmanager
    def _solver_stream(self):
        caller = torch.cuda.current_stream(self.origins.device)
        self.torch_stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.torch_stream), self.wp.ScopedStream(self.stream):
                yield
        finally:
            caller.wait_stream(self.torch_stream)

    def _solver_poses(self, poses):
        # Independent grids use each kitchen's local coordinates for stable mesh contact.
        if self.particle_water:
            return poses
        return torch.cat((poses[..., :3] + self.origins[:, None], poses[..., 3:]), dim=-1)

    def _fill_world(self, poses):
        frames = Pose(self._solver_poses(poses))
        rotations = frames.R
        positions = torch.cat([points @ rotations[:, index].transpose(-1, -2) + frames.p[:, index, None]
                               for index, points in zip(self.fill_frames, self.fills.values(), strict=True)], dim=1)
        if self.active is not None:
            parked = positions.new_tensor([0., 0., INACTIVE_PARTICLE_Z])
            if not self.particle_water:
                parked = parked + self.origins
            active = torch.as_tensor(self.active, device=positions.device)
            positions = torch.where(active[..., None], positions, parked[..., None, :])
        return positions

    def _set_fill_counts(self, ids, fill_counts):
        counts = {}
        for name, values in fill_counts.items():
            if name not in self.fills:
                raise ValueError(f'Unknown filled kitchen vessel {name!r}')
            limit = len(self.fills[name])
            values = np.asarray(values)
            if (values.shape != (len(ids),) or not np.issubdtype(values.dtype, np.integer)
                    or np.any((values < 0) | (values > limit))):
                raise ValueError(f'{name!r} requires one fill count between 0 and {limit} per environment')
            counts[name] = values
        for name, values in counts.items():
            self.fill_counts[name][ids] = values
        self.active = np.concatenate([np.arange(len(self.fills[name])) < values[:, None]
                                      for name, values in self.fill_counts.items()], axis=1)
        self.active_indices = [torch.as_tensor(np.flatnonzero(row), device=self.origins.device) for row in self.active]

    def initial_fill_counts(self, name, env_ids=None):
        values = self.fill_counts[name]
        if env_ids is not None:
            values = values[list(env_ids)]
        return torch.tensor(values, device=self.origins.device)

    @staticmethod
    def _valid_poses(poses):
        rotation_error = (poses[..., 3:].square().sum(-1) - 1.).abs()
        return bool(poses.isfinite().all() & (rotation_error < .01).all())

    def _checkpoint(self):
        for backup, value in zip(self.step_backup, self.particle_state, strict=True):
            backup.copy_(value)

    def _quarantine(self, reason):
        # Production water and oil use separate solvers per replica. Leave the
        # last valid snapshot readable until reset and block further scoring.
        self.failures.update(dict.fromkeys(range(len(self.origins)), reason))
        logging.getLogger(__name__).error("Kitchen liquid %s suspended until reset: %s", tuple(self.fills), reason)

    def step(self, dt):
        if self.failures or (self.active is not None and not self.active.any()):
            return
        poses = self.poses()
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Liquid timestep must be finite and positive")
        substeps = max(1, math.ceil(dt / self.step_limit - 1e-6))
        with self._solver_stream():
            if not self._valid_poses(poses):
                self._quarantine("non-finite vessel pose or invalid quaternion")
                return
            if not self._guard_particles():
                self._restore_step()
                self._quarantine("invalid input particles before grid build")
                return
            self._checkpoint()
            speed_sq = self.step_backup[1].square().sum(-1)
            torch.lt(speed_sq, .5**2, out=self.slow_particles)
            self.travel_limit = 1.5 * dt
            # A stationary thin film can converge only at 8x substeps for
            # thousands of frames. Rotate the grid pitch after three such
            # steps, retaining all particles and material state, then retry
            # the ordinary timestep with the same guards.
            if self.refined_steps >= 3:
                self._regrid()
                self.refined_steps = 0
            attempts = ((1, False), (2, False), (4, False), (8, False),
                        (8, True), (2, True), (2, True), (2, True))
            for factor, rebuild in attempts:
                if rebuild:
                    self._regrid()
                self._normal_step = factor == 1
                try:
                    if self._advance(poses, dt, factor * substeps):
                        self.refined_steps = self.refined_steps + 1 if factor == 8 and not rebuild else 0
                        break
                except (FloatingPointError, RuntimeError) as exc:
                    if isinstance(exc, RuntimeError) and "sparse grid rebuild capacity was exceeded" in str(exc):
                        self._restore_step()
                        self.retries += 1
                        if self.grid_expanded:
                            self._quarantine(str(exc))
                            return
                        self.grid_expanded = True
                        self._regrid(change_pitch=False)
                        continue
                    # Never swallow CUDA faults or unrelated programming errors.
                    if isinstance(exc, RuntimeError) and not any(
                            msg in str(exc).lower() for msg in ("not converge", "non-convergence", "diverged",
                                                              "implicit mpm sparse grid rebuild failed with status")):
                        raise
                self._restore_step()
                self.retries += 1
            else:
                self._quarantine("MPM did not converge after substep retries")
                return
            self.previous_poses.copy_(poses)
        self.revision += 1

    def _guard_particles(self, *, advancing=False):
        """Keep both checks per substep, including ground repair before projection."""
        if not (advancing and self.positions.is_cuda and self.use_step_graph and self._step_graph is not None):
            return bool(self._particle_status(advancing))
        # All input buffers are persistent. The travel bound is the only value
        # here that changes with the physical timestep.
        if self._guard_graph is None or self._guard_graph[0] != self.travel_limit:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                valid = self._particle_status(True)
            finally:
                graph.capture_end()
            self._guard_graph = self.travel_limit, graph, valid
        _, graph, valid = self._guard_graph
        graph.replay()
        return bool(valid)

    def _particle_status(self, advancing):
        """Catch divergence before another grid build. Parked particles are at z=-100."""
        z = self.positions[..., 2]
        vz = self.velocities[..., 2]
        active = (self.flags & self.active_flag) != 0
        below = active & (z < 0.)
        # Backup contact for particles that tunneled through Newton's ground.
        valid = (self.positions.isfinite().all() & self.velocities.isfinite().all()
                 & (~active | (z > -.10)).all()
                 & (self.velocities.abs().amax() <= 2 * LIQUID_MAX_SPEED))
        if advancing:
            # A singular solve can eject a whole sheet without producing
            # NaNs. Check travel too: the solver can damp the exit velocity
            # after moving a particle across a vessel wall.
            travel_sq = (self.positions - self.step_backup[0]).square().sum(-1)
            jumped = travel_sq > self.travel_limit**2
            launched = active & self.slow_particles & (jumped | (self.velocities.square().sum(-1) > 1.5**2))
            valid &= (launched.sum(-1) <= .05 * active.sum(-1)).all()
        z.masked_fill_(below, 0.)
        vz.masked_fill_(below & (vz < 0.), 0.)
        return valid

    def _restore_step(self):
        for value, backup in zip(self.particle_state, self.step_backup, strict=True):
            value.copy_(backup)
        self.body_poses.copy_(self._solver_poses(self.previous_poses))
        self.body_velocities.zero_()
        self.solver.reset(self.state, flags=self.keep_particle_history)

    def _regrid(self, *, change_pitch=True):
        # A thin, grid-aligned sheet can produce a singular solve regardless of dt.
        # Try both sides of the nominal pitch without moving particles or
        # colliders. Bound the perturbation to 0.1% even after many retries.
        if change_pitch:
            self.regrids += 1
            self.grid_index = (self.grid_index + 1) % len(GRID_SCALES)
        pitch = self.config.voxel_size * GRID_SCALES[self.grid_index]
        config = replace(self.config, voxel_size=pitch)
        # A widely scattered spill may exhaust the lower-node reservation
        # chosen from the initial compact fill. Allocate topology from the
        # actual active cells for this episode only.
        if self.grid_expanded:
            config = replace(config, max_active_cell_count=-1, max_lower_node_count=-1)
        self._guard_graph = None
        self._step_graph = self._graph_dt = None
        self.solver = type(self.solver)(self.model, config=config)
        self.solver.reset(self.state, flags=self.keep_particle_history)

    def _solve(self, dt):
        # Capture only the normal fixed-dt solve. Newton's inner graph
        # requires one uncaptured warmup. Both guards run after every replay.
        if not self.use_step_graph or not self._normal_step or self.solver.max_active_cell_count <= 0:
            self.solver.step(self.state, self.state, None, None, dt)
            return
        if self._graph_dt is None:
            self._graph_dt = dt
            self.solver.step(self.state, self.state, None, None, dt)
            return
        if dt != self._graph_dt:
            self.solver.step(self.state, self.state, None, None, dt)
            return
        if self._step_graph is None:
            with self.wp.ScopedCapture(stream=self.stream) as capture:
                self.solver.step(self.state, self.state, None, None, dt)
            self._step_graph = capture.graph
        self.wp.capture_launch(self._step_graph, stream=self.stream)

    def _advance(self, poses, dt, substeps):
        substep_dt = dt / substeps
        if self.particle_water:
            # Linear interpolation and shortest-arc slerp give constant twists across the substeps.
            self.body_velocities[..., :3] = (poses[..., :3] - self.previous_poses[..., :3]) / dt
            self.body_velocities[..., 3:] = quat_box_minus(poses[..., 3:], self.previous_poses[..., 3:]) / dt
        for substep in range(1, substeps + 1):
            target = poses
            if substep != substeps:
                alpha = substep / substeps
                target = torch.cat((torch.lerp(self.previous_poses[..., :3], poses[..., :3], alpha),
                                    quaternion_slerp(self.previous_poses[..., 3:], poses[..., 3:], alpha)), dim=-1)
            self.body_poses.copy_(self._solver_poses(target))
            self._solve(substep_dt)
            self.solver.check_sparse_grid_rebuild_status()
            if not self._guard_particles(advancing=True):
                return False
            if self.density_pressure is not None:
                self.density_pressure.apply(self.state, substep_dt)
            if not self.particle_water and self.spacing_constraint is not None:
                self.spacing_constraint.apply(self.state.particle_q)
            project = self.project_contacts or not self.particle_water
            if project:
                self.solver.project_outside(self.state, self.state, substep_dt)
            if (self.density_pressure is not None or project) and not self._guard_particles(advancing=True):
                return False
        # Retain the rollback decision with one device-to-host flag for all history fields.
        return bool(torch.stack([value.isfinite().all() for value in self.particle_state[2:]]).all())

    def reset(self, env_ids=None, *, fill_counts=None):
        ids = list(range(len(self.origins)) if env_ids is None else map(int, env_ids))
        poses = self.poses()
        if not self._valid_poses(poses[ids]):
            self._quarantine("invalid vessel pose at reset")
            return
        previous_active = self.active
        if fill_counts is not None:
            self._set_fill_counts(ids, fill_counts)
            self.committed_envs.difference_update(ids)
        fresh = [env for env in ids if env not in self.committed_envs]
        committed = [env for env in ids if env in self.committed_envs]
        with self._solver_stream():
            if self.active is not previous_active and not np.array_equal(self.active, previous_active):
                flags = torch.as_tensor(self.active, device=self.flags.device, dtype=self.flags.dtype)
                self.flags.copy_(flags * self.active_flag)
                self.solver.notify_model_changed(self.model_properties)
            self.positions[fresh] = self._fill_world(poses)[fresh]
            self.velocities[fresh] = 0.
            self.positions[committed] = self.rest_positions[committed]
            self.velocities[committed] = self.rest_velocities[committed]
            self.body_poses[ids] = self._solver_poses(poses)[ids]
            self.body_velocities[ids] = 0.
            self.previous_poses[ids] = poses[ids]
            # Newton can only clear the shared grid cache globally. Preserve
            # the live material state and poses of every unselected replica.
            peers = sorted(set(range(len(self.origins))) - set(ids))
            history = []
            if peers:
                for name in PARTICLE_HISTORY:
                    values = self.wp.to_torch(getattr(self.state.mpm, name))
                    batch = values.view(len(self.origins), self.particle_count, *values.shape[1:])
                    history.append((batch, batch[peers]))
            self.refined_steps = 0
            if self.grid_index or self.grid_expanded:
                self.grid_index = 0
                self.grid_expanded = False
                self._regrid(change_pitch=False)
            self.solver.reset(self.state)
            for batch, state in history:
                batch[peers] = state
            self._checkpoint()
        for env in ids:
            self.failures.pop(env, None)
        self.revision += 1

    def update_reset_state(self, env_ids):
        ids = list(map(int, env_ids))
        self.rest_positions[ids] = self.positions[ids]
        self.rest_velocities[ids] = self.velocities[ids]
        self.committed_envs.update(ids)

    def geometry(self):
        if self.particle_water:
            # The render bridge keeps a fixed point layout across randomized fills.
            return {path: torch.where(self.flags[env, :, None] != 0, self.positions[env], 0.) + self.origins[env]
                    for env, path in enumerate(self.geometry_ids)}
        if self.active is None:
            return {path: self.positions[env] for env, path in enumerate(self.geometry_ids)}
        parked = self.origins + self.positions.new_tensor([0., 0., INACTIVE_PARTICLE_Z])
        geometry = {}
        for env, (path, indices) in enumerate(zip(self.geometry_ids, self.active_indices, strict=True)):
            points = self.positions[env, indices] if indices.numel() else parked[env:env + 1]
            # Preserve the renderer's point-buffer layout when reset changes the fill.
            geometry[path] = points.repeat(math.ceil(self.particle_count / len(points)), 1)[:self.particle_count]
        return geometry

    def close(self):
        self._step_graph = None
        self._guard_graph = None
        self.model = self.solver = self.state = None


class LocalParticleBatch:
    """Keep replicas in local coordinates, with one grouped GPU step for PBF."""

    def __init__(self, origins, poses, vessel_meshes, fixed_meshes, fills, *, density, viscosity, fill_counts,
                 isolate_fills=False, linear_contact_fills=(), packing_fraction=None, project_contacts=False,
                 solver='newton_implicit_mpm'):
        if solver == 'warp_pbf':
            from .pbf import ParticleBoundaries, PositionBasedFluid

            if len(fills) != 1 and not isolate_fills:
                raise ValueError('Use isolate_fills for multiple PBF sources')
            if linear_contact_fills:
                raise ValueError('Linear grid contact is specific to MPM')
            import warp as wp

            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(origins.device))):
                boundaries = ParticleBoundaries(vessel_meshes, fixed_meshes, wp.get_device(str(origins.device)))
            factory = PositionBasedFluid
        elif solver == 'newton_implicit_mpm':
            factory = ImplicitMPM
        else:
            raise ValueError(f'Unknown particle solver {solver!r}')
        separated = [{name: points} for name, points in fills.items()] if isolate_fills else [fills]
        self.groups, self.sources = [], []
        for env in range(len(origins)):
            group, sources = [], {}
            for source in separated:
                counts = None if fill_counts is None else {name: [fill_counts[name][env]] for name in source}
                if solver == 'warp_pbf':
                    options = dict(boundaries=boundaries)
                else:
                    basis = 'Q1' if any(name in linear_contact_fills for name in source) else 'S2'
                    options = dict(particle_water=True, collider_basis=basis, project_contacts=project_contacts)
                system = factory(
                    origins[env:env + 1], lambda env=env: poses()[env:env + 1], vessel_meshes, fixed_meshes,
                    source, density=density, viscosity=viscosity, fill_counts=counts,
                    packing_fraction=packing_fraction, **options)
                group.append(system)
                sources.update(dict.fromkeys(source, system))
            self.groups.append(group)
            self.sources.append(sources)
        self.origins = origins
        self.systems = [system for group in self.groups for system in group]
        first = self.systems[0]
        if solver == "warp_pbf" and len(self.systems) > 1:
            from .pbf import GroupedPBF
            self._grouped = GroupedPBF(self.systems, poses, len(separated))
        self.particle_water = True
        self.spacing = first.spacing
        self.particle_count = sum(len(points) for points in fills.values())
        self.fill_slices = {}
        offset = 0
        for name, points in fills.items():
            self.fill_slices[name] = slice(offset, offset + len(points))
            offset += len(points)

    @property
    def failures(self):
        return {env: system.failures[0] for env, group in enumerate(self.groups)
                for system in group if system.failures}

    def packed(self, name):
        return torch.cat([torch.cat([getattr(system, name) for system in group], dim=1) for group in self.groups])

    @property
    def positions(self):
        return self.packed('positions')

    @property
    def velocities(self):
        return self.packed('velocities')

    @property
    def flags(self):
        return self.packed('flags')

    @property
    def revision(self):
        return sum(system.revision for system in self.systems)

    def initial_fill_counts(self, name, env_ids=None):
        ids = range(len(self.groups)) if env_ids is None else env_ids
        return torch.cat([self.sources[env][name].initial_fill_counts(name) for env in ids])

    def step(self, dt):
        if getattr(self, "_grouped", None) is not None and self._grouped.step(dt):
            return
        for system in self.systems:
            system.step(dt)

    def reset(self, env_ids=None, *, fill_counts=None):
        ids = range(len(self.groups)) if env_ids is None else env_ids
        for row, env in enumerate(ids):
            for system in self.groups[env]:
                counts = (None if fill_counts is None else
                          {name: [fill_counts[name][row]] for name in system.fills if name in fill_counts})
                system.reset(fill_counts=counts)

    def update_reset_state(self, env_ids):
        for env in env_ids:
            for system in self.groups[env]:
                system.update_reset_state((0,))

    def geometry(self):
        positions = torch.where(self.flags[..., None] != 0, self.positions, 0.) + self.origins[:, None]
        return dict(zip(self.geometry_ids, positions, strict=True))

    def close(self):
        self._grouped = None
        for system in self.systems:
            system.close()
