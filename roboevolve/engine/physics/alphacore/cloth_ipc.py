"""Authored Vera springs/bending on the public IPC API with one-way rigid proxies."""
import numpy as np
import torch

from .arrays import torch_to_ektro
from .convex import convex_mesh
from .dependencies import configure_dependencies


class IPCCloth:
    def __init__(self, asset, positions, colliders, collider_poses, *, device, options):
        configure_dependencies()
        import ektro as ek
        from lambdasim.scene.builder import Builder
        from solid_dynamics.ipc import DistanceSpringNetwork, DihedralBending, IPCSolverConfig

        self.device, self.asset, self.colliders = device, asset, colliders
        self.positions, self.velocities = positions.clone(), torch.zeros_like(positions)
        self.collider_poses = collider_poses.clone()
        self.pin_ids = torch.empty(0, device=device, dtype=torch.long)
        self.moments = tuple(convex_mesh(mesh.points.numpy()) for mesh in colliders)
        options = dict(options)
        self.translation_strength = options.pop('translation_strength', 4000.)
        self.rotation_strength = options.pop('rotation_strength', 2000.)
        self.self_friction = options.pop('self_friction', .5)
        self.collider_friction = options.pop('collider_friction', .8)
        solver_options = dict(max_newton_iters=50, max_cg_iters=300,
                              contact_dhat=.005, contact_hessian_capacity=65536)
        solver_options.update(options)
        self.config = IPCSolverConfig(**solver_options)
        builder = Builder()
        metadata = asset.metadata
        builder.add_solid_usd(str(asset.path.parent/metadata['geometry_usd']),
            constraint_usd=str(asset.path.parent/metadata['deformable']['constraint_usd']),
            geometry_prim_path=metadata['geometry_prim_path'],
            constraint_prim_path=metadata['constraint_prim_path'], time_code_mode='default',
            apply_up_axis_from_stage=False, collect_scene_prims=False)
        model, _ = builder.finalize(device=device, env_num=1, primvar_map={})
        kinds = model.constraint_type.to_numpy().reshape(-1)
        counts = model.constraint_vertex_count.to_numpy().reshape(-1)
        indices = model.constraint_particle_indices.to_numpy().reshape(-1)
        offsets = np.concatenate(([0], np.cumsum(counts)))
        stiffness = model.constraint_stiffness.to_numpy().reshape(-1)
        rest = model.constraint_restlength.to_numpy().reshape(-1)
        distance, bend = np.flatnonzero(kinds == 1), np.flatnonzero(kinds == 2)
        if np.any(counts[distance] != 2) or np.any(counts[bend] != 4):
            raise ValueError('Vera IPC requires two-point springs and four-point bending constraints')
        edges = np.stack([indices[offsets[i]:offsets[i+1]] for i in distance])
        hinges = np.stack([indices[offsets[i]:offsets[i+1]] for i in bend])
        self.elasticity = DistanceSpringNetwork(edges=self._array(edges, ek.int32),
            stiffness=self._array(stiffness[distance], ek.float32),
            rest_lengths=self._array(rest[distance], ek.float32))
        # Vera hinges store opposite vertices first; rest angles are authored in degrees.
        self.bending = DihedralBending(hinges=self._array(hinges, ek.int32),
            stiffness=self._array(stiffness[bend], ek.float32), rest_angles=self._array(rest[bend], ek.float32),
            scale=self._array(np.ones(len(bend)), ek.float32), use_scale=False,
            rest_angle_scale=np.pi/180., edge_vertices_start=2)
        self._compile()

    def _array(self, values, dtype):
        import ektro as ek
        return ek.array(np.asarray(values), dtype=dtype, device=self.device)

    def _q(self, matrices):
        return torch.cat((matrices[:, None, :3, 3], matrices[:, :3, :3]), dim=1).contiguous()

    def _compile(self):
        import ektro as ek
        from solid_dynamics.ipc import (IPCProblemBuilder, TriangleFEM, AffineBodySet, AffineSurface,
            AffineBodyMassProperties, IPCStateBindings, TriangleFEMStateBinding, IPCSolver)

        builder = IPCProblemBuilder(device=self.device)
        cloth_material = builder.contact_materials.create('cloth')
        collider_material = builder.contact_materials.create('collider')
        cloth_group = builder.collision_groups.create('cloth')
        collider_group = builder.collision_groups.create('colliders')
        builder.collision_filter.enable(cloth_group, cloth_group)
        builder.collision_filter.enable(cloth_group, collider_group)
        builder.contact_pairs.set_default(friction_coefficient=self.collider_friction)
        builder.contact_pairs.set(cloth_material, cloth_material, friction_coefficient=self.self_friction)
        cloth = builder.add_triangle_fem('cloth', TriangleFEM(
            rest_positions=self._array(self.asset.points, ek.vec3),
            triangles=self._array(self.asset.triangles, ek.int32),
            masses=self._array(self.asset.masses, ek.float32),
            contact_thickness=self._array(self.asset.radii, ek.float32),
            elasticity=self.elasticity, extra_energies=(self.bending,),
            contact_material=cloth_material, collision_group=cloth_group))
        self.pin_constraint = None
        if len(self.pin_ids):
            self.pin_constraint = builder.add_dirichlet_vertex_constraint('grippers', domain=cloth,
                node_indices=torch_to_ektro(self.pin_ids.to(torch.int32), dtype=ek.int32),
                initial_targets=torch_to_ektro(self.positions[self.pin_ids], dtype=ek.vec3))
        self.body_constraints = []
        poses = self._q(self.collider_poses).cpu().numpy()
        for index, (mesh, moments, q) in enumerate(zip(self.colliders, self.moments, poses)):
            # These are controlled collision proxies, not a second rigid simulation.
            # Soft controls match the upstream one-way Vera coupling; no forces are
            # fed back to the primary solver. Proxy tracking error is measurable.
            mass = 10.
            initial = self._array(q[None], ek.vec3)
            body = builder.add_affine_bodies(f'collider_{index}', AffineBodySet(
                surface=AffineSurface(local_positions=self._array(mesh.points.numpy(), ek.vec3),
                    triangles=self._array(mesh.triangles.numpy(), ek.int32),
                    body_ids=self._array(np.zeros(len(mesh.points)), ek.int32),
                    contact_thickness=self._array(np.full(len(mesh.points), .0005), ek.float32)),
                motion_type='dynamic', initial_q=initial,
                mass_properties=AffineBodyMassProperties(mass=self._array([mass], ek.float32),
                    first_moment=self._array([mass*moments.first_moment], ek.vec3),
                    second_moment=self._array([mass*moments.second_moment], ek.mat33)),
                volume=self._array([moments.volume], ek.float32),
                shape_stiffness=self._array([10000.], ek.float32),
                contact_material=collider_material, collision_group=collider_group))
            self.body_constraints.append(builder.add_soft_transform_constraint(f'control_{index}', bodies=body,
                translation_strength=self.translation_strength, rotation_strength=self.rotation_strength,
                initial_target_q=initial))
        self.problem = builder.build()
        self.state = self.problem.create_state(bindings=IPCStateBindings(fem=TriangleFEMStateBinding(
            positions=torch_to_ektro(self.positions, dtype=ek.vec3),
            velocities=torch_to_ektro(self.velocities, dtype=ek.vec3), owner_token=self)))
        self.controls = self.problem.create_controls()
        self.solver = IPCSolver(self.problem, self.state, self.config)

    def set_pins(self, indices):
        if torch.equal(indices, self.pin_ids):
            return
        self.pin_ids = indices.clone()
        self.solver.close()
        self.solver = self.state = self.controls = self.problem = None
        self._compile()

    def step(self, dt, collider_poses, pins):
        import ektro as ek

        self.collider_poses.copy_(collider_poses)
        q = self._q(collider_poses)
        for index, handle in enumerate(self.body_constraints):
            self.controls.soft_transform(handle).set_target_q(torch_to_ektro(q[index:index+1], dtype=ek.vec3))
        if len(self.pin_ids):
            targets = torch.cat([target for _, target in pins])
            self.controls.dirichlet_vertex(self.pin_constraint).set_targets(torch_to_ektro(targets, dtype=ek.vec3))
        torch.cuda.synchronize(self.device)
        self.report = self.solver.step(dt=dt, controls=self.controls)
        if not self.report.state_committed:
            raise RuntimeError(f'IPC cloth step was not committed: {self.report}')
        ek.synchronize(self.device)

    def reset(self, positions):
        self.positions.copy_(positions)
        self.velocities.zero_()
        torch.cuda.synchronize(self.device)
        self.solver.reset()

    def close(self):
        self.solver.close()
        self.solver = self.state = self.controls = self.problem = None
        self.elasticity = self.bending = None
        self.positions = self.velocities = self.pin_ids = None
