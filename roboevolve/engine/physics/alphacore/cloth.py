"""VeraFiber XPBD using authored constraints and one-way rigid mesh contacts.

The iteration schedule uses the public kernels in ro_alphacore-ektro
4aee0a3, solver/vera_fiber/vera_fiber_solver.py. Both self and rigid contacts
are solved; the upstream standalone step selects only one of those paths.
"""
import torch

from .arrays import ektro_to_torch, torch_to_ektro
from .dependencies import configure_dependencies
from ..particles.system import transform_points


class VeraCloth:
    def __init__(self, asset, positions, colliders, collider_poses, *, device, options):
        configure_dependencies()
        import ektro as ek
        import alphacore_ektro as ace
        from lambdasim.geometry import Mesh
        from lambdasim.scene.builder import Builder
        from lambdasim.solvers.solver_verafiber import SolverVeraFiber

        self.device = device
        self.colliders = colliders
        self.collider_points = tuple(mesh.points.to(positions) for mesh in colliders)
        builder = Builder()
        metadata = asset.metadata
        builder.add_solid_usd(str(asset.path.parent/metadata['geometry_usd']),
            constraint_usd=str(asset.path.parent/metadata['deformable']['constraint_usd']),
            geometry_prim_path=metadata['geometry_prim_path'],
            constraint_prim_path=metadata['constraint_prim_path'], time_code_mode='default',
            apply_up_axis_from_stage=False, collect_scene_prims=False)
        labels = []
        for index, (mesh, pose) in enumerate(zip(colliders, collider_poses)):
            label = f'collider_{index}'
            points = transform_points(mesh.points.to(positions), pose).cpu().numpy()
            builder.add_shape_mesh(-1, mesh=Mesh(points, mesh.triangles.numpy().reshape(-1)), label=label)
            labels.append(label)
        self.model, self.data = builder.finalize(device=device, env_num=1, primvar_map={})
        self.adapter = SolverVeraFiber(self.model, device=device, core='xpbd',
                                      collider_labels=labels or None, **options)
        self.adapter.initialize(self.data)
        self.native = self.adapter.runtime.verafiber_solver
        self.positions = ektro_to_torch(self.native.solid_data.Position)
        self.velocities = ektro_to_torch(self.native.solid_data.Velocity)
        self.predicted = ektro_to_torch(self.native.solid_data.PrdP)
        self.mass = ektro_to_torch(self.native.solid_data.Mass)
        self.rest_mass = self.mass.clone()
        self.pin_ids = torch.empty(0, dtype=torch.long, device=device)
        if colliders:
            self.native.collider_BVH = ace.accel_struct.data_types.BVHData.create(
                self.native.ColliderGeo, device=device)
            self.collider_previous = ektro_to_torch(self.native.collider_P)
            self.collider_current = ektro_to_torch(self.native.collider_PrdP)
            self.collider_current.copy_(self.collider_previous)
        self.contact_buffers = {
            True: self.native.sorted_contact_data,
            False: ace.collision.data_types.ContactBufferData.create(1024000, device=device),
        }
        self.reset(positions)

    def set_pins(self, indices):
        self.mass.copy_(self.rest_mass)
        self.mass[indices] = 0.
        self.pin_ids = indices

    def reset(self, positions):
        self.positions.copy_(positions)
        self.predicted.copy_(positions)
        self.velocities.zero_()
        self.native.solid_data.Force.memset_zero()
        self.native.constraint_data.Lambda.memset_zero()
        torch.cuda.synchronize(self.device)

    def step(self, dt, collider_poses, pins):
        import ektro as ek
        from solver.vera_fiber.vera_fiber_solver import vera_fiber_prepare_step, update_pos_and_vel

        native = self.native
        pin_buffers = [(torch_to_ektro(ids, dtype=ek.int64), torch_to_ektro(targets, dtype=ek.vec3))
                       for ids, targets in pins if len(ids)]
        if self.colliders:
            self.collider_previous.copy_(self.collider_current)
            self.collider_current.copy_(torch.cat([transform_points(points, pose)
                for points, pose in zip(self.collider_points, collider_poses)]))
        torch.cuda.synchronize(self.device)
        native.constraint_data.Lambda.memset_zero()
        ek.launch(vera_fiber_prepare_step, args=[native.solid_data, native.gravity, dt],
                  dim=len(self.positions), device=self.device)
        self._pin(pin_buffers)
        interval = max(1, native.constraint_iterations // max(1, native.collision_passes))
        for iteration in range(native.constraint_iterations):
            native.constraint_project(dt)
            if self.colliders:
                self._collide(dt, rigid=True, refresh=iteration % interval == 0)
            if native.enable_self_collision:
                self._collide(dt, rigid=False, refresh=iteration % interval == 0)
            self._pin(pin_buffers)
        ek.launch(update_pos_and_vel, args=[native.solid_data, dt],
                  dim=len(self.positions), device=self.device)
        ek.synchronize(self.device)

    def _pin(self, pins):
        import ektro as ek
        from .cloth_kernels import pin_positions

        for ids, targets in pins:
            ek.launch(pin_positions, args=[self.native.solid_data.PrdP, ids, targets],
                      dim=len(ids), device=self.device)

    def _collide(self, dt, *, rigid, refresh):
        import alphacore_ektro as ace

        native = self.native
        if refresh:
            native.cloth_BVH.build(native.solid_data.Position, native.solid_data.PrdP,
                                   device=self.device, update_hierarchy=True)
            if rigid:
                native.collider_BVH.build(native.collider_P, native.collider_PrdP,
                                          device=self.device, update_hierarchy=True)
                ace.collision.find_triangle_pairs_with_geo(native.cloth_BVH, native.collider_BVH,
                                                           native.triangle_pair_data, device=self.device)
                count = ace.collision.find_vf_ee_contacts_with_geo(native.cloth_BVH, native.collider_BVH,
                    native.triangle_pair_data, native.contact_data,
                    this_P=native.solid_data.Position, this_PrdP=native.solid_data.PrdP,
                    other_P=native.collider_P, other_PrdP=native.collider_PrdP, device=self.device)
            else:
                ace.collision.find_triangle_pairs(native.cloth_BVH, native.triangle_pair_data, device=self.device)
                count = ace.collision.find_vf_ee_contacts(native.cloth_BVH, native.triangle_pair_data,
                    native.contact_data, P=native.solid_data.Position, PrdP=native.solid_data.PrdP,
                    ee_ccd_mode=ace.collision.data_types.EECCDMode.FLIP, device=self.device)
            if count == -1:
                raise RuntimeError('VeraFiber contact buffer overflow')
            ace.collision.sort_contact_buffer(native.contact_data, self.contact_buffers[rigid],
                                             native.contact_sort_data, device=self.device)
            native.pbd_collision_resolve_data.ContactTangentLambdaWorld.memset_zero()
        if rigid:
            ace.collision.pbd_collision_resolve_with_friction(native.solid_data.Position,
                native.solid_data.PrdP, native.point_radius, self.contact_buffers[rigid],
                native.pbd_collision_resolve_data, iterations=native.collision_response_iterations,
                relaxation=native.collision_relaxation, dt=dt, device=self.device,
                other_pos=native.collider_P, other_prdp=native.collider_PrdP)
        else:
            ace.collision.pbd_collision_resolve_jacobi(native.solid_data.PrdP, native.point_radius,
                self.contact_buffers[rigid], native.pbd_collision_resolve_data,
                native.collision_response_iterations, native.collision_relaxation, device=self.device)

    def close(self):
        self.adapter.close()
        self.contact_buffers.clear()
        self.collider_points = ()
        self.native = self.adapter = self.model = self.data = None
        self.positions = self.velocities = self.predicted = self.mass = None
        self.rest_mass = self.pin_ids = None
        if self.colliders:
            self.collider_previous = self.collider_current = None
