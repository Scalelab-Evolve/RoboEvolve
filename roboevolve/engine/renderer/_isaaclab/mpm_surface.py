"""Publish a render-only Newton liquid surface to RTX cameras."""

import numpy as np
import torch


def _dispersed(points, voxel_size):
    """Avoid saturating the sparse leaf hash before Newton checks its capacity."""
    # A bucket spans 2x2x2 leaf blocks. Allow a halo of three leaves per
    # side for kernel support and smoothing. Bound the worst-case expansion
    # to 256 * 8**3 leaves, even for thousands of disconnected droplets.
    buckets = torch.floor(points / (16 * voxel_size)).long()
    # Pack signed coordinates for a single GPU sort instead of row-wise unique.
    keys = (buckets[:, 0] << 42) | ((buckets[:, 1] & 0x1fffff) << 21) | (buckets[:, 2] & 0x1fffff)
    return torch.unique(keys).numel() > 256


class MPMSurface:
    def __init__(self, stage, paths, system, color, *, material):
        from newton import geometry
        from pxr import Gf, Sdf, UsdGeom, UsdShade

        self.system = system
        self.revisions = [-1] * len(paths)
        cooking_oil = material == "medium_viscosity_amber"
        self.fallback_frames = 0
        # Isaac Sim also ships Newton builds without the sparse surface extractor.
        self.extractor = geometry.ParticleSurface(
            # Use Newton's reusable workspace, never its unbounded exact allocation.
            max_grid_cells=1 << 20,
            # Limit expansion into the glass while retaining sparse films and droplets.
            voxel_size=.0009, kernel_radius=(2.5 if cooking_oil else 3.5) * system.spacing,
            threshold=.185 if cooking_oil else .4,
            anisotropic=True, anisotropy_ratio=3. if cooking_oil else 2., anisotropy_min_neighbors=8,
            anisotropy_strength=.60 if cooking_oil else .25,
            field_smooth_iterations=1 if cooking_oil else 2, field_smooth_radius=1 if cooking_oil else 2,
            mesh_smooth_iterations=6 if cooking_oil else 3, mesh_smooth_lambda=.5, device=str(system.origins.device),
        ) if hasattr(geometry, "ParticleSurface") else None
        self.meshes = []
        for path in paths:
            mesh = UsdGeom.Mesh.Define(stage, path.rsplit('/', 1)[0] + '/surface')
            # A resident renderer needs the changing surface, not the invisible particle proxy.
            proxy = stage.GetPrimAtPath(path)
            if proxy:
                proxy.CreateRelationship("roboevolve:renderSurface").SetTargets([mesh.GetPath()])
            mesh.SetResetXformStack(True)
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateDoubleSidedAttr(True)
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            mesh.CreateFaceVertexCountsAttr([])
            mesh.CreateFaceVertexIndicesAttr([])
            mesh.CreatePointsAttr([])
            mesh.CreateNormalsAttr([])
            material = UsdShade.Material.Define(stage, str(mesh.GetPath()) + '/Material')
            shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Preview')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.10 if cooking_oil else .08)
            shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(.86 if cooking_oil else .65)
            shader.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.47 if cooking_oil else 1.33)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            if cooking_oil:
                # Give RTX a transmissive amber surface for rays that pass through the jug.
                optical = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('OilTransmission'))
                optical.CreateImplementationSourceAttr('sourceAsset')
                optical.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'), 'mdl')
                optical.SetSourceAssetSubIdentifier('OmniGlass', 'mdl')
                optical.CreateInput('glass_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.985, .72, .24))
                optical.CreateInput('glass_ior', Sdf.ValueTypeNames.Float).Set(1.46)
                # A closed surface needs path-length dependent absorption (depth in metres).
                optical.CreateInput('thin_walled', Sdf.ValueTypeNames.Bool).Set(False)
                optical.CreateInput('depth', Sdf.ValueTypeNames.Float).Set(.025)
                optical.CreateInput('frosting_roughness', Sdf.ValueTypeNames.Float).Set(.09)
                optical.CreateOutput('out', Sdf.ValueTypeNames.Token)
                material.CreateSurfaceOutput('mdl').ConnectToSource(optical.ConnectableAPI(), 'out')
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            self.meshes.append(mesh)

    def attach(self, engine):
        # Both paths may be used at the same simulation revision.
        capture = engine._prepare_capture
        render = engine._render_frame

        def before_capture(env_ids=None):
            self.update(env_ids)
            return capture(env_ids=env_ids)

        def before_render():
            self.update()
            return render()

        if capture is not None:
            engine._prepare_capture = before_capture
        if render is not None:
            engine._render_frame = before_render

    def _surface(self, points):
        import warp as wp

        if self.extractor is not None and not _dispersed(points, self.extractor.voxel_size):
            radii = points.new_full((len(points),), self.system.spacing / 2)
            result = self.extractor.extract(wp.from_torch(points, dtype=wp.vec3), wp.from_torch(radii))
            try:
                vertices, indices, normals = result.to_arrays()
            except ValueError as exc:
                if "max_grid_cells" not in str(exc):
                    raise
            else:
                if vertices is None or indices is None or not indices.size:
                    return None
                return wp.to_torch(vertices), wp.to_torch(indices).reshape(-1, 3), wp.to_torch(normals)

        # Bound the render grid for a spill independently of particle travel.
        # All active particles still enter the field. Physics and checks use
        # the original particle buffers throughout.
        from .fluid_surface import liquid_mesh

        self.fallback_frames += 1
        return liquid_mesh(points, self.system.spacing)

    def update(self, env_ids=None):
        import warp as wp
        from pxr import Vt

        rows = range(len(self.meshes)) if env_ids is None else env_ids
        pending = [row for row in rows if self.revisions[row] != self.system.revision]
        if not pending:
            return
        positions = self.system.positions
        flags = self.system.flags
        for env in pending:
            mesh = self.meshes[env]
            active = (flags[env] != 0) & positions[env].isfinite().all(dim=-1)
            points = positions[env, active].contiguous()
            if not len(points):
                mesh.MakeInvisible()
                continue
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(points.device))):
                result = self._surface(points)
                if result is None or not result[1].numel():
                    mesh.MakeInvisible()
                    continue
                vertices, indices, normals = result
                vertices = (vertices + self.system.origins[env]).cpu().numpy()
                triangles = indices.to(torch.int32).cpu().numpy().reshape(-1)
                normal_values = normals.cpu().numpy()
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
            mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(triangles))
            mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(triangles) // 3, 3, np.int32)))
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normal_values))
            mesh.MakeVisible()
        for env in pending:
            self.revisions[env] = self.system.revision
