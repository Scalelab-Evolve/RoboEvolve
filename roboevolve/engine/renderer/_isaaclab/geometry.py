"""Publish common world-space points to USD before the viewport render pump."""


def includes_env(path, env_ids):
    """Keep shared geometry and unknown layouts. Only omit other Isaac clone roots."""
    if env_ids is None:
        return True
    _, marker, suffix = path.partition("/envs/env_")
    row = suffix.partition("/")[0]
    return not marker or not row.isdecimal() or int(row) in env_ids


class USDGeometryWriter:
    def __init__(self, stage):
        self.stage = stage
        self.attributes = {}
        self.surfaces = {}

    def write(self, frame, *, env_ids=None):
        from pxr import UsdGeom, Vt

        frame.ready.wait()
        for path, points in frame.geometry.items():
            if not includes_env(path, env_ids):
                continue
            if path not in self.attributes:
                prim = self.stage.GetPrimAtPath(path)
                geometry = UsdGeom.Xformable(prim)
                geometry.ClearXformOpOrder()
                geometry.SetResetXformStack(True)
                self.attributes[path] = prim.GetAttribute('points')
                spacing = prim.GetCustomDataByKey('fluid_particle_spacing')
                if spacing is not None:
                    from .fluid_surface import LiquidSurfaceWriter
                    bounds = prim.GetCustomDataByKey('fluid_surface_bounds')
                    self.surfaces[path] = LiquidSurfaceWriter(self.stage, path.rsplit('/', 1)[0]+'/surface', spacing, bounds)
            self.attributes[path].Set(Vt.Vec3fArray.FromNumpy(points.detach().cpu().numpy()))
            if path in self.surfaces:
                self.surfaces[path].write(points.detach())


def create_fluid_points(stage, path, *, count, diameter, material_path, material_prim, surface_bounds=None):
    """Declare RTX points once; subsequent geometry arrives through the fabric."""
    from pxr import Sdf, UsdGeom, UsdShade, Vt
    import numpy as np

    points = UsdGeom.Points.Define(stage, path)
    points.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.zeros((count, 3), dtype=np.float32)))
    points.CreateWidthsAttr([diameter])
    points.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    material_path_in_stage = path.rsplit('/', 1)[0]+'/material'
    material = UsdShade.Material.Define(stage, material_path_in_stage)
    material.GetPrim().GetReferences().AddReference(str(material_path), Sdf.Path(material_prim))
    UsdShade.MaterialBindingAPI.Apply(points.GetPrim()).Bind(material)
    points.GetPrim().SetCustomDataByKey("fluid_particle_spacing", diameter)
    if surface_bounds is not None:
        points.GetPrim().SetCustomDataByKey("fluid_surface_bounds", Vt.Vec3fArray(surface_bounds))
    points.MakeInvisible()
    surface = UsdGeom.Mesh.Define(stage, path.rsplit("/", 1)[0]+"/surface")
    points.GetPrim().CreateRelationship("roboevolve:renderSurface").SetTargets([surface.GetPath()])
    surface.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    surface.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    surface.CreatePointsAttr([])
    surface.CreateFaceVertexCountsAttr([])
    surface.CreateFaceVertexIndicesAttr([])
    surface.CreateNormalsAttr([])
    surface.SetResetXformStack(True)
    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)
