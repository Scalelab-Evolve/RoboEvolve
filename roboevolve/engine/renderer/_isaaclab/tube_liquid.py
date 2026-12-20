"""Render native tube cavities and the liquid drawn into a pipette tip."""

import numpy as np

LIQUID_COLOR = (0.30, 0.66, 0.90)
TUBE_WALL_ASSET = "objects/rigid/autobio_centrifuge_tube_1p5ml_body/0/object.usd"


def liquid_fill_geometry(meshplane, cavity, volume, *, normal=(0.0, 0.0, 1.0)):
    plane = meshplane.MeshPlane(cavity)
    plane.set_plane_normal(*normal)
    low, high, _ = plane.get_plane_distance_range()
    distance = plane.solve_plane_distance(volume, (low + high) / 2)
    liquid = plane.calculate_mesh(distance)
    # The native clip returns wetted walls and the open cut's ordered boundary.
    return (
        np.asarray(liquid.vertices),
        np.asarray(liquid.faces),
        np.asarray(liquid.boundary),
    )


def declare_liquid_fill(prim, stage, geometry, assets_root):
    from pxr import Gf, Usd, UsdGeom, UsdShade

    # Use the same preview material as the C2 wall. A stronger binding on
    # Visuals supersedes the 50 mL asset's textured MDL glass binding.
    wall_material = UsdShade.Material.Define(stage, prim.GetPath().AppendChild("LiquidTubeWallMaterial"))
    source = (assets_root / TUBE_WALL_ASSET).resolve()
    wall_material.GetPrim().GetReferences().AddReference(str(source), "/Asset/Material")
    visuals = prim.GetChild("Visuals")
    UsdShade.MaterialBindingAPI.Apply(visuals).Bind(wall_material, UsdShade.Tokens.strongerThanDescendants)
    shader, _, _ = wall_material.ComputeSurfaceSource()
    opacity = shader.GetInput("opacity").Get()
    for child in Usd.PrimRange(visuals):
        wall = UsdGeom.Gprim(child)
        if wall:
            wall.CreateDisplayOpacityAttr([opacity])

    points, walls, surface = geometry
    mesh = UsdGeom.Mesh.Define(stage, prim.GetPath().AppendChild("liquid_fill"))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    _write_mesh(mesh, points, walls, surface)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*LIQUID_COLOR)])


def _preview_material(prim, name, color, *, opacity, roughness, ior):
    from pxr import Gf, Sdf, UsdShade

    stage = prim.GetStage()
    material = UsdShade.Material.Define(stage, prim.GetParent().GetPath().AppendChild(name))
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(ior)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
    return material


def _bind_liquid(mesh):
    from pxr import Gf, Sdf, UsdShade

    # Use the kitchen oil's thin-wall transmission path for nested RTX
    # interfaces, with the index of water and a light blue transmission tint.
    material = _preview_material(
        mesh.GetPrim(),
        "SampleFluid",
        (0.075, 0.46, 0.72),
        opacity=0.55,
        roughness=0.08,
        ior=1.333,
    )
    optical = UsdShade.Shader.Define(
        mesh.GetPrim().GetStage(),
        material.GetPath().AppendChild("SolutionTransmission"),
    )
    optical.CreateImplementationSourceAttr("sourceAsset")
    optical.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
    optical.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
    optical.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.52, 0.86, 0.985))
    optical.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(1.333)
    optical.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
    optical.CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.043)
    optical.CreateOutput("out", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput("mdl").ConnectToSource(optical.ConnectableAPI(), "out")


def _bind_plastic(visual):
    from pxr import Sdf, Usd, UsdGeom

    _preview_material(
        visual,
        "ClearPlastic",
        (0.94, 0.95, 1.0),
        opacity=0.09,
        roughness=0.18,
        ior=1.43,
    )
    for child in Usd.PrimRange(visual):
        if child.IsA(UsdGeom.Gprim):
            UsdGeom.Gprim(child).CreateDisplayOpacityAttr().Set([0.09])
            child.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)


def _write_mesh(mesh, points, walls, surface):
    from pxr import Sdf, Vt

    prim = mesh.GetPrim()
    if not prim.HasAttribute("roboevolve:dynamicLocalMesh"):
        prim.CreateAttribute("roboevolve:dynamicLocalMesh", Sdf.ValueTypeNames.Bool).Set(True)
    coords = np.ascontiguousarray(points, dtype=np.float32)
    indices = np.concatenate((np.ravel(walls), surface)).astype(np.int32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(coords))
    mesh.GetFaceVertexCountsAttr().Set([3] * len(walls) + [len(surface)])
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))


def _inset_fill(points, surface):
    """Separate the render shell from the inner plastic without moving the free plane."""
    # The calibration comes from the very same wall triangles. Coincident
    # interfaces mask the blue side of the fill in RTX. Work in tube-local metres.
    gap = 0.00012
    vertices = np.array(points, dtype=float, copy=True)
    radius = np.linalg.norm(vertices[:, :2], axis=1).max()
    fraction = gap / radius
    boundary = vertices[surface]
    vertices[:, :2] *= 1 - fraction
    # A radial offset alone leaves the conical bottom touching at the apex.
    vertices[:, 2] += gap * np.maximum(0.0, 1 - vertices[:, 2] / 0.03)
    # Contract the cut polygon about its own centroid, including when tilted.
    vertices[surface] = boundary + fraction * (boundary.mean(axis=0) - boundary)
    return vertices


def declare_sample_fill(body, geometry):
    from pxr import UsdGeom

    _bind_plastic(body.GetChild("Visuals"))
    mesh = UsdGeom.Mesh.Define(body.GetStage(), body.GetPath().AppendChild("liquid_fill"))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    _bind_liquid(mesh)
    points, walls, surface = geometry
    _write_mesh(mesh, _inset_fill(points, surface), walls, surface)


def _tip_geometry():
    # Native 18-sided inner taper, radius 0.197 to 1.804 mm from z=-50
    # to -15.8 mm in tool_tip_pipette_tip. Stay inside the bore at both ends.
    n = 18
    theta = np.arange(n) * (2 * np.pi / n)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    bottom = np.column_stack((0.18 * circle, np.full(n, -49.9)))
    top = np.column_stack((1.49 * circle, np.full(n, -21.5)))
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.extend(((i, j, j + n), (i, j + n, i + n)))
    faces.extend((0, i + 1, i) for i in range(1, n - 1))
    return np.vstack((bottom, top)) * 0.001, np.array(faces), np.arange(n, 2 * n)


def configure_pipette(prim, stage, *, configure):
    from pxr import Usd, UsdGeom

    configure(prim, stage, collision_masks={}, disable_gravity=True)
    (tip,) = (child for child in Usd.PrimRange(prim) if child.GetName() == "tool_tip_pipette_tip")
    _bind_plastic(tip.GetChild("tool_tip_pipette_tip_visual_visual"))
    mesh = UsdGeom.Mesh.Define(stage, tip.GetPath().AppendChild("aspirated_liquid"))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    _bind_liquid(mesh)
    _write_mesh(mesh, *_tip_geometry())
    mesh.MakeInvisible()


class AspirationVisuals:
    """Render the solver's current clipped cavities in each body's local frame."""

    def __init__(self, world, env_id, samples):
        self.world = world
        self.env_id = env_id
        self.samples = samples
        self.tip = None
        self.previous = {}

    def _bind(self):
        from isaaclab.sim import get_current_stage
        from pxr import Usd, UsdGeom

        stage = get_current_stage()
        robot = self.world.robot_manager.get("pipette_arm").prim_paths[self.env_id]
        (fill,) = (p for p in Usd.PrimRange(stage.GetPrimAtPath(robot)) if p.GetName() == "aspirated_liquid")
        self.tip = UsdGeom.Mesh(fill)
        self.meshes = {}
        for identity, sample in self.samples.items():
            actor = sample if isinstance(sample, str) else sample.body
            path = self.world.actor_manager.get(actor).prim_paths[self.env_id]
            mesh = UsdGeom.Mesh.Get(stage, f"{path}/liquid_fill")
            if not mesh:
                mesh = UsdGeom.Mesh.Get(stage, f"{path}/RigidBody/liquid_fill")
            if not mesh:
                raise ValueError(f"Missing liquid mesh on {actor} at {path}")
            self.meshes[identity] = mesh

    def reset(self):
        if self.tip is not None:
            self.tip.MakeInvisible()
        self.previous.clear()

    def update(self, surfaces, rotation, origin, filled):
        from pxr import UsdGeom

        if self.tip is None:
            self._bind()
        visibility = UsdGeom.Tokens.inherited if filled else UsdGeom.Tokens.invisible
        if self.tip.GetVisibilityAttr().Get() != visibility:
            self.tip.GetVisibilityAttr().Set(visibility)
        for identity, (plane, dynamics, _, distance) in surfaces.items():
            normal = np.asarray(dynamics.normal)
            prior = self.previous.get(identity)
            # Skip sub-pixel numerical jitter of stationary neighbours.
            if (
                prior is not None
                and abs(prior[1] - distance) < 1e-6
                and np.linalg.norm(prior[0] - normal) < 1e-4
            ):
                continue
            clipped = plane.calculate_mesh(distance)
            points = np.asarray(clipped.vertices) @ rotation.T + origin
            surface = np.asarray(clipped.boundary)
            _write_mesh(
                self.meshes[identity],
                _inset_fill(points, surface),
                clipped.faces,
                surface,
            )
            self.previous[identity] = normal.copy(), distance


def configure_transmission(cfg):
    if cfg.render.get("backend") == "ovrtx":
        cfg.render.setdefault("extra_transmission_bounces", 4)
    if cfg.render.get("backend", "isaac_rtx") == "isaac_rtx":
        # As for the kitchen oil, rays must traverse both container walls
        # and the fluid. Preserve higher launch settings.
        cfg.render["enable_translucency"] = True
        cfg.render["split_glass"] = True
        cfg.render["max_bounces"] = max(8, cfg.render.get("max_bounces") or 0)
        settings = dict(cfg.render.get("carb_settings") or {})
        key = "/rtx/rtpt/maxSpecularAndTransmissionBounces"
        settings[key] = max(8, settings.get(key) or 0)
        cfg.render["carb_settings"] = settings
