"""Import authored rigid visuals once, in the coordinate frames published by Fabric."""
from __future__ import annotations

import io
from copy import copy
from threading import Lock

import mujoco as mj
import numpy as np
from PIL import Image
from pxr import Ar, Gf, UsdGeom, UsdLux, UsdShade
from scipy.spatial.transform import Rotation

from roboevolve.utils.usd_structure import schema_prims

# The Python EGL binding initializes a process-global display on first use.
_context_creation = Lock()


def _triangles(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    sizes = np.maximum(counts - 2, 0)
    owners = np.repeat(np.arange(len(counts)), sizes)
    first = (np.cumsum(counts) - counts)[owners]
    offsets = np.arange(len(owners)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    corners = np.column_stack((first, first + offsets + 1, first + offsets + 2))
    return corners, owners


def _mesh_parts(prim):
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get())
    corners, owners = _triangles(mesh)
    if not len(corners):
        return
    if mesh.GetOrientationAttr().Get() == 'leftHanded':
        corners = corners[:, ::-1]
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())[corners]
    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar('st')
    uv = uv_faces = None
    if st and st.HasValue():
        uv = np.asarray(st.ComputeFlattened())
        if st.GetInterpolation() == 'faceVarying':
            uv_faces = corners
        elif st.GetInterpolation() in ('vertex', 'varying'):
            uv_faces = faces
    subsets = UsdShade.MaterialBindingAPI(prim).GetMaterialBindSubsets()
    assignments = np.zeros(len(mesh.GetFaceVertexCountsAttr().Get()), dtype=np.int32)
    for index, subset in enumerate(subsets, 1):
        assignments[np.asarray(subset.GetIndicesAttr().Get(), dtype=int)] = index
    labels = assignments[owners]
    prims = [prim, *(subset.GetPrim() for subset in subsets)]
    for label in np.unique(labels):
        selected = labels == label
        vertices, indices = np.unique(faces[selected], return_inverse=True)
        yield points[vertices], indices.reshape(-1, 3), uv, (
            uv_faces[selected] if uv_faces is not None else None), prims[label]


def _primitive(prim):
    """Tessellate common USD shapes so authored nonuniform scale also applies."""
    import trimesh

    kind = prim.GetTypeName()
    def attr(name):
        return prim.GetAttribute(name).Get()
    if kind == 'Cube':
        mesh = trimesh.creation.box(extents=[attr('size')] * 3)
    elif kind == 'Sphere':
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=attr('radius'))
    elif kind == 'Plane':
        x, y = attr('width') / 2, attr('length') / 2
        mesh = trimesh.Trimesh([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]], [[0, 1, 2], [0, 2, 3]])
    elif kind in ('Cylinder', 'Cone', 'Capsule'):
        mesh = getattr(trimesh.creation, kind.lower())(radius=attr('radius'), height=attr('height'))
        if kind == 'Cone':
            mesh.apply_translation([0, 0, -attr('height') / 2])
    else:
        raise ValueError(f"MuJoCo camera does not support visible {kind} at {prim.GetPath()}")
    points = np.asarray(mesh.vertices)
    if prim.HasAttribute('axis'):
        axis = str(attr('axis'))
        if axis != 'Z':
            points = np.roll(points, 1 if axis == 'X' else 2, axis=1)
    return points, np.asarray(mesh.faces), None, None, prim


def _input(shader, name, default=None):
    inp = shader.GetInput(name)
    value = inp.Get() if inp else None
    return default if value is None else value


def _connected_texture(shader, name):
    inp = shader.GetInput(name)
    if inp:
        for source in inp.GetConnectedSources()[0]:
            asset = source.source.GetPrim().GetAttribute('inputs:file')
            if asset:
                return asset.Get()


def _material(prim, gprim, uv, usd_textures=False):
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    color = gprim.GetDisplayColorAttr().Get()
    opacity = gprim.GetDisplayOpacityAttr().Get()
    rgb = color[0] if color else (.5, .5, .5)
    texture = None
    emission = 0.
    if material:
        for child in schema_prims(material.GetPrim(), UsdShade.Shader):
            shader = UsdShade.Shader(child)
            for key in ('diffuseColor', 'diffuse_color_constant'):
                rgb = _input(shader, key, rgb)
                texture = _connected_texture(shader, key) or texture
            image = _input(shader, 'diffuse_texture')
            texture = image or texture
            if not usd_textures or uv is None:
                continue
            if image:
                uv = uv * _input(shader, 'texture_scale', (1., 1.)) + _input(shader, 'texture_translate', (0., 0.))
                rgb = _input(shader, 'diffuse_tint', (1., 1., 1.))
                break
            if not texture:
                # MuJoCo has one RGB map. Use emissive-only artwork for displays.
                texture = _connected_texture(shader, 'emissiveColor')
                emission = float(bool(texture))
            if texture:
                # Connected USD colors replace the fallback. MuJoCo multiplies it.
                rgb = (1., 1., 1.)
                break
    rgb = np.clip(rgb, 0, 1)
    srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    return (*srgb, float(opacity[0]) if opacity else 1.), texture, uv, emission


def _read_texture(asset):
    path = asset.resolvedPath or asset.path
    resolved = Ar.GetResolver().Resolve(path)
    handle = Ar.GetResolver().OpenAsset(resolved) if resolved else None
    if handle is None:
        raise ValueError(f"Could not resolve USD diffuse texture {path}")
    with Image.open(io.BytesIO(handle.GetBuffer())) as image:
        return image.convert("RGB")


def _texture(spec, asset, textures, usd_textures=False):
    path = asset.resolvedPath or asset.path
    if path not in textures:
        pixels = np.asarray(_read_texture(asset))
        if usd_textures:
            # USD st starts at the lower left. PIL provides rows from the top.
            pixels = pixels[::-1]
        name = f'texture{len(textures)}'
        spec.add_texture(name=name, type=mj.mjtTexture.mjTEXTURE_2D, width=pixels.shape[1],
                         height=pixels.shape[0], nchannel=3, data=pixels.ravel())
        textures[path] = name
    return textures[path]


def _add_mesh(spec, body, prim, matrix, part, textures, materials, index, usd_textures):
    points, faces, uv, uv_faces, binding = part
    if not len(faces):
        return
    points = points @ matrix[:3, :3].T + matrix[:3, 3]
    if np.linalg.det(matrix[:3, :3]) < 0:
        faces = faces[:, ::-1]
        if uv_faces is not None:
            uv_faces = uv_faces[:, ::-1]
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    points -= center
    scale = np.ptp(points, axis=0).max()
    if scale < 1.e-8:
        return
    if len(points) < 4 or np.linalg.matrix_rank(points, tol=scale * 1.e-7) < 3:
        # The compiler requires a 3D hull even for a purely visual flat face.
        support = np.eye(3) * max(scale * .001, .0001)
        points = np.vstack((points, support, -support))
    rgba, texture, uv, emission = _material(binding, UsdGeom.Gprim(prim), uv, usd_textures)
    texture_name = None
    if texture and uv_faces is not None:
        texture_name = _texture(spec, texture, textures, usd_textures)
    elif texture and usd_textures:
        # Some robot links use a solid color map without authored UVs.
        try:
            colors = _read_texture(texture).getcolors(maxcolors=1)
        except (OSError, ValueError):
            colors = None
        if colors:
            rgba = (*(np.asarray(colors[0][1]) / 255.), rgba[3])
    key = rgba, texture_name, emission
    if key not in materials:
        material = spec.add_material(name=f'material{len(materials)}', rgba=rgba, emission=emission)
        if texture_name:
            material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = texture_name
        materials[key] = material.name
    uv_args = {'usertexcoord': uv.ravel(), 'userfacetexcoord': uv_faces.ravel()} if texture_name else {}
    name = f'mesh{index}'
    spec.add_mesh(name=name, uservert=points.ravel(), userface=faces.ravel(), maxhullvert=40,
                  inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL, **uv_args)
    body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name, pos=center, material=materials[key],
                  contype=0, conaffinity=0)


class VisualScene:
    """One compiled model per clone prototype, shared by cameras and environment rows."""

    def __init__(self, stage, env_root, env_roots, layout, *, usd_textures=False):
        spec = mj.MjSpec()
        spec.worldbody.add_camera(name="sensor", ipd=0.)
        cache = UsdGeom.XformCache()
        self.links = []
        bodies = {}
        roots = set(env_roots)
        ids = set(layout.transform_ids)
        textures, materials = {}, {}
        parts = 0
        for prim in schema_prims(stage.GetPseudoRoot(), (UsdLux.LightAPI, UsdGeom.Gprim),
                                 proxies=True, exclude=roots - {env_root}):
            if prim.HasAPI(UsdLux.LightAPI) and UsdGeom.Imageable(prim).ComputeVisibility() != 'invisible':
                light = UsdLux.LightAPI(prim)
                intensity = light.GetIntensityAttr().Get() * 2 ** light.GetExposureAttr().Get()
                # Classic OpenGL has bounded light coefficients. Map the authored
                # linear intensity and color into that range for this preview.
                color = np.array(light.GetColorAttr().Get()) * (intensity / (1000 + intensity))
                if prim.IsA(UsdLux.DomeLight):
                    spec.visual.headlight.ambient = np.clip(color, 0, 1)
                elif prim.IsA(UsdLux.DistantLight):
                    direction = -np.asarray(cache.GetLocalToWorldTransform(prim))[2, :3]
                    spec.worldbody.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, dir=direction,
                                             diffuse=color, castshadow=False)
            if not prim.IsA(UsdGeom.Gprim):
                continue
            visual = UsdGeom.Imageable(prim)
            if visual.ComputeVisibility() == 'invisible' or visual.ComputePurpose() not in ('default', 'render'):
                continue
            ancestor = prim
            while ancestor and str(ancestor.GetPath()) not in ids and str(ancestor.GetPath()) != env_root:
                ancestor = ancestor.GetParent()
            matrix = np.asarray(cache.GetLocalToWorldTransform(prim)).T
            body = spec.worldbody
            if ancestor:
                link = str(ancestor.GetPath())
                if link not in bodies:
                    bind = cache.GetLocalToWorldTransform(ancestor)
                    quat = Gf.Transform(bind).GetRotation().GetQuat()
                    rigid = np.eye(4)
                    rigid[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
                    rigid[:3, 3] = bind.ExtractTranslation()
                    body = spec.worldbody.add_body(name=f'link{len(bodies)}', mocap=True)
                    bodies[link] = (body, np.linalg.inv(rigid))
                    self.links.append(link)
                body, inverse = bodies[link]
                matrix = inverse @ matrix
            meshes = _mesh_parts(prim) if prim.IsA(UsdGeom.Mesh) else [_primitive(prim)]
            for part in meshes:
                _add_mesh(spec, body, prim, matrix, part, textures, materials, parts, usd_textures)
                parts += 1
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        self.contexts = {}

    def copy_for_worker(self):
        scene = copy(self)
        scene.model = copy(self.model)
        scene.data = mj.MjData(scene.model)
        scene.contexts = {}
        return scene

    def renderer(self, width, height):
        key = (width, height)
        if key not in self.contexts:
            self.model.vis.global_.offwidth = width
            self.model.vis.global_.offheight = height
            with _context_creation:
                self.contexts[key] = mj.Renderer(self.model, width=width, height=height,
                                                 max_geom=max(100, self.model.ngeom + 16))
        return self.contexts[key]

    def close(self):
        for renderer in self.contexts.values():
            renderer.close()
        self.contexts.clear()
