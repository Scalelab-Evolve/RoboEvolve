"""Mode A surface meshes for the world's fixed-count DFSPH fluid declarations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ...physics.lambdasim.ektro_utils import ektro_to_torch, torch_to_ektro

if TYPE_CHECKING:
    from lambdasim.geometry import ParticleSurface
    from lambdasim.rendering.types import PBRMaterial


def fluid_material(usd_path, prim_path):
    """Read authored constant optical inputs; prefer the universal preview surface."""
    from pxr import Usd, UsdShade
    from lambdasim.rendering.types import PBRMaterial

    stage = Usd.Stage.Open(str(usd_path))
    mat = UsdShade.Material(stage.GetPrimAtPath(prim_path))
    if not mat:
        raise ValueError(f"No USD material at {usd_path}:{prim_path}")
    shaders = [mat.ComputeSurfaceSource(context)[0] for context in ("", "mdl")]
    if not any(shaders):
        raise ValueError(f"Unconnected USD surface at {usd_path}:{prim_path}")
    pbr = PBRMaterial(opacity_mode="transparent")
    for prop, names in {
        "albedo": ("diffuseColor", "diffuse_color_constant", "dye"),
        "roughness": ("roughness", "reflection_roughness_constant", "rough"),
        "ior": ("ior", "ior_value", "glass_ior"),
        "opacity": ("opacity", "opacity_constant", "cutout_opacity"),
        "metalness": ("metallic", "metallic_constant"),
    }.items():
        value = next((value for shader in shaders if shader for name in names
                      if (attr := shader.GetInput(name)) and (value := attr.Get()) is not None), None)
        if value is not None:
            setattr(pbr, prop, tuple(max(0.0, float(c)) for c in value) if prop == "albedo" else float(value))
    return pbr


def fluid_materials_for_envs(root, catalog, ids):
    """Load each distinct optical asset once, preserving environment order."""
    materials = {aid: fluid_material(root / catalog[aid]["usd"], catalog[aid]["prim_path"])
                 for aid in set(ids)}
    return tuple(materials[aid] for aid in ids)


@dataclass(frozen=True)
class FluidSurfaceBinding:
    path: str
    surface: ParticleSurface
    volume: float
    materials: tuple[PBRMaterial, ...]


def scene_with_fluid_surfaces(template, bindings, frame, env_id, origin):
    """Build a native scene for this revision without changing the cached static template."""
    import ektro as ek
    import torch
    from lambdasim.rendering.types import RenderGeometry, RenderRigidBodyGeometry

    geoms = list(template.base_geoms)
    materials = list(template.materials)
    ranges = dict(template.entity_geom_ranges)
    for binding in bindings:
        world_points = frame.geometry[f"env/{env_id}/{binding.path.lstrip('/')}"]
        points = torch_to_ektro(world_points.to(origin.device) - origin, dtype=ek.vec3, device=template.device)
        mesh = binding.surface.extract(points, binding.volume)
        if not mesh.indices.size:
            continue
        # Extractor buffers are borrowed until the next extract (including a
        # different env sharing the extractor); each resident scene owns its span.
        def owned_xyz(array, dtype):
            return ek.clone(array.view(dtype, shape=(array.size, 3)))

        ranges[binding.path] = (len(geoms), len(geoms) + 1)
        geoms.append(RenderGeometry(
            positions=owned_xyz(mesh.vertices, ek.float32),
            indices=owned_xyz(mesh.indices, ek.int32),
            normals=None if mesh.normals is None else owned_xyz(mesh.normals, ek.float32),
            material_id=len(materials),
        ))
        materials.append(binding.materials[env_id])

    if len(geoms) == len(template.base_geoms):
        return template
    poses = torch.zeros((len(geoms), 7), dtype=torch.float32, device=origin.device)
    poses[:, 6] = 1  # extracted vertices are already in environment-local space
    if template.base_geoms:
        poses[:len(template.base_geoms)].copy_(ektro_to_torch(template.rigid_transforms))
    transforms = torch_to_ektro(poses, device=template.device)
    ids = ek.array(list(range(len(geoms))), dtype=ek.uint32, device=template.device)
    return replace(template, base_geoms=geoms, materials=materials, entity_geom_ranges=ranges,
                   rigid_transforms=transforms, rigid_geoms=[RenderRigidBodyGeometry(ids, transforms)])
