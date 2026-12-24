"""Zero-D2H GPU Fabric mesh surface writer for Isaac RTX / Isaac Lab stages.

Pre-allocates fixed-capacity ``UsdGeom.Mesh`` prims on USD and streams dynamic
triangle meshes (vertices, vertex normals, and triangle indices) directly into
Omniverse Fabric GPU buffers via Warp ``fabricarrayarray``.

This module has no dependency on any physics backend (LambdaSim / Ektro / PhysX).
Callers supply batched GPU buffers (Torch tensors or Warp arrays) following the
compact range layout:

- ``vertices``: ``[V_cap, 3]`` float32 (local coordinates within ``bounds``)
- ``normals``: ``[V_cap, 3]`` float32
- ``indices``: ``[T_cap, 3]`` int32 (global vertex indices into ``vertices``)
- ``vertex_ranges``: ``[B, 2]`` int32 ``(start, end)`` per environment
- ``triangle_ranges``: ``[B, 2]`` int32 ``(start, end)`` per environment
- ``status``: ``[>=1]`` int32 (``status[0] == 0`` means valid batch)
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


DEFAULT_MAX_SURFACE_VERTS = 65536
DEFAULT_MAX_SURFACE_TRIS = 131072


def _normalize_bounds(bounds: Sequence[Sequence[float]] | None) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if bounds is None:
        return ((-1.0, -1.0, 0.0), (1.0, 1.0, 2.0))
    bmin = tuple(float(bounds[0][k]) for k in range(3))
    bmax = tuple(float(bounds[1][k]) for k in range(3))
    return bmin, bmax


def create_gpu_surface_mesh(
    stage: Any,
    path: str,
    *,
    max_verts: int = DEFAULT_MAX_SURFACE_VERTS,
    max_tris: int = DEFAULT_MAX_SURFACE_TRIS,
    material_path: str | None = None,
    material_prim: str | None = None,
    bounds: Sequence[Sequence[float]] | None = None,
    env_origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> Any:
    """Author a pre-allocated ``UsdGeom.Mesh`` suitable for GPU Fabric updates.

    Local vertex coordinates are stored shifted by ``-bounds[0]`` so every
    vertex lies in the strictly non-negative octant ``[0, bounds[1] - bounds[0]]``;
    the prim transform compensates by translating to ``env_origin + bounds[0]``.
    This works around an Omniverse Hydra/RTX Fabric GPU mesh BLAS refit bug that
    clips negative local coordinates after dynamic ``points`` updates.
    """
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    max_verts = int(max_verts)
    max_tris = int(max_tris)
    bmin, bmax = _normalize_bounds(bounds)
    origin = tuple(float(env_origin[k]) for k in range(3))
    extent_max = tuple(max(bmax[k] - bmin[k], 1.0e-3) for k in range(3))

    surface = UsdGeom.Mesh.Define(stage, path)
    surface.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    surface.ClearXformOpOrder()
    surface.SetResetXformStack(True)
    surface.AddTranslateOp().Set(
        Gf.Vec3d(origin[0] + bmin[0], origin[1] + bmin[1], origin[2] + bmin[2])
    )

    init_pts = np.zeros((max_verts, 3), dtype=np.float32)
    init_nrm = np.zeros((max_verts, 3), dtype=np.float32)
    init_nrm[:, 2] = 1.0
    init_counts = np.full((max_tris,), 3, dtype=np.int32)
    init_indices = np.zeros((3 * max_tris,), dtype=np.int32)

    surface.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(init_pts))
    surface.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(init_counts))
    surface.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(init_indices))
    # Omniverse Fabric GPU SelectPrims exposes vertex normals via primvars:normals
    # rather than the built-in UsdGeom.Mesh normals attribute.
    UsdGeom.PrimvarsAPI(surface).CreatePrimvar(
        "normals", Sdf.ValueTypeNames.Normal3fArray, UsdGeom.Tokens.vertex
    ).Set(Vt.Vec3fArray.FromNumpy(init_nrm))
    surface.CreateExtentAttr([Gf.Vec3f(0.0, 0.0, 0.0), Gf.Vec3f(*extent_max)])

    if material_path is not None and material_prim is not None:
        material_path_in_stage = path.rsplit("/", 1)[0] + "/material"
        material = UsdShade.Material.Define(stage, material_path_in_stage)
        material.GetPrim().GetReferences().AddReference(str(material_path), Sdf.Path(material_prim))
        UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)

    return surface


_SCATTER_KERNEL = None


def _get_scatter_kernel():
    global _SCATTER_KERNEL
    if _SCATTER_KERNEL is not None:
        return _SCATTER_KERNEL

    import warp as wp

    @wp.kernel
    def _scatter_batched_mesh_to_fabric(
        src_verts: wp.array(dtype=wp.vec3f),
        src_nrms: wp.array(dtype=wp.vec3f),
        src_tris: wp.array(dtype=wp.vec3i),
        v_ranges: wp.array(dtype=wp.vec2i),
        t_ranges: wp.array(dtype=wp.vec2i),
        batch_status: wp.array(dtype=wp.int32),
        row_to_env: wp.array(dtype=wp.int32),
        dst_pts: wp.fabricarrayarray(dtype=wp.vec3f),
        dst_nrm: wp.fabricarrayarray(dtype=wp.vec3f),
        dst_idx: wp.fabricarrayarray(dtype=wp.int32),
        max_verts: int,
        max_tris: int,
        local_shift: wp.vec3f,
    ):
        row, tid = wp.tid()
        env = row_to_env[row]
        pts = dst_pts[row]
        nrm = dst_nrm[row]
        idx = dst_idx[row]

        v0 = 0
        v1 = 0
        t0 = 0
        t1 = 0
        if batch_status[0] == 0:
            vr = v_ranges[env]
            tr = t_ranges[env]
            v0 = vr[0]
            v1 = vr[1]
            t0 = tr[0]
            t1 = tr[1]

        nv = wp.min(v1 - v0, max_verts)
        nt = wp.min(t1 - t0, max_tris)
        if nv <= 0 or nt <= 0:
            nv = 0
            nt = 0

        if tid < max_verts:
            if tid < nv:
                pts[tid] = src_verts[v0 + tid] + local_shift
                nrm[tid] = src_nrms[v0 + tid]
            else:
                pts[tid] = (src_verts[v0] + local_shift) if nv > 0 else wp.vec3f(0.0, 0.0, 0.0)
                nrm[tid] = wp.vec3f(0.0, 0.0, 1.0)

        if tid < max_tris:
            base = 3 * tid
            if tid < nt:
                tri = src_tris[t0 + tid]
                a = tri[0] - v0
                b = tri[1] - v0
                c = tri[2] - v0
                if a >= 0 and a < nv and b >= 0 and b < nv and c >= 0 and c < nv:
                    idx[base + 0] = a
                    idx[base + 1] = b
                    idx[base + 2] = c
                else:
                    idx[base + 0] = 0
                    idx[base + 1] = 0
                    idx[base + 2] = 0
            else:
                idx[base + 0] = 0
                idx[base + 1] = 0
                idx[base + 2] = 0

    _SCATTER_KERNEL = _scatter_batched_mesh_to_fabric
    return _SCATTER_KERNEL


class GpuFabricMeshWriter:
    """Stream batched GPU triangle meshes directly into Fabric ``UsdGeom.Mesh`` prims.

    Performs zero host-device synchronization and zero per-frame allocations in
    steady state once bound.
    """

    def __init__(
        self,
        stage: Any,
        mesh_paths: Sequence[str],
        *,
        max_verts: int = DEFAULT_MAX_SURFACE_VERTS,
        max_tris: int = DEFAULT_MAX_SURFACE_TRIS,
        bounds: Sequence[Sequence[float]] | None = None,
        device: str = "cuda:0",
        tag_namespace: str = "roboevolve:gpuSurfaceEnv",
    ) -> None:
        self._stage = stage
        self._mesh_paths = tuple(str(p) for p in mesh_paths)
        self._max_verts = int(max_verts)
        self._max_tris = int(max_tris)
        bmin, _ = _normalize_bounds(bounds)
        self._local_shift = tuple(-c for c in bmin)
        self._device = str(device)
        self._tag_attr = str(tag_namespace)
        self._bound = False

        self._rt_stage = None
        self._sel = None
        self._row_to_env_wp = None
        self._pts_fab = None
        self._nrm_fab = None
        self._idx_fab = None
        self._num_rows = 0
        self._stream = None
        self._shift_wp = None
        self._wp_cache: dict[tuple[int, int, int, int, int, int], tuple[Any, ...]] = {}

    def _bind(self) -> None:
        if self._bound:
            return
        import torch
        import usdrt
        import warp as wp
        from pxr import UsdUtils

        wp.init()
        stage_id = UsdUtils.StageCache.Get().GetId(self._stage).ToLongInt()
        rt_stage = usdrt.Usd.Stage.Attach(stage_id)

        # Ensure every target mesh prim exists in Fabric without forcing a global
        # SynchronizeToFabric() that would overwrite Kit camera/partition state.
        missing = [p for p in self._mesh_paths if not rt_stage.GetPrimAtPath(p).IsValid()]
        if missing:
            import omni.kit.app
            omni.kit.app.get_app().update()
            missing = [p for p in self._mesh_paths if not rt_stage.GetPrimAtPath(p).IsValid()]
            if missing:
                raise RuntimeError(f"Fabric prim(s) not populated for GPU surface meshes: {missing}")

        for env_id, path in enumerate(self._mesh_paths):
            prim = rt_stage.GetPrimAtPath(path)
            prim.CreateAttribute(self._tag_attr, usdrt.Sdf.ValueTypeNames.Int, custom=True).Set(int(env_id))

        sel = rt_stage.SelectPrims(
            require_attrs=[
                (usdrt.Sdf.ValueTypeNames.Point3fArray, "points", usdrt.Usd.Access.ReadWrite),
                (usdrt.Sdf.ValueTypeNames.IntArray, "faceVertexIndices", usdrt.Usd.Access.ReadWrite),
                (usdrt.Sdf.ValueTypeNames.Normal3fArray, "primvars:normals", usdrt.Usd.Access.ReadWrite),
                (usdrt.Sdf.ValueTypeNames.Int, self._tag_attr, usdrt.Usd.Access.Read),
            ],
            device=self._device,
        )
        count = int(sel.GetCount())
        if count != len(self._mesh_paths):
            raise RuntimeError(
                f"Expected {len(self._mesh_paths)} Fabric mesh prims for {self._tag_attr!r}, found {count}"
            )

        # One-time setup readback of Fabric bucket row -> env_id mapping.
        row_to_env_list = wp.fabricarray(sel, self._tag_attr).numpy().tolist()
        self._row_to_env_wp = wp.array(row_to_env_list, dtype=wp.int32, device=self._device)
        self._pts_fab = wp.fabricarrayarray(data=sel, attrib="points", dtype=wp.vec3f)
        self._nrm_fab = wp.fabricarrayarray(data=sel, attrib="primvars:normals", dtype=wp.vec3f)
        self._idx_fab = wp.fabricarrayarray(data=sel, attrib="faceVertexIndices", dtype=wp.int32)
        self._rt_stage = rt_stage
        self._sel = sel
        self._num_rows = count
        self._shift_wp = wp.vec3f(*self._local_shift)
        # Launch on the CUDA default stream so upstream PyTorch/Ektro GPU work
        # orders automatically without any host synchronization.
        self._stream = wp.stream_from_torch(torch.cuda.default_stream(self._device))
        self._bound = True

    def _as_wp_inputs(self, vertices, normals, indices, vertex_ranges, triangle_ranges, status):
        import warp as wp

        if isinstance(vertices, wp.array):
            return vertices, normals, indices, vertex_ranges, triangle_ranges, status

        key = (
            vertices.data_ptr(),
            normals.data_ptr(),
            indices.data_ptr(),
            vertex_ranges.data_ptr(),
            triangle_ranges.data_ptr(),
            status.data_ptr(),
        )
        cached = self._wp_cache.get(key)
        if cached is not None:
            return cached

        wrapped = (
            wp.from_torch(vertices, dtype=wp.vec3f),
            wp.from_torch(normals, dtype=wp.vec3f),
            wp.from_torch(indices, dtype=wp.vec3i),
            wp.from_torch(vertex_ranges, dtype=wp.vec2i),
            wp.from_torch(triangle_ranges, dtype=wp.vec2i),
            wp.from_torch(status, dtype=wp.int32),
        )
        # Keep only the latest steady-state buffer set to avoid retaining stale tensors.
        self._wp_cache.clear()
        self._wp_cache[key] = wrapped
        return wrapped

    def write_batch(
        self,
        *,
        vertices: Any,
        normals: Any,
        indices: Any,
        vertex_ranges: Any,
        triangle_ranges: Any,
        status: Any,
    ) -> None:
        """Scatter a batched GPU triangle mesh into Fabric without D2H."""
        import warp as wp

        if not self._mesh_paths:
            return
        if not self._bound:
            self._bind()

        v_wp, n_wp, i_wp, vr_wp, tr_wp, st_wp = self._as_wp_inputs(
            vertices, normals, indices, vertex_ranges, triangle_ranges, status
        )
        self._sel.PrepareForReuse()
        wp.launch(
            _get_scatter_kernel(),
            dim=(self._num_rows, max(self._max_verts, self._max_tris)),
            inputs=[
                v_wp,
                n_wp,
                i_wp,
                vr_wp,
                tr_wp,
                st_wp,
                self._row_to_env_wp,
                self._pts_fab,
                self._nrm_fab,
                self._idx_fab,
                self._max_verts,
                self._max_tris,
                self._shift_wp,
            ],
            device=self._device,
            stream=self._stream,
        )

    def close(self) -> None:
        self._wp_cache.clear()
        self._pts_fab = None
        self._nrm_fab = None
        self._idx_fab = None
        self._row_to_env_wp = None
        self._sel = None
        self._rt_stage = None
        self._stream = None
        self._bound = False
