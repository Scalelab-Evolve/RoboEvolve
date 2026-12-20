"""Frame snapshots for OVStage. Used by both the bridge and standalone worker."""

import numpy as np


class GeometryWriter:
    """Resolve each dynamic prim once per resident stage and write at the pose ordinal."""

    def __init__(self, stage, paths):
        self.stage = stage
        self.paths = paths
        self.targets = {}

    def write(self, ordinal, updates):
        import ovstage

        for path, attributes in updates.items():
            if path not in self.targets:
                names = self.paths.create_path_list_from_strings([path])
                try:
                    query = self.stage.query_from_path_list(names)
                except Exception:
                    self.paths.destroy_path_list(names)
                    raise
                self.targets[path] = (query, names)
            query, _ = self.targets[path]
            for key, values in attributes.items():
                # A USD point3f[] is an array of vectors, not a scalar (N, 3) tensor.
                tensor = values
                if key in ("points", "normals"):
                    tensor = ovstage.make_dltensor(
                        values, dtype=ovstage.DLDataType(ovstage.DLDataTypeCode.kDLFloat, 32, 3),
                        shape=[len(values)], strides=[1],
                    )
                self.stage.write_attribute(query, key, ordinal, tensors=[tensor], is_array=True).wait()

    def close(self):
        for query, names in self.targets.values():
            query.release().wait()
            self.paths.destroy_path_list(names)
        self.targets.clear()


def _vectors(values, path):
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(f"{path} requires finite (N, 3) coordinates")
    return np.ascontiguousarray(array)


def _surface(mesh, *, local=False):
    """Copy a complete USD triangle/polygon surface, including variable topology."""
    from pxr import UsdGeom

    path = str(mesh.GetPath())
    if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
        points = normals = np.empty((0, 3), dtype=np.float32)
        counts = indices = np.empty(0, dtype=np.int32)
    else:
        points = _vectors(mesh.GetPointsAttr().Get(), path)
        normals = None if local else _vectors(mesh.GetNormalsAttr().Get(), path)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        if not local and (len(normals) != len(points) or mesh.GetNormalsInterpolation() != UsdGeom.Tokens.vertex):
            raise ValueError(f"{path} requires one normal per vertex")
        if (counts.ndim != 1 or indices.ndim != 1 or np.any(counts < 3) or counts.sum() != len(indices)
                or np.any(indices < 0) or np.any(indices >= len(points))):
            raise ValueError(f"{path} has invalid face topology")
    result = dict(points=points, faceVertexCounts=counts, faceVertexIndices=indices)
    if not local:
        result["normals"] = normals
    return result


class GeometryInput:
    """Resolve fixed world-space point streams and render-only USD surfaces once per layout."""

    def __init__(self, stage, geometries, object_paths):
        from pxr import UsdGeom

        self.layout = tuple(geometries)
        self.local = {
            str(p.GetPath()): UsdGeom.Mesh(p) for p in stage.Traverse()
            if p.IsA(UsdGeom.Mesh) and p.GetAttribute("roboevolve:dynamicLocalMesh").Get()
        } if hasattr(stage, "Traverse") else {}
        self.fixed = {}
        self.surfaces = {}
        for key, count in self.layout:
            path = object_paths.get(key, key)
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsA(UsdGeom.PointBased):
                raise ValueError(f"OVRTX geometry {key!r} requires a USD PointBased prim at {path}")
            relation = prim.GetRelationship("roboevolve:renderSurface")
            if relation:
                target, = relation.GetTargets()
                mesh = UsdGeom.Mesh.Get(stage, target)
                if not mesh or not mesh.GetResetXformStack():
                    raise ValueError(f"OVRTX expects world-space mesh at {target}")
                self.surfaces[str(target)] = mesh
            else:
                values = UsdGeom.PointBased(prim).GetPointsAttr().Get()
                if values is None or len(values) != count:
                    raise ValueError(f"OVRTX fixed geometry {path} expects {count} authored points")
                self.fixed[path] = (key, count)
        if len(self.fixed) + len(self.surfaces) != len(self.layout) or self.fixed.keys() & self.surfaces.keys():
            raise ValueError("Each OVRTX geometry needs a distinct USD destination")

    def snapshot(self, frame):
        updates = {path: _surface(mesh, local=True) for path, mesh in self.local.items()}
        for path, (key, count) in self.fixed.items():
            points = _vectors(frame.geometry[key].detach().cpu().numpy(), path)
            if len(points) != count:
                raise ValueError(f"OVRTX fixed geometry {path} changed its vertex count")
            updates[path] = {"points": points}
        for path, mesh in self.surfaces.items():
            updates[path] = _surface(mesh)
        return updates


def prepare_geometry(scene, fixed, surfaces):
    """Only modify the worker's export. Deformed positions already include world transforms."""
    from pxr import UsdGeom

    # Preserve local transforms and keep these meshes attached to their rigid parents.
    for prim in scene.Traverse():
        if prim.IsA(UsdGeom.Mesh) and prim.GetAttribute("roboevolve:dynamicLocalMesh").Get():
            mesh = UsdGeom.Mesh(prim)
            mesh.GetExtentAttr().Clear()
            mesh.GetNormalsAttr().Clear()
            mesh.MakeVisible()
    for path in (*fixed, *surfaces):
        prim = scene.GetPrimAtPath(path)
        shape = UsdGeom.PointBased(prim)
        shape.ClearXformOpOrder()
        shape.SetResetXformStack(True)
        # Let RTX derive bounds and fixed-mesh normals from current vertices.
        shape.GetExtentAttr().Clear()
        if path in fixed and prim.IsA(UsdGeom.Mesh):
            shape.GetNormalsAttr().Clear()
        if path in surfaces:
            # Hidden frames publish empty topology; the next frame may fill it again.
            shape.MakeVisible()
