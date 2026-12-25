"""Frame snapshots for OVStage. Used by both the bridge and standalone worker."""

import numpy as np


def body_inverse(transform, *, affine_transforms):
    """Remove only the part of the authored body transform supplied by the simulation."""
    if not affine_transforms:
        # Rigid poses replace translation and rotation. Keep inherited scale on the visual.
        transform = transform.RemoveScaleShear()
    return transform.GetInverse()


class GeometryWriter:
    """Resolve each dynamic prim once per resident stage and write at the pose ordinal."""

    def __init__(self, stage, paths):
        self.stage = stage
        self.paths = paths
        self.targets = {}
        self.textures = {}
        self.native_resolution = set()

    def _query(self, path):
        if path not in self.targets:
            names = self.paths.create_path_list_from_strings([path])
            try:
                query = self.stage.query_from_path_list(names)
            except Exception:
                self.paths.destroy_path_list(names)
                raise
            self.targets[path] = (query, names)
        return self.targets[path][0]

    def refresh_products(self, ordinal, products, cameras):
        """Invalidate tile history in the same OVStage publication as the new textures."""
        import ovstage

        request = np.array([ordinal], dtype=np.int32)
        for path, (indices, *_) in products.items():
            query = self._query(path)
            # Leave static scenes at their configured DLSS setting. Small digits on
            # the head camera need native resolution once a live display is present.
            if path not in self.native_resolution and any(
                cameras[i][0].endswith("/head_camera") for i in indices
            ):
                mode = np.array([self.paths.intern_token("rtxaa")], dtype=np.uint64)
                self.stage.write_attribute(
                    query, "omni:rtx:post:dlss:execMode", ordinal, tensors=mode, is_array=False,
                    semantic=ovstage.AttributeSemantic.TOKEN_ID,
                ).wait()
                self.native_resolution.add(path)
            self.stage.write_attribute(
                query, "omni:rtx:viewTile:renderHistoryReset:requestId", ordinal,
                tensors=request, is_array=False,
            ).wait()

    def _texture(self, query, path, key, ordinal, asset):
        import ovstage

        # AssetPath is one scalar holding two interned tokens, local to this OVStage.
        if self.textures.get((path, key)) == asset:
            return False
        tokens = np.asarray([self.paths.intern_token(s) if s else 0 for s in asset], dtype=np.uint64)
        tensor = ovstage.make_dltensor(
            tokens, dtype=ovstage.DLDataType(ovstage.DLDataTypeCode.kDLUInt, 64, 2),
            shape=[1], strides=[1],
        )
        self.stage.write_attribute(
            query, key, ordinal, tensors=tensor, is_array=False,
            semantic=ovstage.AttributeSemantic.ASSET_PATH_ID,
        ).wait()
        self.textures[path, key] = asset
        return True

    def write(self, ordinal, updates):
        """Write one snapshot and report whether any texture needs a fresh render."""
        import ovstage

        texture_changed = False
        for path, attributes in updates.items():
            query = self._query(path)
            for key, values in attributes.items():
                if key.startswith("inputs:"):
                    texture_changed |= self._texture(query, path, key, ordinal, values)
                    continue
                # A USD point3f[] is an array of vectors, not a scalar (N, 3) tensor.
                tensor = values
                if key in ("points", "normals"):
                    tensor = ovstage.make_dltensor(
                        values, dtype=ovstage.DLDataType(ovstage.DLDataTypeCode.kDLFloat, 32, 3),
                        shape=[len(values)], strides=[1],
                    )
                self.stage.write_attribute(query, key, ordinal, tensors=[tensor], is_array=True).wait()
        return texture_changed

    def close(self):
        for query, names in self.targets.values():
            query.release().wait()
            self.paths.destroy_path_list(names)
        self.targets.clear()
        self.textures.clear()
        self.native_resolution.clear()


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
    """Capture geometry and live USD texture inputs at the same time as the body poses."""

    def __init__(self, stage, geometries, object_paths):
        from pxr import Tf, Usd, UsdGeom
        from roboevolve.utils.usd_structure import Attribute, schema_paths, schema_prims

        self.layout = tuple(geometries)
        self.gprims = ()
        self.local = {}
        if hasattr(stage, "GetPseudoRoot"):
            root = stage.GetPseudoRoot()
            self.gprims = schema_paths(root, UsdGeom.Gprim)
            marker = Attribute("roboevolve:dynamicLocalMesh")
            self.local = {str(prim.GetPath()): UsdGeom.Mesh(prim) for prim in schema_prims(root, marker)
                          if prim.IsA(UsdGeom.Mesh) and prim.GetAttribute(marker.name).Get()}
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

        # Observe edits to this export's source stage, without polling all materials per frame.
        self.textures = {}
        self.listener = None
        if isinstance(stage, Usd.Stage):
            self.listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, self._changed, stage)

    def _changed(self, notice, stage):
        from itertools import chain
        from pxr import Sdf, UsdShade

        for path in chain(notice.GetChangedInfoOnlyPaths(), notice.GetResyncedPaths()):
            if not path.IsPropertyPath() or not path.name.startswith("inputs:"):
                continue
            attr = stage.GetAttributeAtPath(path)
            if not attr or attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                self.textures.pop(path, None)
                continue
            if UsdShade.ConnectableAPI(attr.GetPrim()):
                value = attr.Get()
                self.textures[path] = (value.path, value.resolvedPath) if value is not None else ("", "")

    @property
    def dynamic(self):
        return bool(self.layout or self.local or self.textures)

    def close(self):
        if self.listener is not None:
            self.listener.Revoke()
            self.listener = None
        self.textures.clear()

    def bind_transforms(self, bodies, *, affine_transforms):
        """Resolve nearest transform ancestors once for all local and Ray workers."""
        index = {path: row for row, path in enumerate(bodies)}
        self.bindings = []
        for path in self.gprims:
            if path in self.fixed or path in self.surfaces:
                continue
            parent = path
            while parent and parent not in index:
                parent = parent.rpartition("/")[0]
            if parent:
                self.bindings.append((path, index[parent], affine_transforms))

    def snapshot(self, frame, *, env_ids=None):
        from .._isaaclab.geometry import includes_env

        updates = {path: _surface(mesh, local=True) for path, mesh in self.local.items()
                   if includes_env(path, env_ids)}
        for path, (key, count) in self.fixed.items():
            if not includes_env(path, env_ids):
                continue
            points = _vectors(frame.geometry[key].detach().cpu().numpy(), path)
            if len(points) != count:
                raise ValueError(f"OVRTX fixed geometry {path} changed its vertex count")
            updates[path] = {"points": points}
        for path, mesh in self.surfaces.items():
            if includes_env(path, env_ids):
                updates[path] = _surface(mesh)
        # Retain the latest values for engines that skipped the frame of the edit.
        for prop, value in self.textures.items():
            path = str(prop.GetPrimPath())
            if includes_env(path, env_ids):
                updates.setdefault(path, {})[prop.name] = value
        return updates


def prepare_geometry(scene, fixed, surfaces, local=None):
    """Only modify the worker's export. Deformed positions already include world transforms."""
    from pxr import UsdGeom

    # Preserve local transforms and keep these meshes attached to their rigid parents.
    if local is None:
        local = (prim.GetPath() for prim in scene.Traverse() if prim.IsA(UsdGeom.Mesh)
                 and prim.GetAttribute("roboevolve:dynamicLocalMesh").Get())
    for path in local:
        mesh = UsdGeom.Mesh.Get(scene, path)
        mesh.GetExtentAttr().Block()
        mesh.GetNormalsAttr().Block()
        mesh.MakeVisible()
    for path in (*fixed, *surfaces):
        prim = scene.GetPrimAtPath(path)
        shape = UsdGeom.PointBased(prim)
        shape.ClearXformOpOrder()
        shape.SetResetXformStack(True)
        # Let RTX derive bounds and fixed-mesh normals from current vertices.
        shape.GetExtentAttr().Block()
        if path in fixed and prim.IsA(UsdGeom.Mesh):
            shape.GetNormalsAttr().Block()
            # OVStage reads defaults. Some garments store topology and indexed
            # UVs at a single USD time sample, while only points change in play.
            for attr in prim.GetAuthoredAttributes():
                if attr.GetName().startswith(("faceVertex", "primvars:")) and attr.GetNumTimeSamples() == 1:
                    if attr.Get() is None:
                        attr.Set(attr.Get(attr.GetTimeSamples()[0]))
        if path in surfaces:
            # Hidden frames publish empty topology; the next frame may fill it again.
            shape.MakeVisible()
