"""Read canonical particle assets at their JSON/USD boundary."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ClothAsset:
    path: Path
    metadata: dict
    points: np.ndarray
    triangles: np.ndarray
    masses: np.ndarray
    radii: np.ndarray

    @classmethod
    def load(cls, path):
        from pxr import Usd, UsdGeom

        path = Path(path)
        metadata = json.loads(path.with_name('model_data.json').read_text())
        deformable = metadata['deformable']
        stage = Usd.Stage.Open(str(path))
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(deformable['mesh_prim_path']))
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        if (not np.all(counts == 3) or len(points) != deformable['particle_count']
                or len(counts) != deformable['face_count']):
            raise ValueError(f'Cloth topology differs from its sidecar: {path}')
        # Legacy cloth pins rest vertices. New garments identify the simulation mesh and may pin face order.
        rest_hash = deformable.get('rest_points_sha256')
        if rest_hash is None and deformable.get('simulation_mesh') != deformable['mesh_prim_path']:
            raise ValueError(f'Cloth simulation mesh differs from sidecar: {path}')
        if rest_hash and hashlib.sha256(points.astype('<f4').tobytes()).hexdigest() != rest_hash:
            raise ValueError(f'Cloth particle order/rest points differ from sidecar: {path}')
        face_hash = deformable.get('face_indices_sha256') or deformable.get('particle_order', {}).get('face_indices_sha256')
        if face_hash and hashlib.sha256(indices.astype('<i4').tobytes()).hexdigest() != face_hash:
            raise ValueError(f'Cloth face order differs from sidecar: {path}')
        primvars = UsdGeom.PrimvarsAPI(mesh.GetPrim())
        masses = np.asarray(primvars.GetPrimvar('mass').ComputeFlattened(), dtype=np.float32)
        radii = np.asarray(primvars.GetPrimvar('pscale').ComputeFlattened(), dtype=np.float32)
        if masses.shape != (len(points),) or radii.shape != (len(points),):
            raise ValueError(f'Cloth mass/radius primvars must describe every particle: {path}')
        return cls(path, metadata, points, indices.reshape(-1, 3), masses, radii)

    @property
    def mesh_suffix(self):
        return '/' + self.metadata['deformable']['mesh_prim_path'].split('/', 2)[2]
