"""Legacy and current garment metadata for the same USD triangle."""
import hashlib
import json

import numpy as np
import pytest

from roboevolve.engine.physics.particles.assets import ClothAsset


@pytest.fixture
def load_cloth(tmp_path):
    pytest.importorskip("pxr.Usd")
    mesh = tmp_path / "object.usda"
    mesh.write_text("""#usda 1.0
def Mesh "Cloth" {
    point3f[] points = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    int[] faceVertexCounts = [3]
    int[] faceVertexIndices = [0, 1, 2]
    float[] primvars:mass = [1, 1, 1]
    float[] primvars:pscale = [0.01, 0.01, 0.01]
}
""")

    def load(**fields):
        data = {"mesh_prim_path": "/Cloth", "particle_count": 3, "face_count": 1, **fields}
        (tmp_path / "model_data.json").write_text(json.dumps({"deformable": data}))
        return ClothAsset.load(mesh)

    return load


def test_cloth_metadata(load_cloth):
    points = hashlib.sha256(np.eye(3, dtype="<f4").tobytes()).hexdigest()
    faces = hashlib.sha256(np.arange(3, dtype="<i4").tobytes()).hexdigest()
    legacy = load_cloth(rest_points_sha256=points)
    garment = load_cloth(simulation_mesh="/Cloth", particle_order={"face_indices_sha256": faces})
    np.testing.assert_array_equal(legacy.points, garment.points)
    np.testing.assert_array_equal(garment.triangles, [[0, 1, 2]])
    assert load_cloth(simulation_mesh="/Cloth").masses.shape == (3,)


@pytest.mark.parametrize("fields, error", [
    ({"rest_points_sha256": "wrong"}, "rest points"),
    ({"simulation_mesh": "/Other"}, "simulation mesh"),
    ({"simulation_mesh": "/Cloth", "face_count": 2}, "topology"),
    ({"simulation_mesh": "/Cloth", "face_indices_sha256": "wrong"}, "face order"),
    ({"simulation_mesh": "/Cloth", "particle_order": {"face_indices_sha256": "wrong"}}, "face order"),
])
def test_cloth_metadata_mismatch(load_cloth, fields, error):
    with pytest.raises(ValueError, match=error):
        load_cloth(**fields)
