"""Scene-owned finite RTX matte receivers; never collision or physics objects."""
import numpy as np


def create_receivers(stage, root_path, env_origins, receiver, options):
    from pxr import Sdf, UsdGeom
    # This is a scene edit boundary, not an observation conversion.
    origins = env_origins.detach().cpu().numpy()
    normal = np.asarray(receiver["normal"], dtype=float)
    center = np.asarray(receiver["point"], dtype=float) + normal * options["floor_offset"]
    helper = np.eye(3)[np.argmin(np.abs(normal))]
    x = np.cross(helper, normal); x /= np.linalg.norm(x)
    y = np.cross(normal, x)
    size = np.asarray(receiver["size"]) * .5 + options["receiver_margin"]
    corners = np.asarray([[-1,-1],[1,-1],[1,1],[-1,1]]) * size
    points = center + corners[:, :1]*x + corners[:, 1:]*y
    for index, origin in enumerate(origins):
        mesh = UsdGeom.Mesh.Define(stage, f"{root_path}/ShadowReceiver_{index}")
        # Placement belongs to env space, independent of the source PLY Xform.
        mesh.SetResetXformStack(True)
        mesh.CreatePointsAttr((points + origin).tolist())
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([(0.5, 0.5, 0.5)])
        for name in ("isMatteObject", "doNotCastShadows"):
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(name, Sdf.ValueTypeNames.Bool).Set(True)
