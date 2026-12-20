"""Standalone process. No Isaac Sim or Kit imports."""

import sys
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import ovrtx
import ovstage
import warp as wp
from pxr import Usd, UsdGeom, UsdRender, Gf
from batch import configure_product, grid, shared_images
from geometry import GeometryWriter, prepare_geometry

VARS = {
    "rgb": "LdrColor",
    "rgba": "LdrColor",
    "depth": "DistanceToImagePlaneSD",
    "distance_to_image_plane": "DistanceToImagePlaneSD",
    "distance_to_camera": "DistanceToCameraSD",
}


def products_for(scene, cameras, batches, quality, extra_transmission_bounces=0):
    scene.RemovePrim("/Render")
    products = {}
    for i, indices in enumerate(batches):
        name = f"/Render/P{i}"
        pr = UsdRender.Product.Define(scene, name)
        pr.CreateCameraRel().SetTargets([cameras[k][0] for k in indices])
        width, height, _ = cameras[indices[0]][1]
        rows, cols = grid(len(indices))
        pr.CreateResolutionAttr().Set(Gf.Vec2i(width * cols, height * rows))
        sources = sorted({VARS[key] for k in indices for key in cameras[k][2]})
        for source in sources:
            var = UsdRender.Var.Define(scene, name + "/" + source)
            var.CreateSourceNameAttr().Set(source)
        pr.CreateOrderedVarsRel().SetTargets([name + "/" + v for v in sources])
        products[name] = (indices, width, height, cols, sources)
        configure_product(pr.GetPrim(), quality, extra_transmission_bounces)
    return products


def bindings(scene, bodies, cameras, world_points=()):
    nodes, ids, offset, inv = [], [], [], []
    index = {path: k for k, path in enumerate(bodies)}
    for node in scene.Traverse():
        if not node.IsA(UsdGeom.Gprim):
            continue
        if str(node.GetPath()) in world_points:
            continue
        parent = node
        while parent and str(parent.GetPath()) not in index:
            parent = parent.GetParent()
        if not parent:
            continue
        xf = UsdGeom.Xformable(node)
        nodes.append(str(node.GetPath()))
        ids.append(index[str(parent.GetPath())])
        offset.append(
            np.asarray(
                xf.ComputeLocalToWorldTransform(0)
                * UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0).GetInverse()
            )
        )
        inv.append(np.asarray(xf.ComputeParentToWorldTransform(0).GetInverse()))
    for k, (path, (width, height, intr), _) in enumerate(cameras):
        cam = UsdGeom.Camera(scene.GetPrimAtPath(path))
        fx, fy, cx, cy = intr[0], intr[4], intr[2], intr[5]
        focal = cam.GetFocalLengthAttr().Get()
        cam.GetHorizontalApertureAttr().Set(width * focal / fx)
        cam.GetVerticalApertureAttr().Set(height * focal / fy)
        cam.GetHorizontalApertureOffsetAttr().Set((width / 2 - cx) * focal / fx)
        cam.GetVerticalApertureOffsetAttr().Set((cy - height / 2) * focal / fy)
        nodes.append(path)
        ids.append(len(bodies) + k)
        offset.append(np.eye(4))
        inv.append(np.asarray(cam.ComputeParentToWorldTransform(0).GetInverse()))
    return nodes, np.asarray(ids), np.asarray(offset), np.asarray(inv)


def read(outputs, products, images):
    for name, (indices, w, h, cols, sources) in products.items():
        frame = outputs[name].frames[-1]
        for source in sources:
            with frame.render_vars[name + "/" + source].map(
                device=ovrtx.Device.CPU
            ) as mapped:
                array = np.from_dlpack(mapped)
                if source != "LdrColor":
                    array = array.view(np.float32).reshape(-1, w * cols, 1)
                for n, k in enumerate(indices):
                    y, x = divmod(n, cols)
                    tile = array[y * h : (y + 1) * h, x * w : (x + 1) * w]
                    for key in images[k]:
                        if VARS[key] == source and not (
                            key == "rgb" and "rgba" in images[k]
                        ):
                            images[k][key][:] = tile[:, :, :3] if key == "rgb" else tile
                del tile, array


def run(conn):
    filename, bodies, cameras, batches, quality, extra_bounces, cache, fixed, surfaces = conn.recv()
    images = shared_images(int(sys.argv[2]), cameras)
    scene = Usd.Stage.Open(filename)
    products = products_for(scene, cameras, batches, quality, extra_bounces)
    prepare_geometry(scene, fixed, surfaces)
    nodes, ids, offset, inv = bindings(scene, bodies, cameras, set(fixed + surfaces))
    scene.GetRootLayer().Save()
    del scene
    Path(cache).mkdir(parents=True, exist_ok=True)
    renderer = ovrtx.Renderer(
        ovrtx.RendererConfig(active_cuda_gpus="0", cache_root_path=cache)
    )
    stage = ovstage.Stage("roboevolve")
    renderer.attach_ovstage(stage)
    ovstage.population.open_usd(stage, filename, ordinal=1)
    stage.advance_write_floor(1, ovstage.Scope.ALL).wait()
    paths = ovstage.PathDictionary(stage)
    geometry = GeometryWriter(stage, paths)
    path_list = paths.create_path_list_from_strings(nodes)
    query = stage.query_from_path_list(path_list)
    token = paths.intern_token("omni:xform")
    ordinal = 1
    try:
        while True:
            transforms, poses, *updates = conn.recv()
            ordinal += 1
            world = np.concatenate((transforms, poses))
            mat = offset @ world[ids].transpose(0, 2, 1) @ inv
            data = wp.array(mat, dtype=wp.mat44d, device="cpu")
            stage.write_attribute(
                query, token, ordinal=ordinal, tensors=data, is_array=False
            ).wait()
            if updates:
                geometry.write(ordinal, updates[0])
            stage.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
            read(
                renderer.step(set(products), 1 / 30, ordinal=ordinal), products, images
            )
            conn.send(ordinal)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        geometry.close()
        query.release().wait()
        paths.destroy_path_list(path_list)
        paths.destroy()
        renderer.detach_ovstage()
        stage.destroy()
        renderer.destroy()


if __name__ == "__main__":
    run(Connection(int(sys.argv[1])))
