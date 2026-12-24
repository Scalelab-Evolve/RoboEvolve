"""Standalone process. No Isaac Sim or Kit imports."""

import sys
from collections import OrderedDict
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import ovrtx
import ovstage
import warp as wp
from pxr import Usd, UsdGeom, UsdRender, Gf
from batch import VARS, configure_product, grid, render_products, selected_bindings, shared_images
from cuda_images import open_slots, publish
from geometry import GeometryWriter, body_inverse, prepare_geometry


def products_for(scene, cameras, batches, quality, extra_transmission_bounces=0, *, path_splitting=True):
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
        configure_product(pr.GetPrim(), quality, extra_transmission_bounces, path_splitting=path_splitting)
    return products


def bindings(scene, bodies, cameras, targets):
    nodes, ids, offset, inv = [], [], [], []
    cache = UsdGeom.XformCache(0)
    inverse = {}

    def world_inverse(prim):
        if prim not in inverse:
            inverse[prim] = cache.GetLocalToWorldTransform(prim).GetInverse()
        return inverse[prim]
    body_inverses = {}
    for path, row, affine in targets:
        node = scene.GetPrimAtPath(path)
        parent = scene.GetPrimAtPath(bodies[row])
        nodes.append(path)
        ids.append(row)
        if row not in body_inverses:
            body_inverses[row] = body_inverse(cache.GetLocalToWorldTransform(parent), affine_transforms=affine)
        offset.append(np.asarray(cache.GetLocalToWorldTransform(node) * body_inverses[row]))
        inv.append(np.asarray(world_inverse(node.GetParent())))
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
        inv.append(np.asarray(world_inverse(cam.GetPrim().GetParent())))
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
    (filename, bodies, cameras, batches, quality, extra_bounces, cache, fixed, surfaces,
     local, targets, handles, path_splitting) = conn.recv()
    images = None if handles else shared_images(int(sys.argv[2]), cameras)
    scene = Usd.Stage.Open(filename)
    products = products_for(scene, cameras, batches, quality, extra_bounces, path_splitting=path_splitting)
    prepare_geometry(scene, fixed, surfaces, local)
    nodes, ids, offset, inv = bindings(scene, bodies, cameras, targets)
    scene.GetRootLayer().Save()
    del scene
    Path(cache).mkdir(parents=True, exist_ok=True)
    renderer = ovrtx.Renderer(
        ovrtx.RendererConfig(active_cuda_gpus="0", cache_root_path=cache)
    )
    slots = open_slots(handles) if handles else None
    stage = ovstage.Stage("roboevolve")
    renderer.attach_ovstage(stage)
    ovstage.population.open_usd(stage, filename, ordinal=1)
    stage.advance_write_floor(1, ovstage.Scope.ALL).wait()
    paths = ovstage.PathDictionary(stage)
    geometry = GeometryWriter(stage, paths)
    # Keep a bounded cache of path lists for repeated environment groups.
    queries = OrderedDict()

    def release(item):
        query, path_list, *_ = item
        query.release().wait()
        paths.destroy_path_list(path_list)

    def binding(selected):
        key = None if selected is None else tuple(selected)
        if key not in queries:
            if len(queries) == 32:
                release(queries.popitem(last=False)[1])
            if selected is None:
                names, mapped, left, right = nodes, ids, offset, inv
            else:
                keep, mapped = selected_bindings(ids, selected, len(bodies), len(cameras))
                names = [nodes[i] for i in keep]
                left, right = offset[keep], inv[keep]
            path_list = paths.create_path_list_from_strings(names)
            queries[key] = stage.query_from_path_list(path_list), path_list, mapped, left, right
        queries.move_to_end(key)
        return queries[key]
    token = paths.intern_token("omni:xform")
    ordinal = 1
    product_paths = set(products)
    try:
        while True:
            transforms, poses, *updates = conn.recv()
            ordinal += 1
            world = np.concatenate((transforms, poses))
            query, _, mapped, left, right = binding(updates[1] if len(updates) > 1 else None)
            mat = left @ world[mapped].transpose(0, 2, 1) @ right
            data = wp.array(mat, dtype=wp.mat44d, device="cpu")
            stage.write_attribute(
                query, token, ordinal=ordinal, tensors=data, is_array=False
            ).wait()
            texture_changed = geometry.write(ordinal, updates[0]) if updates and updates[0] else False
            if texture_changed:
                geometry.refresh_products(ordinal, products, cameras)
            stage.advance_write_floor(ordinal, ovstage.Scope.ALL).wait()
            outputs = render_products(renderer, product_paths, ordinal, texture_changed=texture_changed)
            if slots:
                publish(outputs, slots)
            else:
                read(outputs, products, images)
            del outputs
            conn.send(ordinal)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        geometry.close()
        for item in queries.values():
            release(item)
        paths.destroy()
        renderer.detach_ovstage()
        stage.destroy()
        renderer.destroy()


if __name__ == "__main__":
    run(Connection(int(sys.argv[1])))
