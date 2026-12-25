"""GPU tensor geometry and masking for CameraMix3DGS."""
from __future__ import annotations

import torch


def tensor(value):
    if not isinstance(value, torch.Tensor):
        from isaaclab.utils.warp import ProxyArray
        if isinstance(value, ProxyArray):
            value = value.torch
    if not isinstance(value, torch.Tensor):
        raise TypeError("Camera buffers must be torch.Tensor or Isaac Lab ProxyArray")
    return value


def rotation_xyzw(quat):
    if not torch.isfinite(quat).all() or (quat.norm(dim=-1) < 1e-8).any():
        raise ValueError("Camera/scene quaternion must be finite and nonzero (xyzw)")
    x, y, z, w = (quat / quat.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), -1).reshape(*quat.shape[:-1], 3, 3)


def optical_rotation(quat_w_world):
    # Isaac Lab WORLD: forward +X, up +Z. gsplat/ROS: +Z forward, -Y up.
    basis = quat_w_world.new_tensor(((0., 0., 1.), (-1., 0., 0.), (0., -1., 0.)))
    return rotation_xyzw(quat_w_world) @ basis


def camera_rays(intrinsics, height, width):
    y, x = torch.meshgrid(torch.arange(height, device=intrinsics.device, dtype=intrinsics.dtype),
                          torch.arange(width, device=intrinsics.device, dtype=intrinsics.dtype), indexing="ij")
    pixels = torch.stack((x + .5, y + .5, torch.ones_like(x)), -1)
    return torch.einsum("nij,hwj->nhwi", torch.linalg.inv(intrinsics), pixels)


def foreground_mask(depth, rays, positions, rotations, origins, cfg, output):
    mask = torch.isfinite(depth) & (depth > cfg.near) & (depth < cfg.far)
    if cfg.foreground_ids is not None:
        ids = tensor(output[cfg.mask_field])
        if ids.shape != depth.shape or ids.dtype not in (torch.int32, torch.int64, torch.uint32):
            raise ValueError("Foreground segmentation must be an uncolorized integer NHW1 buffer")
        # torch.isin does not support uint32 on all supported torch versions.
        mask &= torch.isin(ids.to(torch.int64), torch.tensor(cfg.foreground_ids, device=ids.device))
    need_points = cfg.workspace_bounds is not None or cfg.floor_height is not None or (
        cfg.isolate_envs and len(origins) > 1)
    if not need_points:
        return mask
    safe_depth = torch.where(torch.isfinite(depth), depth, 0.)
    points = torch.einsum("nij,nhwj->nhwi", rotations, rays * safe_depth)
    local = points + (positions - origins)[:, None, None, :]
    if cfg.workspace_bounds is not None:
        lower, upper = local.new_tensor(cfg.workspace_bounds)
        mask &= ((local >= lower) & (local <= upper)).all(-1, keepdim=True)
    if cfg.floor_height is not None:
        mask &= local[..., 2:3] > cfg.floor_height + cfg.floor_tolerance
    if cfg.isolate_envs and len(origins) > 1:
        # Voronoi cell around each env origin, as in the original renderer.
        # Chunk neighbours to bound temporary image memory.
        for neighbours in origins.split(8):
            delta = neighbours[None, :, :2] - origins[:, None, :2]
            projection = torch.einsum("nhwc,nkc->nhwk", local[..., :2], delta)
            limit = delta.square().sum(-1)[:, None, None, :] * .5
            mask &= (projection <= limit + 1e-6).all(-1, keepdim=True)
    return mask


def compose(rgb, depth, mask, background, cfg, *, options=None, rays=None, positions=None,
            rotations=None, origins=None, rgba=None, use_matte=False):
    from roboevolve.scene.sensor.sensors.utils.sampling import srgb_to_linear, linear_to_srgb
    if options is None:
        from roboevolve.scene.sensor.sensors.utils.pipeline import render_options
        options = render_options({"depth_mode": "mixed", "depth_composite": {
            "enabled": cfg.depth_occlusion, "depth_tolerance": cfg.depth_tolerance,
            "min_background_alpha": cfg.min_background_alpha}})
    bg_depth, alpha = background["depth"], background["alpha"]
    valid = torch.isfinite(bg_depth) & (bg_depth > cfg.near) & (bg_depth < cfg.far) & torch.isfinite(alpha) & (alpha > 1e-6)
    depth_opts, shadows = options["depth_composite"], options["composite_shadows"]
    floor_depth = bg_height = None
    if rays is not None and (shadows["enabled"] or depth_opts["enabled"]):
        receiver = options["receiver"]
        normal = positions.new_tensor(receiver["normal"])
        point = positions.new_tensor(receiver["point"])+normal*shadows["floor_offset"]
        world_rays = torch.einsum("nij,nhwj->nhwi",rotations,rays)
        numerator = ((point+origins-positions)*normal).sum(-1)[:,None,None,None]
        denominator = (world_rays*normal).sum(-1,keepdim=True)
        floor_depth = torch.where(denominator.abs()>1e-7,numerator/denominator,torch.inf)
        bg_height = bg_depth*denominator-numerator
    on_receiver = torch.zeros_like(mask)
    if shadows["enabled"]:
        if rgba is None or rgba.dtype != torch.uint8 or rgba.shape != (*rgb.shape[:-1],4):
            raise ValueError("Shadow composition requires native straight uint8 RGBA")
        on_receiver = mask & (floor_depth > cfg.near) & torch.isfinite(floor_depth) & ((depth-floor_depth).abs() <= shadows["receiver_depth_tolerance"])
    mask = mask & ~on_receiver
    z_test = bg_depth
    confident = valid & (alpha >= depth_opts["min_background_alpha"])
    if floor_depth is not None:
        ground = confident & (floor_depth > cfg.near) & (floor_depth < cfg.far) & (bg_height.abs() <= depth_opts["floor_tolerance"])
        z_test = torch.where(ground,floor_depth,bg_depth)
    occluded = (mask & confident & (z_test+depth_opts["depth_tolerance"] < depth)) if depth_opts["enabled"] else torch.zeros_like(mask)
    foreground = mask & ~occluded
    shadow = torch.zeros_like(depth)
    if shadows["enabled"]:
        surface = valid & (alpha >= shadows["min_background_alpha"]) & (floor_depth > cfg.near) & (bg_height <= shadows["floor_tolerance"])
        shadow = torch.where(on_receiver & surface,rgba[...,3:].float()/255.,0.)
    if options["rgb_mode"] == "background":
        foreground = torch.zeros_like(foreground)
        shadow = torch.zeros_like(shadow)
    if shadows["enabled"]:
        mixed_rgb = linear_to_srgb(torch.where(foreground,srgb_to_linear(rgb),srgb_to_linear(background["rgb"])*(1-shadow)))
    else:
        mixed_rgb = torch.where(foreground,rgb,background["rgb"])
    if use_matte and options["rgb_mode"] == "composite":
        # Transparent RTX surfaces can contribute color without a depth hit.
        # Keep finite-depth workspace and occlusion decisions intact.
        coverage = rgba[..., 3:].float() / 255.
        transparent = torch.isposinf(depth) & (coverage > 0)
        color = torch.lerp(srgb_to_linear(background["rgb"]), srgb_to_linear(rgb), coverage)
        mixed_rgb = torch.where(transparent, linear_to_srgb(color), mixed_rgb)
    exported = torch.where(foreground,depth,0.)
    if options["depth_mode"] == "mixed":
        exported = torch.where(foreground,depth,torch.where(valid,bg_depth,0.))
    return {"rgb": mixed_rgb, "depth": exported, "foreground_mask": foreground,
            "background_occlusion_mask": occluded, "background_shadow_opacity": shadow}
