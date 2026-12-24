"""Single-kernel directional FXAA for LambdaSim."""
from __future__ import annotations

import math
from typing import Any

import ektro as ek
import torch

from ...physics.lambdasim.ektro_utils import ektro_to_torch, solver_device, torch_to_ektro

__all__ = ["apply_fxaa_groups", "fxaa_rgb_ektro"]


@ek.func
def _abs_f(v: ek.float32) -> ek.float32:
    if v < 0.0:
        return -v
    return v


@ek.func
def _clamp_i(v: ek.int32, lo: ek.int32, hi: ek.int32) -> ek.int32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@ek.func
def _clamp_f(v: ek.float32, lo: ek.float32, hi: ek.float32) -> ek.float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@ek.func
def _luma_at(src: ek.array[ek.uint8], base: ek.int32, w: ek.int32, h: ek.int32, x: ek.int32, y: ek.int32) -> ek.float32:
    cx = _clamp_i(x, 0, w - 1)
    cy = _clamp_i(y, 0, h - 1)
    idx = (base + cy * w + cx) * 3
    r = ek.float32(src[idx])
    g = ek.float32(src[idx + 1])
    b = ek.float32(src[idx + 2])
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0


@ek.func
def _sample_luma(src: ek.array[ek.uint8], base: ek.int32, w: ek.int32, h: ek.int32, sx: ek.float32, sy: ek.float32) -> ek.float32:
    cx = _clamp_f(sx, 0.0, ek.float32(w - 1))
    cy = _clamp_f(sy, 0.0, ek.float32(h - 1))
    x0 = ek.int32(cx)
    y0 = ek.int32(cy)
    x1 = _clamp_i(x0 + 1, 0, w - 1)
    y1 = _clamp_i(y0 + 1, 0, h - 1)
    wx = cx - ek.float32(x0)
    wy = cy - ek.float32(y0)
    l00 = _luma_at(src, base, w, h, x0, y0)
    l01 = _luma_at(src, base, w, h, x1, y0)
    l10 = _luma_at(src, base, w, h, x0, y1)
    l11 = _luma_at(src, base, w, h, x1, y1)
    top = l00 * (1.0 - wx) + l01 * wx
    bot = l10 * (1.0 - wx) + l11 * wx
    return top * (1.0 - wy) + bot * wy


@ek.func
def _sample_channel(
    src: ek.array[ek.uint8],
    base: ek.int32,
    w: ek.int32,
    h: ek.int32,
    sx: ek.float32,
    sy: ek.float32,
    ch: ek.int32,
) -> ek.uint8:
    cx = _clamp_f(sx, 0.0, ek.float32(w - 1))
    cy = _clamp_f(sy, 0.0, ek.float32(h - 1))
    x0 = ek.int32(cx)
    y0 = ek.int32(cy)
    x1 = _clamp_i(x0 + 1, 0, w - 1)
    y1 = _clamp_i(y0 + 1, 0, h - 1)
    wx = cx - ek.float32(x0)
    wy = cy - ek.float32(y0)
    v00 = ek.float32(src[(base + y0 * w + x0) * 3 + ch])
    v01 = ek.float32(src[(base + y0 * w + x1) * 3 + ch])
    v10 = ek.float32(src[(base + y1 * w + x0) * 3 + ch])
    v11 = ek.float32(src[(base + y1 * w + x1) * 3 + ch])
    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    val = top * (1.0 - wy) + bot * wy
    val = _clamp_f(val + 0.5, 0.0, 255.0)
    return ek.uint8(ek.int32(val))


@ek.kernel
def _fxaa_rgb_kernel(
    src: ek.array[ek.uint8],
    dst: ek.array[ek.uint8],
    n_batch: ek.int32,
    h: ek.int32,
    w: ek.int32,
    edge_threshold: ek.float32,
    edge_threshold_min: ek.float32,
    span_max: ek.float32,
    span_steps: ek.int32,
    subpixel: ek.float32,
):
    tid = ek.tid()
    hw = h * w
    total = n_batch * hw
    if tid >= total:
        return

    b = tid // hw
    rem = tid - b * hw
    y = rem // w
    x = rem - y * w
    base = b * hw
    out_idx = tid * 3

    center = _luma_at(src, base, w, h, x, y)
    north = _luma_at(src, base, w, h, x, y - 1)
    south = _luma_at(src, base, w, h, x, y + 1)
    west = _luma_at(src, base, w, h, x - 1, y)
    east = _luma_at(src, base, w, h, x + 1, y)

    low = center
    if north < low:
        low = north
    if south < low:
        low = south
    if west < low:
        low = west
    if east < low:
        low = east

    high = center
    if north > high:
        high = north
    if south > high:
        high = south
    if west > high:
        high = west
    if east > high:
        high = east

    thresh = high * edge_threshold
    if edge_threshold_min > thresh:
        thresh = edge_threshold_min

    if (high - low) < thresh:
        dst[out_idx] = src[out_idx]
        dst[out_idx + 1] = src[out_idx + 1]
        dst[out_idx + 2] = src[out_idx + 2]
        return

    nw = _luma_at(src, base, w, h, x - 1, y - 1)
    ne = _luma_at(src, base, w, h, x + 1, y - 1)
    sw = _luma_at(src, base, w, h, x - 1, y + 1)
    se = _luma_at(src, base, w, h, x + 1, y + 1)

    horizontal = (
        2.0 * _abs_f(north + south - 2.0 * center)
        + _abs_f(nw + sw - 2.0 * west)
        + _abs_f(ne + se - 2.0 * east)
    )
    vertical = (
        2.0 * _abs_f(west + east - 2.0 * center)
        + _abs_f(nw + ne - 2.0 * north)
        + _abs_f(sw + se - 2.0 * south)
    )
    along_x = horizontal >= vertical

    negative = north if along_x else west
    positive = south if along_x else east
    toward_negative = _abs_f(negative - center) >= _abs_f(positive - center)
    neighbour = negative if toward_negative else positive

    average = (center + neighbour) * 0.5
    gradient = _abs_f(neighbour - center) * 0.25
    normal = -0.5 if toward_negative else 0.5

    xf = ek.float32(x)
    yf = ek.float32(y)
    edge_x = xf if along_x else (xf + normal)
    edge_y = (yf + normal) if along_x else yf

    step_x = 1.0 if along_x else 0.0
    step_y = 0.0 if along_x else 1.0

    # Negative direction walk
    dist_neg = span_max
    diff_neg = 0.0
    found_neg = False
    for s in range(1, span_steps + 1):
        if not found_neg:
            travel = ek.float32(s)
            if travel > span_max:
                travel = span_max
            delta = _sample_luma(src, base, w, h, edge_x - travel * step_x, edge_y - travel * step_y) - average
            if _abs_f(delta) >= gradient:
                dist_neg = travel
                diff_neg = delta
                found_neg = True

    # Positive direction walk
    dist_pos = span_max
    diff_pos = 0.0
    found_pos = False
    for s in range(1, span_steps + 1):
        if not found_pos:
            travel = ek.float32(s)
            if travel > span_max:
                travel = span_max
            delta = _sample_luma(src, base, w, h, edge_x + travel * step_x, edge_y + travel * step_y) - average
            if _abs_f(delta) >= gradient:
                dist_pos = travel
                diff_pos = delta
                found_pos = True

    closer_neg = dist_neg <= dist_pos
    diff = diff_neg if closer_neg else diff_pos
    found = found_neg if closer_neg else found_pos
    min_dist = dist_neg if closer_neg else dist_pos

    valid = found and ((diff < 0.0) != (center < average))
    shift = (0.5 - min_dist / (dist_neg + dist_pos)) if valid else 0.0

    neighbourhood = (2.0 * (north + south + west + east) + nw + ne + sw + se) / 12.0
    denom = high - low
    if denom < 1e-6:
        denom = 1e-6
    sub = _clamp_f(_abs_f(neighbourhood - center) / denom, 0.0, 1.0)
    s_smooth = sub * sub * (3.0 - 2.0 * sub)
    sub_shift = s_smooth * s_smooth * subpixel

    tangent_diff = _abs_f(east - west) if along_x else _abs_f(south - north)
    if tangent_diff > gradient and sub_shift > shift:
        shift = sub_shift
    if shift > 0.5:
        shift = 0.5
    shift = shift * normal * 2.0

    sample_x = xf if along_x else (xf + shift)
    sample_y = (yf + shift) if along_x else yf

    dst[out_idx] = _sample_channel(src, base, w, h, sample_x, sample_y, 0)
    dst[out_idx + 1] = _sample_channel(src, base, w, h, sample_x, sample_y, 1)
    dst[out_idx + 2] = _sample_channel(src, base, w, h, sample_x, sample_y, 2)


def fxaa_rgb_ektro(rgb: torch.Tensor, options: dict[str, Any]) -> torch.Tensor:
    """Apply directional edge FXAA in a single fused Ektro GPU kernel."""
    if not options.get("enabled", True) or options.get("method", "fxaa") == "none" or min(rgb.shape[1:3]) < 2:
        return rgb
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
        raise ValueError(f"fxaa_rgb_ektro expects uint8 [N, H, W, 3], got {tuple(rgb.shape)} {rgb.dtype}")

    src_t = rgb.contiguous()
    n, h, w, _ = src_t.shape
    span_max = float(options.get("span_max", 8.0))
    span_steps = max(1, int(math.ceil(span_max)))

    dev = solver_device(str(src_t.device))
    src_ek = torch_to_ektro(src_t.reshape(-1), dtype=ek.uint8, device=dev)
    dst_ek = ek.empty(src_ek.shape, dtype=ek.uint8, device=dev)
    ek.launch(
        _fxaa_rgb_kernel,
        dim=n * h * w,
        args=[
            src_ek,
            dst_ek,
            int(n),
            int(h),
            int(w),
            float(options.get("edge_threshold", 0.166)),
            float(options.get("edge_threshold_min", 0.0833)),
            span_max,
            span_steps,
            float(options.get("subpixel", 0.75)),
        ],
        device=dev,
    )
    return ektro_to_torch(dst_ek, device=src_t.device).reshape_as(src_t)


def apply_fxaa_groups(rgb: torch.Tensor, states: list[Any], groups: dict[Any, list[int]]) -> torch.Tensor:
    """Apply Ektro FXAA over camera_mix_3dgs env groups with a single-launch uniform fast path.

    When all envs share identical AA options (the common multi-background case), executes one
    fused kernel over the contiguous [N, H, W, 3] tensor instead of per-group gather/scatter.
    """
    all_aa = [states[eids[0]][1]["anti_aliasing"] for eids in groups.values()]
    total_grouped = sum(len(eids) for eids in groups.values())
    if (
        all_aa
        and total_grouped == rgb.shape[0]
        and all(opt == all_aa[0] for opt in all_aa[1:])
    ):
        aa_opt = all_aa[0]
        if aa_opt["method"] != "none" and aa_opt["enabled"]:
            return fxaa_rgb_ektro(rgb, aa_opt)
        return rgb

    out = rgb
    for env_ids in groups.values():
        aa_opt = states[env_ids[0]][1]["anti_aliasing"]
        if aa_opt["method"] != "none" and aa_opt["enabled"]:
            ids = torch.tensor(env_ids, device=rgb.device)
            out[ids] = fxaa_rgb_ektro(out[ids], aa_opt)
    return out
