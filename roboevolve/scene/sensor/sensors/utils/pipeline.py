"""Validated rendering controls shared by Background and CameraMix3DGS.

Shadow/depth defaults and RTX settings follow the original Gaussian renderer.
"""
from __future__ import annotations
from copy import deepcopy
import math


def render_options(raw=None):
    """Normalize once at the public config boundary; reject misspelled options."""
    defaults = dict(max_points=300000, seed=0, gaussian_scale=1., opacity=1.,
        background_color=(255, 255, 255), render_supersampling=1, composite_supersampling=1,
        exclusion_boxes=(), rgb_mode="composite", depth_mode="task",
        depth_composite={}, composite_shadows={}, anti_aliasing={},
        lighting=None, cache_background=True, packed=False, render_batch_size=0,
        receiver={"point": (0., 0., 0.), "normal": (0., 0., 1.), "size": (6., 6.)})
    raw = deepcopy(dict(raw or {}))
    if set(raw) - defaults.keys():
        raise ValueError(f"Unknown Gaussian render options: {sorted(set(raw)-defaults.keys())}")
    result = {**defaults, **raw}
    if type(result["render_batch_size"]) is not int or result["render_batch_size"] < 0:
        raise ValueError("render_batch_size must be a nonnegative integer (0 means all views)")
    for key in ("cache_background", "packed"):
        if type(result[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in ("render_supersampling", "composite_supersampling"):
        if type(result[key]) is not int or not 1 <= result[key] <= 4:
            raise ValueError(f"{key} must be an integer in [1,4]")
    if type(result["max_points"]) is not int or result["max_points"] == 0 or result["max_points"] < -1:
        raise ValueError("max_points must be -1 or positive")
    if type(result["seed"]) is not int or result["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for key in ("gaussian_scale", "opacity"):
        if not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    color = tuple(result["background_color"])
    if len(color) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in color):
        raise ValueError("background_color must be three uint8 values")
    result["background_color"] = color
    if result["rgb_mode"] not in {"composite", "background"} or result["depth_mode"] not in {"task", "mixed"}:
        raise ValueError("rgb_mode must be composite/background; depth_mode must be task/mixed")
    for key, base in (("depth_composite", DEFAULT_DEPTH_OPTIONS), ("composite_shadows", DEFAULT_SHADOW_OPTIONS)):
        supplied = result[key]
        if not isinstance(supplied, dict) or set(supplied) - base.keys():
            raise ValueError(f"Invalid {key} options")
        opts = {**base, **supplied}
        for name, value in opts.items():
            if name in {"enabled", "denoise"}:
                if type(value) is not bool:
                    raise ValueError(f"{key}.{name} must be boolean")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key}.{name} must be finite")
            elif name != "floor_offset" and value < 0:
                raise ValueError(f"{key}.{name} must be nonnegative")
        if not 0 < opts["min_background_alpha"] <= 1:
            raise ValueError(f"{key}.min_background_alpha must be in (0,1]")
        if key == "composite_shadows":
            for name in ("samples_per_pixel", "max_accumulated_samples"):
                if type(opts[name]) is not int or opts[name] <= 0:
                    raise ValueError(f"{key}.{name} must be a positive integer")
            if opts["max_accumulated_samples"] < opts["samples_per_pixel"]:
                raise ValueError("max_accumulated_samples must be >= samples_per_pixel")
        result[key] = opts
    result["anti_aliasing"] = antialiasing_options(result["anti_aliasing"])
    if result["lighting"] is not None:
        from roboevolve.scene.sensor.sensors.utils.lighting import lighting_options, validate_lighting_profile
        lighting = result["lighting"]
        if not isinstance(lighting,dict) or set(lighting)-{"profile","options","target","randomize","seed"}:
            raise ValueError("lighting accepts profile, options, target, randomize, seed")
        validate_lighting_profile(lighting.get("profile"))
        # All envs in a World share this background; linked rigs preserve native batch capture.
        light_opts = {"composite_render_isolation":"linked", **lighting.get("options",{})}
        if light_opts["composite_render_isolation"] != "linked":
            raise ValueError("CameraMix3DGS uses linked lighting to preserve native camera batches")
        normalized_lights = lighting_options({"lighting":light_opts})
        lighting["options"] = light_opts
        target = tuple(lighting.get("target",(0.,0.,.8)))
        if len(target) != 3 or not all(math.isfinite(v) for v in target):
            raise ValueError("lighting.target must be a finite env-local XYZ point")
        lighting["target"] = target
        if type(lighting.get("randomize",False)) is not bool or type(lighting.get("seed",0)) is not int:
            raise ValueError("lighting randomize/seed types are invalid")
        if normalized_lights is None:
            result["lighting"] = None
    receiver = result["receiver"]
    if not isinstance(receiver, dict) or set(receiver) != {"point", "normal", "size"}:
        raise ValueError("receiver requires point, normal, size in the env-local frame")
    for name, length in (("point", 3), ("normal", 3), ("size", 2)):
        value = tuple(receiver[name])
        if len(value) != length or not all(math.isfinite(v) for v in value):
            raise ValueError(f"Invalid receiver.{name}")
        receiver[name] = value
    if abs(sum(v*v for v in receiver["normal"])-1.) > 1e-5 or min(receiver["size"]) <= 0:
        raise ValueError("receiver normal must be unit length and size positive")
    for box in result["exclusion_boxes"]:
        if set(box) - {"center", "size", "yaw_degrees"} or not {"center", "size"} <= set(box):
            raise ValueError("exclusion_boxes require center, size and optional yaw_degrees")
        if any(len(box[key]) != 3 or not all(math.isfinite(v) for v in box[key]) for key in ("center", "size")):
            raise ValueError("Invalid Gaussian exclusion box")
        if min(box["size"]) <= 0 or not math.isfinite(box.get("yaw_degrees", 0.)):
            raise ValueError("Invalid Gaussian exclusion box size/yaw")
    return result

DEFAULT_SHADOW_OPTIONS = {
    "enabled": False,
    "receiver_margin": 1.0,
    "floor_offset": 0.0,
    "receiver_depth_tolerance": 0.001,
    "floor_tolerance": 0.15,
    "min_background_alpha": 0.9,
    "samples_per_pixel": 64,
    "max_accumulated_samples": 512,
    "denoise": True,
}

DEFAULT_DEPTH_OPTIONS = {
    "enabled": False,
    "depth_tolerance": 0.02,
    "min_background_alpha": 0.9,
    "floor_tolerance": 0.15,
}

def shadow_render_settings(options: dict) -> dict:
    """Straight RGB + matte alpha; only receiver alpha is used as shadow opacity."""
    return {
        "/rtx/pathtracing/spp": options["samples_per_pixel"],
        "/rtx/pathtracing/totalSpp": options["max_accumulated_samples"],
        "/rtx/pathtracing/clampSpp": options["max_accumulated_samples"],
        "/rtx/pathtracing/optixDenoiser/enabled": options["denoise"],
        "/rtx/matteObject/enabled": True,
        "/rtx/post/matteObject/enableShadowCatcher": True,
        "/rtx/post/backgroundZeroAlpha/enabled": True,
        "/rtx/post/backgroundZeroAlpha/backgroundComposite": False,
        "/rtx/post/backgroundZeroAlpha/outputAlphaInComposite": True,
        "/rtx/post/backgroundZeroAlpha/blackBackgroundInComposite": True,
        "/rtx/post/backgroundZeroAlpha/premultiplyColorByAlpha": False,
    }


def antialiasing_options(options=None):
    """Validate camera anti_aliasing settings; absent settings preserve RGB."""
    defaults = dict(enabled=True, method="none", edge_threshold=0.125, edge_threshold_min=0.03125, span_max=8.0, subpixel=0.5)
    if options is None:
        return defaults
    if not isinstance(options, dict) or set(options) - defaults.keys():
        raise ValueError("camera.anti_aliasing accepts enabled, method, edge_threshold, edge_threshold_min, span_max and subpixel")
    result = {**defaults, **options}
    if type(result["enabled"]) is not bool:
        raise ValueError("camera.anti_aliasing.enabled must be boolean")
    if result["method"] not in ("none", "fxaa"):
        raise ValueError("camera.anti_aliasing.method must be none or fxaa")
    for name, upper in (("edge_threshold", 1.0), ("edge_threshold_min", 1.0), ("span_max", 32.0), ("subpixel", 1.0)):
        value = result[name]
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or not 0 <= value <= upper or (name != "subpixel" and value == 0)):
            raise ValueError(f"camera.anti_aliasing.{name} must be finite, <= {upper}, and {'nonnegative' if name == 'subpixel' else 'positive'}")
    return result
