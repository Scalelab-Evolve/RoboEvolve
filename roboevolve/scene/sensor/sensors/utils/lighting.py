"""Scene-matched lighting math ported from the original Gaussian renderer.

SDR appearance priors are artist estimates, not calibrated illuminance.
"""
from __future__ import annotations
import copy
import math
import numpy as np


def create_lighting(stage, root, cfg, env_origins, env_paths):
    """Author only owned, linked rigs. Never delete the caller's other lights."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux
    from roboevolve.scene.sensor.sensors.utils.composite import rotation_xyzw
    import torch
    from pathlib import Path
    lighting = cfg.options["lighting"]
    origins = env_origins.detach().cpu().numpy()
    rotation = rotation_xyzw(torch.tensor(cfg.pose[3:])).numpy()
    transform = np.eye(4); transform[:3,:3] = rotation; transform[:3,3] = cfg.pose[:3]
    for index,(origin,env_path) in enumerate(zip(origins,env_paths)):
        path = f"{root}/Lighting_{index}"
        UsdGeom.Xform.Define(stage,path)
        background = dict(scene_id=cfg.name,pipeline="composite",lighting=lighting["options"],
            lighting_profiles={cfg.name:lighting["profile"]},resolved_placement={"world_from_gaussian":transform})
        rig = sample_gaussian_lighting(background,env_path=path,
            target_position=np.asarray(lighting["target"])+origin,
            seed=lighting.get("seed",0)+index, randomize=lighting.get("randomize",False))
        for item in rig["rect_lights"]:
            light = UsdLux.RectLight.Define(stage,item["path"])
            light.CreateColorAttr(Gf.Vec3f(*item["color"]))
            light.CreateIntensityAttr(item["intensity"])
            light.CreateNormalizeAttr(True)
            light.CreateEnableColorTemperatureAttr(False)
            light.CreateWidthAttr(item["width"]); light.CreateHeightAttr(item["height"])
            light.GetPrim().CreateAttribute("omni:rtx:usdluxVersion",Sdf.ValueTypeNames.Int).Set(2411)
            xform = UsdGeom.Xformable(light); xform.SetResetXformStack(True)
            xform.ClearXformOpOrder()
            xform.AddTranslateOp().Set(Gf.Vec3d(*item["position"]))
            q = Gf.Rotation(Gf.Vec3d(0,0,-1),Gf.Vec3d(*item["direction"])).GetQuat()
            xform.AddOrientOp().Set(Gf.Quatf(q.GetReal(),Gf.Vec3f(q.GetImaginary())))
            link_light(light,env_path,f"{root}/ShadowReceiver_{index}",Sdf,UsdLux)
        if rig.get("environment"):
            env = rig["environment"]
            texture = Path(env["texture"]).expanduser().resolve(strict=True)
            dome = UsdLux.DomeLight.Define(stage,env["path"])
            dome.CreateTextureFileAttr(Sdf.AssetPath(str(texture)))
            dome.CreateTextureFormatAttr("latlong"); dome.CreateIntensityAttr(env["intensity"])
            matrix = np.eye(4); matrix[:3,:3] = env["rotation"]
            xform = UsdGeom.Xformable(dome); xform.SetResetXformStack(True); xform.ClearXformOpOrder()
            xform.AddTransformOp().Set(Gf.Matrix4d(matrix.T.tolist()))
            link_light(dome,env_path,f"{root}/ShadowReceiver_{index}",Sdf,UsdLux)


def link_light(light,env_path,receiver,Sdf,UsdLux):
    api = UsdLux.LightAPI(light.GetPrim())
    for collection in (api.GetLightLinkCollectionAPI(),api.GetShadowLinkCollectionAPI()):
        collection.CreateIncludeRootAttr(False)
        collection.CreateExpansionRuleAttr("expandPrims")
        collection.CreateIncludesRel().SetTargets([Sdf.Path(env_path),Sdf.Path(receiver)])

LINK_SETTINGS = {
    "/rtx-transient/sceneDb/lightLink/enabled": True,
    "/rtx-transient/sceneDb/shadowLink/enabled": True,
    "/rtx/scenedb/skipMostLights": False,
}

DEFAULT_OPTIONS = {
    "enabled": True,
    "strategy": "linked_area",
    "native_render_isolation": "per_environment",
    # Opt-in until the configured scenes/cameras have passed native link tests.
    "composite_render_isolation": "per_environment",
    # Normalized large area emitters need more power than the former shared dome.
    # Visual calibration on Isaac 6.1, not a conversion from SDR pixels to lux.
    "intensity_scale": 24.0,
    "randomization": {"intensity_fraction": 0.1, "azimuth_degrees": 5.0,
                      "color_fraction": 0.02},
    "rig": {
        "key": {"distance": 2.5, "width": 2.0, "height": 2.0},
        "fill": {"distance": 2.5, "width": 3.0, "height": 3.0},
        "top": {"distance": 2.0, "width": 3.0, "height": 3.0},
    },
}

def lighting_options(background: dict) -> dict | None:
    options = background.get("lighting")
    if options is None:
        return None
    if not isinstance(options, dict) or set(options) - set(DEFAULT_OPTIONS):
        raise ValueError("background.lighting supports " + ", ".join(DEFAULT_OPTIONS))
    result = copy.deepcopy(DEFAULT_OPTIONS)
    result.update(copy.deepcopy(options))
    if type(result["enabled"]) is not bool:
        raise ValueError("background.lighting.enabled must be boolean")
    if result["strategy"] != "linked_area":
        raise ValueError("background.lighting.strategy must be linked_area")
    if result["native_render_isolation"] not in ("per_environment", "shared"):
        raise ValueError("lighting.native_render_isolation must be per_environment or shared")
    if result["composite_render_isolation"] not in ("per_environment", "linked"):
        raise ValueError("lighting.composite_render_isolation must be per_environment or linked")
    _positive(result["intensity_scale"], "lighting.intensity_scale")
    for group in ("randomization", "rig"):
        if not isinstance(result[group], dict) or set(result[group]) - set(DEFAULT_OPTIONS[group]):
            raise ValueError(f"Invalid background.lighting.{group}")
        result[group] = {**copy.deepcopy(DEFAULT_OPTIONS[group]), **result[group]}
    for key, maximum in (("intensity_fraction", 1.0), ("color_fraction", 1.0), ("azimuth_degrees", 180.0)):
        value = result["randomization"][key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= maximum:
            raise ValueError(f"lighting.randomization.{key} must be in [0, {maximum}]")
    for name, geometry in result["rig"].items():
        required = {"distance", "width", "height"}
        if (not isinstance(geometry, dict) or not required <= set(geometry)
                or set(geometry) - required - {"intensity_multiplier"}):
            raise ValueError(f"lighting.rig.{name} requires distance, width, height and optional intensity_multiplier")
        for key, value in geometry.items():
            _positive(value, f"lighting.rig.{name}.{key}")
    return result if result["enabled"] and background.get("enabled", True) else None

def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")

def validate_lighting_profile(profile: dict) -> None:
    if not isinstance(profile, dict) or profile.get("coordinate_frame") != "gaussian":
        raise ValueError("Scene lighting requires coordinate_frame: gaussian")
    if profile.get("direction_convention") != "light_travel":
        raise ValueError("Scene lighting requires direction_convention: light_travel")
    if profile.get("color_space") != "linear_rgb":
        raise ValueError("Scene lighting requires color_space: linear_rgb")
    if profile.get("intensity_unit") != "usd_intensity_legacy":
        raise ValueError("Scene lighting requires intensity_unit: usd_intensity_legacy")
    environment = profile.get("environment")
    if environment is not None:
        if (not isinstance(environment, dict) or set(environment) != {"texture", "intensity"}
                or not isinstance(environment["texture"], str) or not environment["texture"].strip()):
            raise ValueError("lighting.environment requires a latlong texture path and intensity")
        _positive(environment["intensity"], "lighting.environment.intensity")
    lights = profile.get("lights")
    if not isinstance(lights, dict) or set(lights) != {"key", "fill", "top"}:
        raise ValueError("Scene lighting requires key, fill and top lights")
    for name, light in lights.items():
        if not isinstance(light, dict):
            raise ValueError(f"lighting.{name} must be a mapping")
        direction = np.asarray(light.get("direction"), dtype=float)
        color = np.asarray(light.get("color"), dtype=float)
        if direction.shape != (3,) or not np.isfinite(direction).all() or not np.isclose(np.linalg.norm(direction), 1., atol=1e-4):
            raise ValueError(f"lighting.{name}.direction must be a unit XYZ vector")
        if color.shape != (3,) or not np.isfinite(color).all() or np.any(color < 0) or np.any(color > 1):
            raise ValueError(f"lighting.{name}.color must be linear RGB in [0, 1]")
        _positive(light.get("intensity"), f"lighting.{name}.intensity")

def cubemap_rays(size: int):
    """OpenCV pixel rays and exact pixel solid angles for six 90-degree views."""
    forward = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    up = np.array([[0, 0, 1]] * 4 + [[0, 1, 0], [0, -1, 0]], dtype=float)
    grid = (np.arange(size) + .5) * (2. / size) - 1.
    xx, yy = np.meshgrid(grid, grid)
    rays = np.stack([f + xx[..., None] * np.cross(f, u) - yy[..., None] * u for f, u in zip(forward, up)])
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    edges = np.linspace(-1., 1., size + 1)
    x, y = np.meshgrid(edges, edges)
    integral = np.arctan2(x*y, np.sqrt(x*x + y*y + 1.))
    weights = np.abs(integral[1:, 1:] - integral[:-1, 1:] - integral[1:, :-1] + integral[:-1, :-1])
    return forward, up, rays, np.broadcast_to(weights, (6, size, size))

def estimate_lighting(rgb: np.ndarray, alpha: np.ndarray, depth: np.ndarray,
                      position, *, window_centers=()) -> dict:
    """Conservative three-lobe fit; white walls and clipped windows stay ambiguous.

    Estimate the brightest upper-hemisphere lobe, optionally favouring annotated
    windows. Bright low-opacity holes and nearby Gaussian floaters are excluded.
    Intensity is an explicit bounded heuristic in the existing RTX USD convention.
    """
    _, _, rays, solid = cubemap_rays(rgb.shape[1])
    if rgb.shape != (*rays.shape[:-1], 3) or alpha.shape != rays.shape[:-1] or depth.shape != alpha.shape:
        raise ValueError("Expected six square RGB/alpha/depth cubemap faces")
    valid = (alpha > .95) & np.isfinite(depth) & (depth > .4) & (depth < 30.) & (rays[..., 2] > 0.)
    coverage = float(solid[valid].sum() / (2 * np.pi))
    if coverage < .05:
        raise ValueError("Insufficient covered upper hemisphere for a lighting estimate")
    c = np.clip(np.asarray(rgb, dtype=float), 0., 1.)[valid]
    linear = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    d, w = rays[valid], solid[valid]
    lum = linear @ np.array([.2126, .7152, .0722])
    order = np.argsort(lum)
    cumulative = np.cumsum(w[order]) / w.sum()
    p50, p80, p95 = np.interp([.5, .8, .95], cumulative, lum[order])
    mean = float(np.average(lum, weights=w))
    bright = w * np.maximum(lum - p80, .005) ** 2
    window_vectors = np.asarray(window_centers, dtype=float).reshape(-1, 3) - np.asarray(position)
    window_vectors = window_vectors[window_vectors[:, 2] > .1]
    if len(window_vectors):
        window_vectors /= np.linalg.norm(window_vectors, axis=1, keepdims=True)
        alignment = np.clip(d @ window_vectors.T, 0., 1.).max(axis=1) ** 16
        bright *= 1. + 2. * alignment
    source = np.sum(d * bright[:, None], axis=0)
    source /= max(np.linalg.norm(source), 1e-12)
    # A diffuse white ceiling should produce a soft overhead key, not an invented
    # strong horizontal sun. Keep all emitters safely above the working volume.
    source[2] = max(source[2], .3)
    source /= np.linalg.norm(source)
    fill_source = np.array([-source[0], -source[1], max(source[2], .65)])
    fill_source /= np.linalg.norm(fill_source)

    def tint(weights):
        color = np.average(linear, axis=0, weights=weights)
        # Limit albedo contamination: this is a weak colour prior, not a measured lamp spectrum.
        return np.round(.7 + .3 * color / max(color.max(), 1e-8), 5).tolist()

    contrast = float((p95 - p50) / max(p95, .02))
    # A reproducible aesthetic scale. It deliberately makes no lux/nit claim.
    energy = 900. + 2400. * np.sqrt(np.clip(mean, 0., 1.))
    strength = .42 + .22 * contrast
    profile = {
        "coordinate_frame": "gaussian", "direction_convention": "light_travel",
        "color_space": "linear_rgb", "intensity_unit": "usd_intensity_legacy",
        "estimated": True, "confidence": "medium" if coverage > .85 and contrast > .25 else "low",
        "reference_position": np.round(position, 5).tolist(),
        "evidence": {"method": "sdr_cubemap_upper_hemisphere_v1", "resolution": int(rgb.shape[1]),
                     "upper_coverage": round(coverage, 5), "mean_linear_luminance": round(mean, 5),
                     "bright_contrast": round(contrast, 5), "window_hints": len(window_vectors),
                     "photometrically_calibrated": False},
        "lights": {
            "key": {"direction": np.round(-source, 6).tolist(), "color": tint(bright),
                    "intensity": round(energy * strength, 2)},
            "fill": {"direction": np.round(-fill_source, 6).tolist(), "color": tint(w),
                     "intensity": round(energy * (1. - strength) * .55, 2)},
            "top": {"direction": [0., 0., -1.], "color": tint(w),
                    "intensity": round(energy * (1. - strength) * .45, 2)},
        },
    }
    validate_lighting_profile(profile)
    return profile

def sample_gaussian_lighting(background: dict, *, env_path: str, target_position,
                             seed: int | None = None, randomize: bool = False) -> dict:
    options = lighting_options(background)
    if options is None:
        raise ValueError("Scene-matched Gaussian lighting is disabled")
    scene_id = background.get("scene_id")
    profile = (background.get("lighting_profiles") or {}).get(scene_id)
    if profile is None:
        raise ValueError(f"Missing lighting annotation for 3DGS scene {scene_id!r}")
    validate_lighting_profile(profile)
    transform = np.asarray((background.get("resolved_placement") or {}).get("world_from_gaussian"), dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("Resolve Gaussian placement before sampling scene lighting")
    target = np.asarray(target_position, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Lighting target must be a finite world XYZ vector")
    if not isinstance(env_path, str) or not env_path.startswith("/World/") or env_path.endswith("/"):
        raise ValueError("Scene lighting requires an absolute environment prim path below /World")
    rng = np.random.default_rng(seed)
    jitter = options["randomization"]
    energy = rng.uniform(1 - jitter["intensity_fraction"], 1 + jitter["intensity_fraction"]) if randomize else 1.
    angle = math.radians(rng.uniform(-jitter["azimuth_degrees"], jitter["azimuth_degrees"])) if randomize else 0.
    rotation = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    color_scale = rng.uniform(1 - jitter["color_fraction"], 1 + jitter["color_fraction"], 3) if randomize else np.ones(3)
    lights = []
    for name, light in profile["lights"].items():
        geometry = options["rig"][name]
        direction = transform[:3, :3] @ rotation @ np.asarray(light["direction"])
        direction /= np.linalg.norm(direction)
        lights.append({"path": f"{env_path}/GaussianLights/{name}", "type": "rect",
                       "direction": direction.tolist(), "position": (target - direction * geometry["distance"]).tolist(),
                       "width": geometry["width"], "height": geometry["height"],
                       "color": np.clip(np.asarray(light["color"]) * color_scale, 0, 1).tolist(),
                       "intensity": light["intensity"] * options["intensity_scale"] * energy
                                    * geometry.get("intensity_multiplier", 1.)})
    result = {"profile": "gaussian_scene_matched", "strategy": "linked_area", "scene_id": scene_id,
            "native_render_isolation": (options["native_render_isolation"]
                                        if background.get("pipeline") == "native_usd" else None),
            "composite_render_isolation": (options["composite_render_isolation"]
                                           if background.get("pipeline") == "composite" else None),
            "seed": seed, "randomized": randomize, "estimated": profile.get("estimated", True),
            "confidence": profile.get("confidence", "low"), "target_position": target.tolist(),
            "light_link_root": env_path, "shadow_link_root": env_path,
            "coordinate_frame": "world", "direction_convention": "light_travel",
            "color_space": "linear_rgb", "intensity_unit": "usd_intensity_legacy",
            "rect_lights": lights}
    if profile.get("environment"):
        # Latlong textures use USD's +Y pole, +Z centre. A +90 degree X
        # rotation maps that to Gaussian +Z up, -Y centre, then placement
        # rotates it into the world. Remove source scale for an infinite dome.
        basis = transform[:3, :3] / np.linalg.norm(transform[:3, :3], axis=0)
        dome_rotation = basis @ rotation @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        result["environment"] = {
            "path": f"{env_path}/GaussianLights/environment",
            "texture": profile["environment"]["texture"],
            "intensity": profile["environment"]["intensity"] * energy,
            "rotation": dome_rotation.tolist(),
        }
    return result
