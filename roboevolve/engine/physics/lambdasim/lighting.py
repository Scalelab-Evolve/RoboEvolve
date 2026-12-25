"""Translate the shared background declaration to LambdaSim lights; no sampling."""
from math import pi, cos, radians
import numpy as np
from scipy.spatial.transform import Rotation
from roboevolve.scene.background.background_manager import _config_entries


# Isaac Sim RTPT adds a built-in AO-modulated ambient fill underneath all USD lights
# (/rtx/sceneDb/ambientLightColor=[0.1,0.1,0.1], ambientLightIntensity=1.0), which
# keeps dark LDR-clamped baked HDR rooms (e.g. 0134_840039, mean=0.076) visible while
# leaving bright default.hdr (mean=0.682) and lab1..5 (mean=0.37-0.39) dominated by
# their HDR. Lifting only sub-floor HDRs multiplicatively preserves each room's warm
# hue and avoids white specular haze on dark glossy surfaces.
MIN_DOME_HDR_MEAN = 0.35


def _load_dome_texture(asset, texture_format, *, device):
    import ektro as ek
    from lambdasim.rendering.template import _read_rgbe_hdr

    fmt = str(texture_format or "latlong").lower()
    if fmt not in ("latlong", "automatic"):
        raise NotImplementedError(f"Unsupported dome texture_format: {texture_format!r}")
    path = getattr(asset, "resolvedPath", None) or getattr(asset, "path", None) or str(asset)
    hdr = _read_rgbe_hdr(str(path))
    mean = float(hdr.mean())
    if 0.0 < mean < MIN_DOME_HDR_MEAN:
        hdr = (hdr * (MIN_DOME_HDR_MEAN / mean)).astype(np.float32, copy=False)
    return ek.array(hdr, device=device)


def build_lights(configuration, resources, *, device, texture_loader=None):
    from lambdasim.rendering.types import DomeLight, DirectionalLight, RectLight, DiskLight
    if texture_loader is None:
        texture_loader = _load_dome_texture
    result = []
    for cfg in _config_entries(configuration or {}):
        if cfg.kind == "3dgs":
            resources.load_background("3dgs", cfg.asset_path)
            continue
        if cfg.kind not in {"hdr", "dome", "distant", "rect", "disk"}:
            raise NotImplementedError(f"LambdaSim background kind {cfg.kind!r} is not supported")
        opts = cfg.options
        for key in ("diffuse", "specular"):
            if float(opts.get(key, 1.)) != 1.:
                raise NotImplementedError(f"LambdaSim cannot represent {key}={opts[key]}")
        rotation = Rotation.from_quat(cfg.pose[3:])
        common = dict(intensity=float(opts.get("intensity", 500.)) * 2.**float(opts.get("exposure", 0.)),
                      color=tuple(opts.get("color", (1., 1., 1.))), castShadow=True,
                      color_temperature=float(opts.get("color_temperature", 6500.)),
                      enable_color_temperature="color_temperature" in opts)
        if cfg.kind in {"hdr", "dome"}:
            common["intensity"] /= 684.0
            if cfg.kind == "hdr":
                path = resources.load_background("hdr", cfg.asset_path).path
                from pxr import Sdf
                texture = texture_loader(Sdf.AssetPath(str(path)), opts.get("texture_format", "latlong"), device=device)
                # With a Z pole LambdaSim centers the panorama on -Y. The shared
                # background convention centers it on -X before the authored pose.
                rotation = rotation * Rotation.from_euler("z", -pi / 2)
                result.append(DomeLight(**common, texture=texture, rotation=tuple(rotation.as_quat()), pole_axis="Z"))
            else:
                result.append(DomeLight(**common, rotation=tuple(cfg.pose[3:])))
        elif cfg.kind == "distant":
            # Calibration from legacy RoboEvolve LambdaSimRenderAdapter.
            # Add zero so disabled lights remain dark (legacy np.interp clipped them).
            table = [(0.,0.), (150.,.645394), (350.,1.511291), (500.,2.165651),
                     (750.,3.251754), (1000.,4.351692), (1500.,6.502929),
                     (2000.,8.573327), (2500.,10.637353), (3000.,12.686958),
                     (3500.,14.714008), (4000.,16.608051), (4500.,18.550104)]
            angle = float(opts.get("angle", .53))
            solid_angle = 2.*pi*(1.-cos(.5*radians(min(360., max(0., angle)))))
            common["intensity"] = float(np.interp(common["intensity"], *zip(*table)))
            # Native light.cuh still multiplies Li by this solid angle.
            if solid_angle > 1.e-12:
                common["intensity"] /= solid_angle
            result.append(DirectionalLight(**common, dir=tuple(rotation.apply((0., 0., -1.))),
                                           angle=float(opts.get("angle", .53))))
        else:
            if cfg.kind == "rect":
                size = (float(opts.get("width", 1.))*cfg.scale[0], float(opts.get("height", 1.))*cfg.scale[1])
                area = size[0]*size[1]
            else:
                if cfg.scale[0] != cfg.scale[1]:
                    raise NotImplementedError("Nonuniform disk scaling")
                radius = float(opts.get("radius", .5))*cfg.scale[0]
                area = pi*radius**2
            # Legacy unit-area RectLight calibration is already final radiance (no extra pi).
            common["intensity"] /= 715.0 * (area if opts.get("normalize", False) else 1.0)
            extra = dict(center=tuple(cfg.pose[:3]), dir=tuple(rotation.apply((0., 0., -1.))))
            if cfg.kind == "rect":
                result.append(RectLight(**common, **extra, size=size, area_tangent=tuple(rotation.apply((1., 0., 0.)))))
            else:
                result.append(DiskLight(**common, **extra, radius=radius))
    # Prevent the renderer's automatic default dome when the author requests darkness.
    return result or [DomeLight(enable=False, intensity=0.)]


def sync_lights(scene, lights):
    """Update cached render scenes through the existing light revision mechanism."""
    from lambdasim.rendering.types import DomeLight
    for index in range(max(len(scene.lights), len(lights))):
        light = lights[index] if index < len(lights) else DomeLight(enable=False, intensity=0.)
        if index < len(scene.lights):
            scene.update_light(index, light)
        else:
            scene.add_light(light)


class StrictBackgroundResources:
    """Preserve the shared selector; reject its missing-file fallback on this backend."""
    def __init__(self, resources):
        self._resources = resources

    def __getattr__(self, name):
        return getattr(self._resources, name)

    def load_background(self, kind, path):
        try:
            return self._resources.load_background(kind, path)
        except FileNotFoundError as exc:
            raise RuntimeError(f"Missing {kind} asset {path}; restore the authored asset instead of changing scene lighting") from exc
