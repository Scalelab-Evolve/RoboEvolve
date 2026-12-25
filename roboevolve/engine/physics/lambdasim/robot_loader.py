"""Load RoboEvolve embodiment metadata directly from assets/embodiments/<name>/config.yml."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import yaml

from roboevolve.interface.action import ActionType
from roboevolve.scene.robot.base_robot import BaseRobotCfg, ControlGroupCfg, PlannerCfg

from .cache import cache_root, write_cached

# Canonical wxyz grasp-direction presets from legacy RoboEvolve global_config.py
_GRASP_DIRECTION_WXYZ: dict[str, tuple[float, float, float, float]] = {
    "left": (0.0, 0.0, 0.0, -1.0),
    "front_left": (-0.383, 0.0, 0.0, -0.924),
    "front": (-0.707, 0.0, 0.0, -0.707),
    "front_right": (-0.924, 0.0, 0.0, -0.383),
    "right": (-1.0, 0.0, 0.0, 0.0),
    "top_down": (-0.5, 0.5, -0.5, -0.5),
    "down_right": (-0.707, 0.0, -0.707, 0.0),
    "down_left": (0.0, 0.707, 0.0, -0.707),
    "top_down_little_left": (-0.353523, 0.61239, -0.353524, -0.61239),
    "top_down_little_right": (-0.61239, 0.353523, -0.61239, -0.353524),
    "left_arm_perf": (-0.853532, 0.146484, -0.353542, -0.3536),
    "right_arm_perf": (-0.353518, 0.353564, -0.14642, -0.853568),
}


@dataclass
class _CuroboPlannerCfg(PlannerCfg):
    """PlannerCfg exposing planner_config and tool_frame for CuroboPlannerManager."""

    config_path: str | Path | None = None
    _tool_frame: str | None = None

    @property
    def tool_frame(self) -> str | None:
        return self._tool_frame

    def backend_config(self) -> dict[str, Any]:
        cfg = super().backend_config()
        if self.config_path is not None:
            cfg["planner_config"] = str(self.config_path)
        return cfg


def _grasp_mode_directions_from_wxyz(raw_dir: Any) -> dict[str, list[float]] | None:
    """Convert a wxyz quaternion or preset name into normalized xyzw auto/side/top_down references."""
    if isinstance(raw_dir, str):
        wxyz = _GRASP_DIRECTION_WXYZ.get(raw_dir)
        if wxyz is None:
            return None
    elif isinstance(raw_dir, (list, tuple)) and len(raw_dir) == 4:
        wxyz = tuple(float(v) for v in raw_dir)
    else:
        return None
    w, x, y, z = wxyz
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return None
    from scipy.spatial.transform import Rotation

    perfect = Rotation.from_quat([x / norm, y / norm, z / norm, w / norm])
    pitch = float(perfect.as_euler("xyz")[1])
    side_rot = perfect * Rotation.from_euler("y", -pitch)
    top_down_rot = perfect * Rotation.from_euler("y", math.pi / 2.0 - pitch)
    return {
        "auto": [float(v) for v in perfect.as_quat()],
        "side": [float(v) for v in side_rot.as_quat()],
        "top_down": [float(v) for v in top_down_rot.as_quat()],
    }


class _CameraOffsetCompat:
    """IsaacLab-compatible ``offset.rot`` (xyzw) proxy backed by ``NeutralCameraSpec.local_orientation_wxyz``."""

    def __init__(self, spec: "NeutralCameraSpec") -> None:
        self._spec = spec

    @property
    def rot(self) -> tuple[float, float, float, float]:
        return _wxyz_to_xyzw(self._spec.local_orientation_wxyz)

    @rot.setter
    def rot(self, rot_xyzw: Any) -> None:
        x, y, z, w = (float(v) for v in rot_xyzw)
        self._spec.local_orientation_wxyz = (w, x, y, z)


class _CameraSpawnCompat:
    """IsaacLab-compatible ``spawn.focal_length`` / ``horizontal_aperture`` proxy backed by ``vfov_deg``."""

    def __init__(self, spec: "NeutralCameraSpec", focal_length: float = 24.0) -> None:
        self._spec = spec
        self.focal_length = float(focal_length)

    @property
    def horizontal_aperture(self) -> float:
        if not (self._spec.width and self._spec.height):
            return 2.0 * self.focal_length * math.tan(math.radians(self._spec.vfov_deg) * 0.5)
        tan_half_hfov = math.tan(math.radians(self._spec.vfov_deg) * 0.5) * (self._spec.width / self._spec.height)
        return 2.0 * self.focal_length * tan_half_hfov

    @horizontal_aperture.setter
    def horizontal_aperture(self, value: float) -> None:
        if self._spec.width and self._spec.height and self.focal_length > 0.0:
            tan_half_hfov = float(value) / (2.0 * self.focal_length)
            self._spec.vfov_deg = math.degrees(2.0 * math.atan(tan_half_hfov * self._spec.height / self._spec.width))


@dataclass
class NeutralCameraSpec:
    """Backend-neutral camera spec parsed from embodiment config.yml."""

    name: str
    kind: str  # "static" | "wrist"
    width: int = 320
    height: int = 240
    vfov_deg: float = 58.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    forward: tuple[float, float, float] = (1.0, 0.0, 0.0)
    left: tuple[float, float, float] = (0.0, 1.0, 0.0)
    parent_link: str | None = None
    frame_convention: str = "sapien_camera"
    local_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_orientation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    data_types: tuple[str, ...] = ("rgb", "distance_to_image_plane")
    clipping_range: tuple[float, float] = (0.02, 50.0)

    @property
    def offset(self) -> _CameraOffsetCompat:
        return _CameraOffsetCompat(self)

    @property
    def spawn(self) -> _CameraSpawnCompat:
        return _CameraSpawnCompat(self)


def _wxyz_to_xyzw(q_wxyz) -> tuple[float, float, float, float]:
    w, x, y, z = (float(v) for v in q_wxyz)
    return (x, y, z, w)




def _fingertip_frames(
    raw: dict[str, Any],
    move_groups: list[Any],
    override_offset: float | None = None,
) -> dict[str, list[list[float]]]:
    """Build T_tip_ee inverse transforms from override or embodiment config.yml fingertip_offset."""
    raw_val = override_offset if override_offset is not None else raw.get("fingertip_offset")
    if raw_val is None:
        return {}
    distance = float(raw_val)
    if not math.isfinite(distance) or distance < 0.0 or (override_offset is None and distance == 0.0):
        raise ValueError("fingertip_offset must be finite and nonnegative")
    mat = [
        [1.0, 0.0, 0.0, -distance],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    return {str(link): deepcopy(mat) for link in move_groups}


def _parse_mobile_base_cfg(raw_mb: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize embodiment config.yml mobile_base into BaseRobotCfg's {base_link, control, navigation} contract."""
    if not isinstance(raw_mb, dict) or not raw_mb:
        return None
    base_link = str(raw_mb.get("base_link", "footprint"))
    if isinstance(raw_mb.get("control"), dict) and isinstance(raw_mb.get("navigation"), dict):
        return {
            "base_link": base_link,
            "control": dict(raw_mb["control"]),
            "navigation": dict(raw_mb["navigation"]),
        }
    control: dict[str, Any] = {
        "max_linear": float(raw_mb.get("max_linear_velocity", 0.22)),
        "max_angular": float(raw_mb.get("max_angular_velocity", 0.7)),
        "linear_acceleration": float(raw_mb.get("max_linear_acceleration", 0.4)),
        "angular_acceleration": float(raw_mb.get("max_angular_acceleration", 1.4)),
        "position_tolerance": float(raw_mb.get("position_tolerance", 0.04)),
        "yaw_tolerance": float(raw_mb.get("yaw_tolerance", 0.025)),
    }
    if "holonomic" in raw_mb:
        control["holonomic"] = bool(raw_mb["holonomic"])
    bounds = tuple(float(v) for v in raw_mb.get("bounds", (-3.0, -3.0, 3.0, 3.0)))
    navigation: dict[str, Any] = {
        "bounds": bounds,
        "radius": float(raw_mb.get("footprint_radius", raw_mb.get("radius", 0.72))),
        "margin": float(raw_mb.get("margin", 0.05)),
        "z_min": float(raw_mb.get("z_min", 0.08)),
        "z_max": float(raw_mb.get("z_max", 2.0)),
    }
    return {"base_link": base_link, "control": control, "navigation": navigation}


def _cache_curobo_config(name: str, doc: dict) -> str:
    content = yaml.safe_dump(doc, sort_keys=False)
    digest = hashlib.sha256(content.encode()).hexdigest()[:12]
    path = cache_root() / "curobo_configs" / f"{name}_{digest}.yml"
    return str(write_cached(path, content))


def _apply_curobo_defaults_override(
    embodiment_name: str,
    config_path: str | None,
    curobo_defaults: dict[str, Any] | None,
) -> str | None:
    """Apply LambdaSim cuRobo overrides without editing asset files."""
    if not config_path or not isinstance(curobo_defaults, dict) or not curobo_defaults:
        return config_path
    src_path = Path(config_path)
    if not src_path.is_file():
        return config_path
    doc = yaml.safe_load(src_path.read_text(encoding="utf-8")) or {}
    kin = (doc.get("robot_cfg") or doc).get("kinematics")
    if not isinstance(kin, dict):
        return config_path

    changed = False
    # Planner files may be shared across embodiments. Their paths are
    # relative to the source YAML, not the robot that references it.
    root = src_path.parent
    if isinstance(kin.get("urdf_path"), str) and not Path(kin["urdf_path"]).is_absolute():
        kin["urdf_path"] = str((root / kin["urdf_path"]).resolve())
    if kin.get("asset_root_path") is None:
        kin["asset_root_path"] = str(root)
    sph = kin.get("collision_spheres")
    if isinstance(sph, str) and not Path(sph).is_absolute():
        kin["collision_spheres"] = str((root / sph).resolve())

    # 1. Apply self_collision_ignore additions for links present in this planner config.
    ign_override = curobo_defaults.get("self_collision_ignore")
    if isinstance(ign_override, dict):
        sci = kin.setdefault("self_collision_ignore", {})
        present_links = set(kin.get("collision_link_names") or ()) | set(sci.keys())
        for link, ignores in ign_override.items():
            if link not in present_links:
                continue
            existing = list(sci.get(link) or [])
            for target in ignores:
                if target in present_links and target not in existing:
                    existing.append(target)
                    changed = True
            sci[link] = existing

    # 2. Apply per-joint position_limit_clip (expanded for dual-arm configs).
    clip_override = curobo_defaults.get("position_limit_clip")
    cspace = kin.get("cspace")
    if isinstance(cspace, dict) and clip_override is not None:
        jnames = list(cspace.get("joint_names") or [])
        n_joints = len(jnames)
        new_clip: list[float] | None = None
        lock_joints = set((kin.get("lock_joints") or {}).keys())
        active_indices = [idx for idx, j in enumerate(jnames) if j not in lock_joints]
        if isinstance(clip_override, (int, float)):
            new_clip = [float(clip_override)] * n_joints
        elif isinstance(clip_override, (list, tuple)):
            vals = [float(v) for v in clip_override]
            if len(vals) == n_joints:
                new_clip = vals
            elif len(vals) * 2 == n_joints:
                # Dual-arm joint lists place left arm joints followed by right arm joints.
                new_clip = vals + vals
            elif len(vals) == len(active_indices) or len(vals) * 2 == len(active_indices):
                base_clip = list(cspace.get("position_limit_clip") or [0.0] * n_joints)
                if len(base_clip) != n_joints:
                    base_clip = [0.0] * n_joints
                mapped_vals = vals if len(vals) == len(active_indices) else (vals + vals)
                for idx, val in zip(active_indices, mapped_vals):
                    base_clip[idx] = val
                new_clip = base_clip
        if new_clip is not None and list(cspace.get("position_limit_clip") or []) != new_clip:
            cspace["position_limit_clip"] = new_clip
            changed = True

    if not changed:
        return config_path

    return _cache_curobo_config(f"{embodiment_name}_{src_path.stem}", doc)


def _synthesize_both_arms_curobo_yml(
    root: Path,
    left_yml: Path,
    right_yml: Path,
    urdf_rel: str | None,
) -> tuple[str, str] | None:
    """Build and cache a combined dual-arm cuRobo YAML when curobo_both.yml is absent."""
    import xml.etree.ElementTree as ET

    if not left_yml.is_file() or not right_yml.is_file():
        return None
    left_doc = (yaml.safe_load(left_yml.read_text(encoding="utf-8")) or {}).get("robot_cfg", {}).get("kinematics")
    right_doc = (yaml.safe_load(right_yml.read_text(encoding="utf-8")) or {}).get("robot_cfg", {}).get("kinematics")
    if not isinstance(left_doc, dict) or not isinstance(right_doc, dict):
        return None

    urdf_path_str = left_doc.get("urdf_path") or urdf_rel
    if not urdf_path_str:
        return None
    base = left_yml.parent if left_doc.get("urdf_path") else root
    urdf_path = (base / urdf_path_str).resolve()
    if not urdf_path.is_file():
        return None

    # Determine common root link from URDF (prefer 'footprint', else root link)
    tree_root = ET.parse(urdf_path).getroot()
    link_names = [el.get("name") for el in tree_root.findall("link") if el.get("name")]
    child_links = {
        el.find("child").get("link")
        for el in tree_root.findall("joint")
        if el.find("child") is not None and el.find("child").get("link")
    }
    root_links = [n for n in link_names if n not in child_links]
    common_base = "footprint" if "footprint" in link_names else (root_links[0] if root_links else "base_link")

    def _load_spheres(spec, directory):
        if isinstance(spec, dict):
            return dict(spec)
        if isinstance(spec, str):
            sp = (directory / spec).resolve()
            if sp.is_file():
                doc = yaml.safe_load(sp.read_text(encoding="utf-8")) or {}
                return dict(doc.get("collision_spheres") or doc)
        return {}

    merged_sph = {
        **_load_spheres(left_doc.get("collision_spheres"), left_yml.parent),
        **_load_spheres(right_doc.get("collision_spheres"), right_yml.parent),
    }
    merged_ignore = {}
    for src_map in (left_doc.get("self_collision_ignore") or {}, right_doc.get("self_collision_ignore") or {}):
        for k, v in src_map.items():
            merged_ignore.setdefault(k, [])
            for item in v:
                if item not in merged_ignore[k]:
                    merged_ignore[k].append(item)
    l_base = str(left_doc.get("base_link", "fl_base_link"))
    r_base = str(right_doc.get("base_link", "fr_base_link"))
    if l_base != r_base:
        merged_ignore.setdefault(l_base, [])
        for ign in (r_base, "base_link"):
            if ign not in merged_ignore[l_base]:
                merged_ignore[l_base].append(ign)
        merged_ignore.setdefault(r_base, [])
        for ign in (l_base, "base_link"):
            if ign not in merged_ignore[r_base]:
                merged_ignore[r_base].append(ign)

    merged_buf = {**(left_doc.get("self_collision_buffer") or {}), **(right_doc.get("self_collision_buffer") or {})}
    merged_lock = {**(left_doc.get("lock_joints") or {}), **(right_doc.get("lock_joints") or {})}

    lc = left_doc.get("cspace") or {}
    rc = right_doc.get("cspace") or {}
    l_j = list(lc.get("joint_names") or [])
    r_j = list(rc.get("joint_names") or [])
    # Keep arm joints first, then locked gripper joints
    l_arm_n = [j for j in l_j if j not in merged_lock]
    r_arm_n = [j for j in r_j if j not in merged_lock]
    l_lock_n = [j for j in l_j if j in merged_lock]
    r_lock_n = [j for j in r_j if j in merged_lock]
    all_j = l_arm_n + r_arm_n + l_lock_n + r_lock_n

    def _gather(key, default_val):
        lv = list(lc.get(key) or [default_val] * len(l_j))
        rv = list(rc.get(key) or [default_val] * len(r_j))
        lmap = dict(zip(l_j, lv))
        rmap = dict(zip(r_j, rv))
        return [lmap.get(j, rmap.get(j, default_val)) for j in all_j]

    l_ee = str(left_doc.get("ee_link") or (left_doc.get("tool_frames") or ["fl_link6"])[0])
    r_ee = str(right_doc.get("ee_link") or (right_doc.get("tool_frames") or ["fr_link6"])[0])
    both_doc = {
        "robot_cfg": {
            "kinematics": {
                "use_usd_kinematics": False,
                "urdf_path": str(urdf_path),
                "asset_root_path": str(root),
                "base_link": common_base,
                "tool_frames": [l_ee, r_ee],
                "collision_link_names": list(dict.fromkeys(list(left_doc.get("collision_link_names") or []) + list(right_doc.get("collision_link_names") or []))),
                "collision_spheres": merged_sph,
                "collision_sphere_buffer": float(left_doc.get("collision_sphere_buffer", 0.004)),
                "extra_collision_spheres": {},
                "use_global_cumul": True,
                "self_collision_ignore": merged_ignore,
                "self_collision_buffer": merged_buf,
                "mesh_link_names": list(dict.fromkeys(list(left_doc.get("mesh_link_names") or []) + list(right_doc.get("mesh_link_names") or []))),
                "lock_joints": merged_lock,
                "extra_links": None,
                "cspace": {
                    "joint_names": all_j,
                    "retract_config": _gather("retract_config", 0.0),
                    "null_space_weight": _gather("null_space_weight", 1.0),
                    "cspace_distance_weight": _gather("cspace_distance_weight", 1.0),
                    "max_jerk": float(lc.get("max_jerk", 100.0)),
                    "max_acceleration": float(lc.get("max_acceleration", 3.0)),
                    "position_limit_clip": _gather("position_limit_clip", 0.0),
                },
            }
        }
    }
    return _cache_curobo_config(f"{root.name}_curobo_both", both_doc), common_base


def load_robot_cfg_from_yaml(
    embodiment_dir: str | Path,
    *,
    name: str = "robot",
    pose: Any = None,
    include_sensors: bool = True,
    spawn_cameras: bool = True,
    fingertip_offset: float | None = None,
    configuration: dict[str, Any] | None = None,
    expert: bool = False,
    gripper_steps: int | None = None,
    arm_profile: str | None = None,
    camera_settings: dict[str, Any] | None = None,
) -> BaseRobotCfg:
    """Build a backend-neutral BaseRobotCfg from an embodiment directory's config.yml."""
    root = Path(embodiment_dir).expanduser().resolve()
    cfg_path = root / "config.yml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing embodiment config.yml: {cfg_path}")
    # Match embodiment make_robot_cfg(configuration=...): task-provided camera
    # and robot metadata replace the defaults without changing asset files.
    raw = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}) if configuration is None else deepcopy(configuration)

    usd_rel = raw.get("usd_path")
    asset_path = (root / usd_rel).resolve() if usd_rel else None

    # Base placement pose (config.yml stores quaternion in wxyz; RoboEvolve Pose uses xyzw)
    if pose is None:
        instances = raw.get("instances") or []
        if instances:
            inst = instances[0]
            pos = tuple(float(v) for v in inst.get("position", (0.0, 0.0, 0.0)))
            quat_xyzw = _wxyz_to_xyzw(inst.get("orientation", (1.0, 0.0, 0.0, 0.0)))
            pose = (*pos, *quat_xyzw)
        else:
            pose = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    arm_lists = raw.get("arm_joints_name") or []
    grippers = raw.get("gripper_name") or []
    move_groups = raw.get("move_group") or []
    ee_joints = raw.get("ee_joints") or []
    homestates = raw.get("homestate") or []
    arm_type = str(raw.get("arm_type", "dual" if len(arm_lists) == 2 else "single"))
    arm_sides = ("left", "right") if len(arm_lists) == 2 else ("arm",)
    raw_planner = str(raw.get("planner", "curobo")).strip()
    planner_name = "curobo_planner" if raw_planner in ("curobo", "curobo_planner") else raw_planner
    planner_yml = raw.get("planner_yml_path") or {}
    planner_opts_raw = dict(raw.get("planner_options") or {})
    motion_gen_kwargs = planner_opts_raw.pop("motion_gen_kwargs", None)
    planner_opts_base = dict(planner_opts_raw)
    if isinstance(motion_gen_kwargs, dict):
        planner_opts_base.update(motion_gen_kwargs)

    joint_names: list[str] = []
    control_groups: list[ControlGroupCfg] = []
    manipulation: dict[str, dict[str, Any]] = {}
    tcp2ee: dict[str, list[list[float]]] = {}
    from .config import load_lambdasim_defaults

    defaults = load_lambdasim_defaults()
    embodiment_defaults = dict((defaults.get("embodiments") or {}).get(root.name) or {})
    curobo_defaults = embodiment_defaults.get("curobo") if isinstance(embodiment_defaults.get("curobo"), dict) else None

    tcp_offset = float(raw.get("tcp_offset", 0.0))
    fingertip2ee = _fingertip_frames(raw, list(move_groups), override_offset=fingertip_offset)
    gripper_scale = [float(v) for v in raw.get("gripper_scale", [0.0, 0.045])]
    rotate_lim_raw = raw.get("rotate_lim")
    rotate_lim = tuple(float(v) for v in rotate_lim_raw) if isinstance(rotate_lim_raw, (list, tuple)) and len(rotate_lim_raw) == 2 else (0.0, 1.0)
    grasp_perfect_list = raw.get("grasp_perfect_direction") or []
    default_qpos: list[float] = []

    for idx, side in enumerate(arm_sides):
        arm_joints = tuple(str(j) for j in arm_lists[idx])
        home = [float(v) for v in (homestates[idx] if idx < len(homestates) else [0.0] * len(arm_joints))]
        joint_names.extend(arm_joints)
        default_qpos.extend(home)

        ee_link = str(move_groups[idx]) if idx < len(move_groups) else arm_joints[-1]
        ee_joint = str(ee_joints[idx]) if idx < len(ee_joints) else arm_joints[-1]
        group_name = f"{side}_arm" if arm_type == "dual" else "arm"
        p_opts = dict(planner_opts_base)
        config_path: str | None = None
        if isinstance(planner_yml, dict) and side in planner_yml:
            config_path = str((root / planner_yml[side]).resolve())
        elif isinstance(planner_yml, str) and planner_yml:
            config_path = str((root / planner_yml).resolve())
        base_link = "base_link"
        if config_path is not None and Path(config_path).is_file():
            p_doc = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            kin_base = (p_doc.get("robot_cfg") or p_doc).get("kinematics", {}).get("base_link")
            if kin_base:
                base_link = str(kin_base)
            config_path = _apply_curobo_defaults_override(root.name, config_path, curobo_defaults)
        p_opts.setdefault("base_link", base_link)
        planner_cfg = (
            _CuroboPlannerCfg(name=planner_name, options=p_opts, config_path=config_path, _tool_frame=ee_link)
            if planner_name == "curobo_planner"
            else PlannerCfg(name=planner_name, options=p_opts)
        )
        control_groups.append(
            ControlGroupCfg(
                name=group_name,
                joint_names=arm_joints,
                planner=planner_cfg,
                tool_frame=ee_link,
                action_group="joint",
                action_type=ActionType.QPOS,
            )
        )

        g_joints: list[str] = []
        if idx < len(grippers):
            g_spec = grippers[idx]
            if isinstance(g_spec, dict):
                base_j = str(g_spec["base"])
                g_joints.append(base_j)
                for mimic in g_spec.get("mimic", ()):
                    g_joints.append(str(mimic[0]))
            elif isinstance(g_spec, (list, tuple)):
                g_joints.extend(str(j) for j in g_spec)
            else:
                g_joints.append(str(g_spec))
        joint_names.extend(g_joints)
        default_qpos.extend([gripper_scale[1]] * len(g_joints))

        # tcp2ee transforms TCP -> EE (so inv(tcp2ee)[:3, 3] == [+tcp_offset, 0, 0]).
        tcp_mat = [
            [1.0, 0.0, 0.0, -tcp_offset],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        tcp2ee[ee_link] = tcp_mat
        arm_meta: dict[str, Any] = {
            "arm_group": group_name,
            "arm_joints": arm_joints,
            "base_link": base_link,
            "ee_link": ee_link,
            "ee_joint": ee_joint,
            "gripper_joints": tuple(g_joints),
            "gripper_scale": list(gripper_scale),
            "gripper_min": 0.0,
            "tcp_offset": tcp_offset,
            "gripper_steps": gripper_steps if gripper_steps is not None else raw.get("gripper_steps", 10),
            "homestate": home,
            "rotate_lim": rotate_lim,
        }
        if ee_link in fingertip2ee:
            arm_meta["fingertip2ee"] = deepcopy(fingertip2ee[ee_link])
            arm_meta["fingertip_reference_joint_positions"] = {name: 0.0 for name in g_joints}
        if idx < len(grasp_perfect_list):
            gdirs = _grasp_mode_directions_from_wxyz(grasp_perfect_list[idx])
            if gdirs is not None:
                arm_meta["grasp_mode_directions"] = gdirs
        if expert:
            arm_meta["gripper_travel_time_constant"] = raw["expert_gripper_time_constant"]
        if arm_profile:
            arm_meta.update(deepcopy(raw["arm_profiles"][arm_profile].get(side, {})))
        manipulation[side] = arm_meta

    if arm_type == "dual" and planner_name == "curobo_planner" and len(arm_lists) == 2:
        both_config_path: str | None = None
        explicit_both_arms = (
            planner_yml.get("both_arms")
            if isinstance(planner_yml, dict)
            else None
        )
        if explicit_both_arms:
            both_config_path = str((root / explicit_both_arms).resolve())
            if not Path(both_config_path).is_file():
                raise FileNotFoundError(
                    f"Missing bimanual planner config: {both_config_path}"
                )
        elif (root / "curobo_both.yml").is_file():
            both_config_path = str((root / "curobo_both.yml").resolve())
        elif isinstance(planner_yml, dict) and "left" in planner_yml and "right" in planner_yml:
            left = (root / planner_yml["left"]).resolve()
            right = (root / planner_yml["right"]).resolve()
            shared = left.parent / "curobo_both.yml"
            if left.parent == right.parent and shared.is_file():
                both_config_path = str(shared)
            else:
                synth = _synthesize_both_arms_curobo_yml(root, left, right, raw.get("urdf_path"))
                if synth is not None:
                    both_config_path, _ = synth
        if both_config_path is not None:
            both_config_path = _apply_curobo_defaults_override(
                root.name, both_config_path, curobo_defaults
            )
            planner_doc = yaml.safe_load(
                Path(both_config_path).read_text(encoding="utf-8")
            ) or {}
            kinematics = (planner_doc.get("robot_cfg") or planner_doc).get(
                "kinematics"
            )
            if not isinstance(kinematics, dict):
                raise ValueError(
                    f"Bimanual planner config requires kinematics: {both_config_path}"
                )
            expected_frames = tuple(
                manipulation[side]["ee_link"] for side in arm_sides
            )
            tool_frames = tuple(
                str(frame)
                for frame in (kinematics.get("tool_frames") or expected_frames)
            )
            if tool_frames != expected_frames:
                raise ValueError(
                    "Dual-arm planner tool_frames must match arm EE links in order"
                )
            both_base_link = str(kinematics.get("base_link") or "footprint")
            b_opts = dict(planner_opts_base)
            b_opts["tool_frames"] = list(tool_frames)
            b_opts["base_link"] = both_base_link
            both_joints = tuple(
                joint
                for side in arm_sides
                for joint in manipulation[side]["arm_joints"]
            )
            control_groups.append(
                ControlGroupCfg(
                    name="both_arms",
                    joint_names=both_joints,
                    planner=_CuroboPlannerCfg(
                        name=planner_name,
                        options=b_opts,
                        config_path=both_config_path,
                        _tool_frame=tool_frames[0],
                    ),
                    tool_frame=tool_frames[0],
                    action_group="joint",
                    action_type=ActionType.QPOS,
                )
            )

    # The asset's camera calibration is shared with the IsaacSim embodiment.
    optics = raw.get("camera_optics")
    camera_parameters = {}
    if optics is not None:
        from roboevolve.configs import CONFIG_ROOT, read_config
        settings = {**read_config(CONFIG_ROOT / "world/sensor/aloha_capture.yml"), **(camera_settings or {})}
        camera_parameters = dict(width=int(settings["width"]), height=int(settings["height"]),
                                 vfov_deg=float(settings["vertical_fov"]),
                                 clipping_range=(float(optics["near"]), float(optics["far"])))
    if expert:
        raw["static_camera_list"] = []
        raw["dynamic_camera_list"] = [deepcopy(raw["mast_camera"])]
    # Cameras from the resolved asset configuration.
    camera_specs: dict[str, NeutralCameraSpec] = {}
    if include_sensors and spawn_cameras:
        for cam in raw.get("static_camera_list") or []:
            cname = str(cam["name"])
            camera_specs[cname] = NeutralCameraSpec(
                name=cname,
                **camera_parameters,
                kind="static",
                position=tuple(float(v) for v in cam["position"]),
                forward=tuple(float(v) for v in cam["forward"]),
                left=tuple(float(v) for v in cam.get("left", (-1.0, 0.0, 0.0))),
            )
        for cam in (*(raw.get("dynamic_camera_list") or ()), *(raw.get("wrist_camera_list") or ())):
            cname = str(cam["name"])
            camera_specs[cname] = NeutralCameraSpec(
                name=cname,
                **camera_parameters,
                kind="wrist",
                parent_link=str(cam["parent_link"]),
                frame_convention=str(cam.get("frame_convention", "sapien_camera")),
                local_position=tuple(float(v) for v in cam.get("local_position", (0.0, 0.0, 0.0))),
                local_orientation_wxyz=tuple(float(v) for v in cam.get("local_orientation", (1.0, 0.0, 0.0, 0.0))),
            )

    mobile = bool(raw.get("mobile", False))
    mobile_base = _parse_mobile_base_cfg(raw.get("mobile_base"))
    if mobile and mobile_base is not None:
        chassis_link = str(mobile_base["base_link"])
        control_groups.append(
            ControlGroupCfg(
                name="chassis",
                joint_names=(),
                action_group="chassis",
                action_type=ActionType.POSE,
                planner=PlannerCfg(
                    "navigator_planner",
                    {"base_link": chassis_link, **mobile_base["navigation"]},
                ),
                tool_frame=chassis_link,
            )
        )

    layout_collision = None
    urdf_rel = raw.get("urdf_path")
    if urdf_rel:
        urdf_path = (root / urdf_rel).resolve()
        if urdf_path.is_file():
            import xml.etree.ElementTree as ET
            jpos = {
                j.get("name"): 0.0
                for j in ET.parse(urdf_path).getroot().findall("joint")
                if j.get("type") != "fixed" and j.get("name")
            }
            jpos.update(dict(zip(joint_names, default_qpos)))
            layout_collision = {
                "urdf_path": str(urdf_path),
                "packages": {root.name: str(root)},
                "joint_positions": jpos,
            }


    fix_base = bool(raw.get("fix_base", not mobile))
    raw_import = dict(raw.get("lambdasim_import") or {})

    # Safety guard: mobile embodiments (e.g. navigation tasks) keep all wheel/chassis joints active.
    if mobile:
        collapse_fixed = bool(raw_import.get("collapse_fixed_joints", embodiment_defaults.get("collapse_fixed_joints", False)))
        locked_joints = tuple(str(j) for j in (raw_import.get("locked_joints") or ()))
    else:
        collapse_fixed = bool(
            raw_import.get("collapse_fixed_joints", embodiment_defaults.get("collapse_fixed_joints", False))
        )
        locked_raw = raw_import.get("locked_joints", embodiment_defaults.get("locked_joints", ()))
        locked_joints = tuple(str(j) for j in (locked_raw or ()))

    def _opt_float_or_list(val: Any):
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return [float(v) for v in val]
        return float(val)

    initial_positions = dict(raw.get("initial_joint_positions") or {})
    default_qpos = [float(initial_positions.get(joint, value)) for joint, value in zip(joint_names, default_qpos)]
    if layout_collision is not None:
        layout_collision["joint_positions"].update(initial_positions)
    metadata = {
        "initial_joint_positions": initial_positions,
        "embodiment": root.name,
        "layout_collision": layout_collision,
        "robot_name": str(raw.get("robot_name", root.name)),
        "arm_type": arm_type,
        "mobile": mobile,
        "fix_base": fix_base,
        "disable_gravity": bool(embodiment_defaults.get("disable_gravity", raw.get("disable_gravity", not mobile))),
        "base_mass": embodiment_defaults.get("base_mass"),
        "base_inertia_diag": embodiment_defaults.get("base_inertia_diag"),
        "disabled_collision_links": tuple(str(v) for v in (embodiment_defaults.get("disabled_collision_links") or ())),
        "self_collision": raw.get("self_collision"),
        "joint_stiffness": _opt_float_or_list(embodiment_defaults.get("joint_stiffness", raw.get("joint_stiffness"))),
        "joint_damping": _opt_float_or_list(embodiment_defaults.get("joint_damping", raw.get("joint_damping"))),
        "joint_max_force": _opt_float_or_list(embodiment_defaults.get("joint_max_force", raw.get("joint_max_force"))),
        "gripper_stiffness": _opt_float_or_list(embodiment_defaults.get("gripper_stiffness", raw.get("gripper_stiffness"))),
        "gripper_damping": _opt_float_or_list(embodiment_defaults.get("gripper_damping", raw.get("gripper_damping"))),
        "gripper_max_force": _opt_float_or_list(embodiment_defaults.get("gripper_max_force", raw.get("gripper_max_force"))),
        "joint_armature": _opt_float_or_list(embodiment_defaults.get("joint_armature", raw.get("joint_armature"))),
        "joint_passive_damping": _opt_float_or_list(
            embodiment_defaults.get("joint_passive_damping", raw.get("joint_passive_damping"))
        ),
        "gripper_armature": _opt_float_or_list(embodiment_defaults.get("gripper_armature", raw.get("gripper_armature"))),
        "gripper_passive_damping": _opt_float_or_list(
            embodiment_defaults.get("gripper_passive_damping", raw.get("gripper_passive_damping"))
        ),
        "gripper_links": tuple(str(v) for v in (embodiment_defaults.get("gripper_links") or ())),
        "gripper_friction": _opt_float_or_list(embodiment_defaults.get("gripper_friction")),
        "auxiliary_joint_drives": dict(raw.get("auxiliary_joint_drives") or {}),
        "collapse_fixed_joints": collapse_fixed,
        "locked_joints": locked_joints,
        "manipulation": manipulation,
        "arms": manipulation,
        "fingertip2ee": fingertip2ee,
        "mobile_base": mobile_base if mobile else None,
        "default_qpos": default_qpos,
        "cameras": camera_specs,
    }
    return BaseRobotCfg(
        name=name,
        joint_names=tuple(joint_names),
        asset_path=asset_path,
        pose=pose,
        metadata=metadata,
        control_groups=tuple(control_groups),
        tcp2ee=tcp2ee,
    )
