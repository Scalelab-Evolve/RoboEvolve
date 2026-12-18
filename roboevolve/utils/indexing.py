"""Shared environment indices, USD paths and native view row mappings.

Managers share concrete prim resolution and fixed-schema batch adapters here.
Isaac Lab owns backend selection and native asset initialization. World owns
view construction and topology transactions; these helpers only select paths
and map public asset rows.
"""
from __future__ import annotations

from operator import index
import re
from types import SimpleNamespace
from collections.abc import Mapping, Sequence
from typing import Any

from numbers import Number

import torch


def select_env_ids(env_ids: Any, count: int | None = None) -> tuple[int, ...]:
    """Validate ordered indices; count is required for all-env/slice selections.

    Without count, explicit indices are checked for integer type, nonnegative
    values and uniqueness. The world boundary must still validate their upper bound.
    """
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
        raise ValueError("count must be an integer >= 1.")
    if count is None and (env_ids is None or isinstance(env_ids, slice)):
        raise ValueError("count is required for all-env or slice selections.")
    if env_ids is None:
        return tuple(range(count))
    if isinstance(env_ids, slice):
        return tuple(range(count))[env_ids]
    if isinstance(env_ids, torch.Tensor):
        if env_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Environment indices must be integers.")
        env_ids = env_ids.tolist()
    if isinstance(env_ids, (str, bytes, bool)):
        raise TypeError("Environment indices must be integers.")
    try:
        values = (index(env_ids),)
    except TypeError:
        try:
            values = tuple(env_ids)
        except TypeError as exc:
            raise TypeError("env_ids must be an integer, slice, or integer iterable.") from exc
    ids: list[int] = []
    for value in values:
        if isinstance(value, bool):
            raise TypeError("Boolean values are not environment indices.")
        try:
            env_id = index(value)
        except TypeError as exc:
            raise TypeError("Environment indices must be integers.") from exc
        if env_id < 0:
            raise IndexError("Environment indices must be nonnegative.")
        if count is not None and env_id >= count:
            raise IndexError(f"Environment {env_id} is outside [0, {count}).")
        ids.append(env_id)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate environment indices are not allowed.")
    return tuple(ids)


_PRIM_COMPONENT = r"[A-Za-z_][A-Za-z0-9_]*"
_LITERAL_PRIM_PATH = re.compile(rf"(?:/{_PRIM_COMPONENT})+")
# Isaac Lab expands {ENV_REGEX_NS} to a single segment containing [^/]+.
_CLONE_PRIM_PATH = re.compile(
    rf"(?P<parent>(?:/{_PRIM_COMPONENT})*)/(?P<env>\w*\[\^/\]\+\w*)(?P<suffix>(?:/{_PRIM_COMPONENT})*)",
    re.ASCII,
)


def _stage_prim_paths(stage, expression: str) -> tuple[str, ...] | None:
    """Resolve literal paths in USD traversal order. Return None for general regexes."""
    if _LITERAL_PRIM_PATH.fullmatch(expression):
        prim = stage.GetPrimAtPath(expression)
        return (expression,) if prim and not prim.IsInPrototype() else ()
    match = _CLONE_PRIM_PATH.fullmatch(expression)
    if match is None:
        return None
    parent = stage.GetPrimAtPath(match["parent"] or "/")
    if not parent or parent.IsInPrototype():
        return ()
    from pxr import Usd

    env_name = re.compile(match["env"])
    suffix = match["suffix"]
    paths = []
    # Only visit the environment siblings. Preserve authored order, instance proxies
    # and inactive prims just as Isaac Lab's full-stage matcher does.
    for env in parent.GetFilteredChildren(Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        if env_name.fullmatch(env.GetName()):
            path = str(env.GetPath()) + suffix
            if stage.GetPrimAtPath(path):
                paths.append(path)
    return tuple(paths)


def find_instance_paths(expression: str, *, stage=None) -> tuple[str, ...]:
    """Return all authored matches, including an empty or multi-body batch."""
    from isaaclab import sim as sim_utils
    from isaaclab.cloner.cloner_cfg import expand_env_regex_ns

    expression = expand_env_regex_ns(expression)
    if stage is not None:
        paths = _stage_prim_paths(stage, expression)
        if paths is not None:
            return paths
        return tuple(sim_utils.find_matching_prim_paths(expression, stage=stage))
    return tuple(sim_utils.find_matching_prim_paths(expression))


def resolve_prim_paths(
    prim_paths: Sequence[str] | None,
    prim_expr: str | None,
    num_envs: int,
    *,
    stage: Any = None,
) -> tuple[str, ...]:
    """Resolve and validate one concrete USD path for every environment.

    ``prim_paths`` is preferred when a native Isaac Lab view already exposes
    its batch paths. A supplied stage supports direct lookup of literal paths
    and literal suffixes under clone roots. General expressions use Isaac Lab's
    matcher. The helper intentionally does not create or clone
    prims; that lifecycle remains owned by ``InteractiveScene`` and the
    resource manager.
    """
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
        raise ValueError("num_envs must be an integer >= 1.")
    if isinstance(prim_paths, str):
        paths = (prim_paths,)
    else:
        paths = tuple(prim_paths or ())
    if not paths:
        if not isinstance(prim_expr, str) or not prim_expr.strip():
            raise ValueError("prim_expr is required when prim_paths is empty.")
        paths = find_instance_paths(prim_expr, stage=stage)
    if len(paths) != num_envs or len(set(paths)) != len(paths):
        raise ValueError(
            f"Expected one unique prim path per environment ({num_envs}), got {len(paths)}."
        )
    if any(not isinstance(path, str) or not path.startswith("/") for path in paths):
        raise ValueError("prim_paths must contain absolute USD paths.")
    return paths


def find_scene_component(scene: Any, name: str, collections: Sequence[str]) -> Any | None:
    """Find a component in the declared Isaac Lab scene collections."""
    if scene is None:
        return None
    for collection_name in collections:
        collection = getattr(scene, collection_name)
        if name in collection:
            return collection[name]
    return None


def get_prim(path: str, *, stage: Any = None) -> Any:
    """Return a valid USD prim from the current Isaac Sim stage."""
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("path must be an absolute USD path.")
    if stage is None:
        from isaaclab import sim as sim_utils

        stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        raise KeyError(f"USD prim does not exist: {path!r}")
    return prim


def read_prim_pose(path: str, *, stage: Any = None) -> torch.Tensor:
    """Read a USD prim pose as ``[x, y, z, qx, qy, qz, qw]``."""
    from isaaclab import sim as sim_utils

    position, quaternion = sim_utils.resolve_prim_pose(get_prim(path, stage=stage))
    return torch.as_tensor((*position, *quaternion), dtype=torch.float32)


def write_prim_pose(path: str, pose: torch.Tensor, *, stage: Any = None) -> None:
    """Write a world-frame USD pose without creating a native physics view."""
    from isaaclab import sim as sim_utils
    from pxr import Gf, Usd, UsdGeom

    row = pose.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if row.numel() != 7 or not torch.isfinite(row).all():
        raise ValueError("pose must contain seven finite values.")
    prim = get_prim(path, stage=stage)
    world = Gf.Matrix4d(1.)
    world.SetRotate(Gf.Quatd(float(row[6]), Gf.Vec3d(*row[3:6].tolist())))
    world.SetTranslateOnly(Gf.Vec3d(*row[:3].tolist()))
    parent = prim.GetParent()
    if not parent.IsPseudoRoot() and not UsdGeom.Xformable(prim).GetResetXformStack():
        parent_world = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(parent)
        world = world * parent_world.GetInverse()
    quaternion = world.ExtractRotationQuat().GetNormalized()
    sim_utils.standardize_xform_ops(prim, translation=tuple(world.ExtractTranslation()),
        orientation=(*quaternion.GetImaginary(), quaternion.GetReal()))


def as_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    return value.torch


class TensorField:
    """The small read-only ProxyArray surface used by InteractiveScene."""

    def __init__(self, value):
        self.torch = value

    def __getattr__(self, name):
        return getattr(self.torch, name)


class BatchData:
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        owner = self.owner
        fields = [getattr(native.data, name) for _, native in owner.groups]
        # Native metadata is shared; only array fields carry environment rows.
        if fields[0] is None or isinstance(fields[0], (Number, str, torch.device)):
            return fields[0]
        samples = [as_tensor(value) for value in fields]
        if any(value.ndim == 0 for value in samples):
            return getattr(owner.groups[0][1].data, name)
        kind = owner.field_kind(name)
        names = getattr(owner, kind + "_names") if kind else None
        shape = list(samples[0].shape)
        shape[0] = owner.num_instances
        result = samples[0].new_zeros(shape)
        if name.endswith("pose_w") and shape[-1] == 7:
            result[..., 6] = 1
        for (envs, native), value in zip(owner.groups, samples):
            ids = torch.tensor(envs, device=result.device)
            if names is not None and value.ndim > 1:
                columns = torch.tensor(
                    [names.index(n) for n in getattr(native, kind + "_names")],
                    device=result.device,
                )
                result[ids[:, None], columns[None, :]] = value
            else:
                result[ids] = value
        return TensorField(result)


class NativeBatch:
    """Keep dense public env rows while owning only real physics instances."""

    def __init__(
        self, groups, num_envs, root_paths, *, joint_names=None, body_names=None
    ):
        self.groups = groups
        self.num_instances = num_envs
        self.device = groups[0][1].device
        self.root_paths = root_paths
        self.joint_names = list(
            getattr(groups[0][1], "joint_names", ())
            if joint_names is None
            else joint_names
        )
        self.body_names = list(
            groups[0][1].body_names if body_names is None else body_names
        )
        for _, native in groups:
            for kind, expected in (
                ("joint", self.joint_names),
                ("body", self.body_names),
            ):
                actual = list(getattr(native, kind + "_names", ()))
                if len(actual) != len(expected) or set(actual) != set(expected):
                    raise ValueError(
                        f"Native batch requires identical {kind} counts and names"
                    )
        # Only env rows may be absent. Never union or pad joint/link columns.
        self.root_body_names = {
            env: native.body_names[0] for envs, native in groups for env in envs
        }
        self.data = BatchData(self)
        self.actuators = SimpleNamespace(target_command=_Targets(self))
        self.is_fixed_base = getattr(groups[0][1], "is_fixed_base", False)
        self.cfg = groups[0][1].cfg

    @staticmethod
    def field_kind(name):
        if "joint" in name:
            return "joint"
        if name.startswith(("body_", "default_mass", "default_inertia")):
            return "body"
        return None

    @property
    def num_joints(self):
        return len(self.joint_names)

    @property
    def num_bodies(self):
        return len(self.body_names)

    def reset(self, env_ids=None):
        self.dispatch("reset", env_ids=env_ids)

    def update(self, dt):
        for _, native in self.groups:
            native.update(dt)

    def write_data_to_sim(self):
        for _, native in self.groups:
            native.write_data_to_sim()

    def dispatch(self, method, *, actuator=False, **kwargs):
        # full_data describes the upstream command; each native receives selected rows.
        kwargs.pop("full_data", None)
        requested = kwargs.pop("env_ids", None)
        if requested is None or isinstance(requested, slice):
            requested = list(range(self.num_instances))[requested or slice(None)]
        elif isinstance(requested, torch.Tensor):
            requested = requested.detach().cpu().tolist()
        else:
            requested = list(requested)
        kind = (
            "joint"
            if "joint" in method or actuator
            else ("body" if method == "set_masses_index" else None)
        )
        global_columns = kwargs.pop(kind + "_ids", None) if kind else None
        if global_columns is not None:
            global_columns = torch.as_tensor(global_columns).reshape(-1).tolist()
        for envs, native in self.groups:
            selected = [
                (row, envs.index(env))
                for row, env in enumerate(requested)
                if env in envs
            ]
            if not selected:
                continue
            rows, local = zip(*selected)
            args = dict(kwargs)
            for key, value in tuple(args.items()):
                if value is None or isinstance(value, (Number, str)):
                    continue
                tensor = as_tensor(value)
                if tensor.ndim == 0:
                    continue
                if tensor.shape[0] != len(requested):
                    raise ValueError(
                        f"{method}: expected {len(requested)} selected rows, got {tuple(tensor.shape)}"
                    )
                tensor = tensor[list(rows)]
                if kind and tensor.ndim > 1:
                    names = getattr(self, kind + "_names")
                    local_names = getattr(native, kind + "_names")
                    columns = [names.index(n) for n in local_names]
                    if global_columns is None:
                        tensor = tensor[:, columns]
                    else:
                        kept = [c for c in columns if c in global_columns]
                        tensor = tensor[:, [global_columns.index(c) for c in kept]]
                        args[kind + "_ids"] = torch.tensor(
                            [columns.index(c) for c in kept], device=self.device
                        )
                args[key] = tensor
            args["env_ids"] = torch.tensor(local, device=self.device)
            receiver = native.actuators.target_command if actuator else native
            getattr(receiver, method)(**args)

    def __getattr__(self, name):
        if name.endswith("_index") and name.startswith(("write_", "set_")):
            return lambda **kw: self.dispatch(name, **kw)
        raise AttributeError(name)


class _Targets:
    def __init__(self, owner):
        self.owner = owner

    def set_position_index(self, **kw):
        self.owner.dispatch("set_position_index", actuator=True, **kw)

    def set_velocity_index(self, **kw):
        self.owner.dispatch("set_velocity_index", actuator=True, **kw)


def partition_prim_paths(paths, *, match_paths=None):
    """Plan exact selections using Isaac Lab's portable path-expression subset.

    A wildcard batch is used only when the Stage contains exactly the requested
    paths. Otherwise concrete singleton paths avoid regex alternation (which is
    not supported by every backend). This never creates prims or physics views.
    """
    paths = tuple(paths)
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected nonempty unique prim paths")
    if any(not isinstance(path, str) or not path.startswith("/") for path in paths):
        raise ValueError("Expected absolute prim paths")
    if match_paths is None:
        from isaaclab.sim import find_matching_prim_paths

        match_paths = find_matching_prim_paths
    groups = {}
    for path in paths:
        expression = re.sub(r"/env_[0-9]+(?=/)", "/env_[^/]+", path)
        groups.setdefault(expression, []).append(path)
    result = []
    for expression, selected in groups.items():
        matched = tuple(match_paths(expression))
        if set(matched) == set(selected) and len(matched) == len(selected):
            result.append((expression, tuple(selected)))
        else:
            result.extend((path, (path,)) for path in selected)
    return tuple(result)


def native_env_ids(native, root_paths, num_envs):
    """Map an Isaac Lab asset's rows to envs without constructing engine views.

    Prefer concrete row paths when the asset exposes them. Assets without path
    metadata can use Isaac Lab's dense one-instance-per-scene-env contract only;
    a sparse batch must expose row identity rather than guess USD traversal order.
    """
    paths = getattr(native, "prim_paths", None)
    if paths is None:
        paths = getattr(getattr(native, "root_view", None), "prim_paths", None)
    if paths is not None:
        paths = tuple(str(path) for path in paths)
        reverse = {path: env for env, path in root_paths.items()}
        if len(paths) != len(reverse) or set(paths) != set(reverse):
            raise ValueError("Native row paths do not cover the requested instances")
        return tuple(reverse[path] for path in paths)
    count = native.num_instances
    if len(root_paths) == 1 and count == 1:
        return tuple(root_paths)
    if count == num_envs and set(root_paths) == set(range(num_envs)):
        return tuple(range(num_envs))
    raise NotImplementedError(
        "Isaac Lab asset must expose concrete row paths for a sparse native batch"
    )


__all__ = [
    "NativeBatch",
    "as_tensor",
    "partition_prim_paths",
    "native_env_ids",
    "find_scene_component",
    "get_prim",
    "read_prim_pose",
    "resolve_prim_paths",
    "select_env_ids",
    "write_prim_pose",
]
