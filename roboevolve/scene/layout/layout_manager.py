"""Process-local USD resource catalog and reference creation.

The manager deliberately does not create a resource pool prim.  A resource is
metadata for an external USD file; only an explicit :meth:`create_reference`
call authors a prim in the bound simulation stage.
"""
from __future__ import annotations


from dataclasses import dataclass, field
from enum import Enum
from functools import partial, wraps
import hashlib
import importlib.util
import json
import sys
from types import MappingProxyType
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable

import torch


class ResourceKind(str, Enum):
    ASSET = "Asset"
    RIGID_BODY = "RigidBody"
    ARTICULATION = "Articulation"
    SOFT_BODY = "SoftBody"
    BACKGROUND = "Background"
    MATERIAL = "Material"
    TEXTURE = "Texture"


@dataclass(frozen=True)
class Resource:
    name: str
    kind: ResourceKind
    usd_path: Path
    source_prim_path: str


@dataclass(frozen=True)
class InstanceBinding:
    """Committed native row order. Sparse actors retain their logical rows."""
    paths: tuple[str, ...]
    present_env_ids: tuple[int, ...] | None = None


def _pxr() -> tuple[Any, Any, Any, Any]:
    """Import USD lazily so importing the package remains possible without Kit."""
    try:
        from pxr import Sdf, Usd, UsdGeom, Gf
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError("LayoutManager requires the pxr USD Python bindings.") from exc
    return Sdf, Usd, UsdGeom, Gf


@dataclass(frozen=True)
class ActorResource:
    """Catalog entry; metadata and point tensors are shared read-only values."""
    resource: Resource
    metadata: Mapping[str, Any]
    points: Mapping[str, torch.Tensor]
    point_bases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class BackgroundResource:
    """External background file; HDR textures are not USD references."""
    kind: str
    path: Path
    resource: Resource | None = None


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass
class ResourceManagerCfg:
    assets_root: str | Path | None = None


class ResourceManager:
    """A stage-local catalog of external USD resources."""

    def __init__(self, stage: Any | None = None, *, cfg: ResourceManagerCfg | None = None, assets_root: str | Path | None = None) -> None:
        if cfg is not None and assets_root is not None:
            raise TypeError("Pass ResourceManagerCfg or assets_root, not both")
        self.cfg = cfg if cfg is not None else ResourceManagerCfg(assets_root=assets_root)
        self.assets_root = Path(self.cfg.assets_root or Path(__file__).resolve().parents[3] / "assets").resolve()
        self._actors: dict[Any, ActorResource] = {}
        self._actor_paths: dict[tuple[str, str], Path] = {}
        self._catalog: dict[tuple[str, str], tuple[Path, ...]] = {}
        self._robots: dict[Path, Any] = {}
        self._backgrounds: dict[tuple[str, Path], BackgroundResource] = {}
        self._stage = None
        self._structure = None
        self._source_structures = {}
        self._instance_paths: dict[str, tuple[str, ...]] = {}
        self._bindings: dict[str, dict[str, InstanceBinding | str]] = {}
        self._path_listener = None
        self._resources: dict[str, Resource] = {}
        self._bbox_cache: dict[tuple[Resource, bool], Any] = {}
        self._source_stages: dict[Path, Any] = {}
        self._collision_geometry = {}
        self._metadata_files = {}
        self._validated_visuals = set()
        self._prepared = {}
        self._descriptions = {}
        self._processors = []
        from .utils.actor_normalization import normalized_actor_usd
        self.register_processor("canonical_usd", partial(normalized_actor_usd, open_source=self._open_source))
        self._closed = False
        if stage is not None:
            self.bind_stage(stage)

    def register_processor(self, name, processor):
        """Register resource preparation before any asset is prepared."""
        if self._prepared:
            raise RuntimeError("Resource processors are sealed after preparation")
        if not callable(processor) or any(key == name for key, _ in self._processors):
            raise ValueError("Resource processor must be callable and uniquely named")
        self._processors.append((name, processor))

    def read_metadata(self, path, filename="metadata.json"):
        """Read asset descriptions through this catalog, including pre-USD audits."""
        self._check_open()
        path = Path(path).resolve()
        path = (path if path.is_dir() else path.parent) / filename
        if path not in self._metadata_files:
            with path.open(encoding="utf-8") as stream:
                self._metadata_files[path] = json.load(stream)
        from copy import deepcopy
        return deepcopy(self._metadata_files[path])

    def prepare_actor(self, entry):
        """Single processing port shared by description, cloning and runtime edits."""
        self._check_open()
        if entry.metadata.get('physics') == 'prim':
            return entry
        key = entry.resource
        if key not in self._prepared:
            from dataclasses import replace
            current = entry
            for name, processor in self._processors:
                path = Path(processor(current)).resolve()
                if path != current.resource.usd_path:
                    resource = self.load(path, name="prepared_" + hashlib.sha256(
                        f"{key.usd_path}:{name}:{path}".encode()).hexdigest()[:20],
                        kind=key.kind, source_prim_path=current.resource.source_prim_path)
                    current = replace(current, resource=resource)
            self._prepared[key] = current
        return self._prepared[key]

    def describe_actor(self, kind, paths):
        """Return detached descriptions backed by this manager's prepared resource."""
        from .asset_info import AssetInfo, AssetInfoBatch
        if isinstance(paths, (tuple, list)):
            if not paths:
                raise ValueError("Asset batch must not be empty")
            return AssetInfoBatch(tuple(self.describe_actor(kind, path) for path in paths))
        entry = self.load_actor(kind, paths)
        if entry.resource not in self._descriptions:
            from pxr import UsdGeom, UsdPhysics
            from roboevolve.utils.usd_structure import schema_prims
            prepared = self.prepare_actor(entry)
            stage = self._open_source(prepared.resource.usd_path)
            root = stage.GetPrimAtPath(prepared.resource.source_prim_path)
            bodies = {prim.GetName(): str(prim.GetPath()).removeprefix(str(root.GetPath()))
                      for prim in schema_prims(root, UsdPhysics.RigidBodyAPI)}
            xforms = UsdGeom.XformCache()
            body_frames = {name: torch.tensor(xforms.GetLocalToWorldTransform(
                stage.GetPrimAtPath(str(root.GetPath()) + body)), dtype=torch.float64).T
                for name, body in bodies.items()}
            path = entry.resource.usd_path.parent
            metadata = self.read_metadata(path)
            model = self.read_metadata(path, "model_data.json") if (path / "model_data.json").is_file() else {}
            if tuple(metadata.get("scale", (1., 1., 1.))) != (1., 1., 1.):
                raise ValueError(f"AssetInfo requires a metric, unit-scale asset: {path}")
            self._descriptions[entry.resource] = AssetInfo(path, metadata, model,
                self.get_bbox(prepared.resource, include_root_transform=False), bodies, body_frames)
        # Configuration consumers may edit their copy, never the shared catalog.
        from copy import deepcopy
        return deepcopy(self._descriptions[entry.resource])

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def resolve_actor_path(self, actor_type: str, res_path: str | Path) -> Path:
        """Resolve an actor ID/directory/USD relative to objects/<type>."""
        self._check_open()
        key = (actor_type, str(res_path))
        if key in self._actor_paths:
            return self._actor_paths[key]
        root = (self.assets_root / "objects" / actor_type).resolve()
        path = Path(res_path).expanduser()
        if not path.is_absolute():
            path = (root / path).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Relative actor paths must stay inside their asset type directory.")
        if path.is_dir():
            path = path / "object.usd"
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        self._actor_paths[key] = path
        self._actor_paths[actor_type, str(path)] = path
        return path

    def actor_candidates(self, actor_type: str, pattern: str) -> tuple[Path, ...]:
        """Cache sorted asset IDs; a model directory selects all of its IDs."""
        self._check_open()
        key = (actor_type, pattern)
        if key not in self._catalog:
            root = (self.assets_root / "objects" / actor_type).resolve()
            if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
                raise ValueError("Random asset patterns must be relative to objects/<type>.")
            matches = []
            for path in root.glob(pattern):
                if path.is_file() and path.name == "object.usd":
                    matches.append(path.resolve())
                elif path.is_dir():
                    matches.extend(p.resolve() for p in path.rglob("object.usd"))
            values = tuple(sorted(set(matches)))
            if not values:
                raise FileNotFoundError(f"No actor assets match {root / pattern}")
            self._catalog[key] = values
        return self._catalog[key]

    def load_actor(self, actor_type: str, res_path: str | Path) -> ActorResource:
        path = self.resolve_actor_path(actor_type, res_path)
        cache_key = ('prim', path) if actor_type == 'prim' else path
        if cache_key in self._actors:
            return self._actors[cache_key]
        if actor_type == 'prim':
            resource = self.load(path, name='prim_' + hashlib.sha256(str(path).encode()).hexdigest()[:20],
                                 kind=ResourceKind.ASSET)
            entry = ActorResource(resource, _freeze({'physics': 'prim', 'scale': [1., 1., 1.],
                                  'source_prim_path': resource.source_prim_path}), MappingProxyType({}), MappingProxyType({}))
            self._actors[cache_key] = entry
            return entry
        metadata_path = path.with_name("metadata.json")
        metadata = self.read_metadata(path)
        if not isinstance(metadata, dict):
            raise ValueError(f"Actor metadata must be an object: {metadata_path}")
        physics = metadata.get("physics", "rigid")
        kinds = {"static": ResourceKind.ASSET, "rigid": ResourceKind.RIGID_BODY,
                 "articulation": ResourceKind.ARTICULATION, "flexible": ResourceKind.SOFT_BODY}
        if physics not in kinds:
            raise ValueError(f"Unknown actor physics kind: {physics!r}")
        resource = self.load(path, name="asset_" + hashlib.sha256(str(path).encode()).hexdigest()[:20],
                             kind=kinds[physics], source_prim_path=metadata.get("source_prim_path"))
        # Reuse Actor's rigid-transform validation once per asset, not once per instance.
        from roboevolve.scene.actor.actors.base_actor import BaseActor, BaseActorCfg
        if physics == "articulation":
            from roboevolve.scene.actor.actors.articulation import parse_link_points
            points, bases = parse_link_points(metadata.get("points", {}))
        else:
            parser = BaseActor(BaseActorCfg(points=metadata.get("points", {})))
            points, bases = parser._points, {}
        entry = ActorResource(resource, _freeze(metadata), MappingProxyType(points), MappingProxyType(bases))
        self._actors[path] = entry
        return entry

    def load_robot(self, res_path: str | Path) -> Any:
        """Load an embodiment's own robot.py once, including hyphenated names."""
        self._check_open()
        path = Path(res_path).expanduser()
        if not path.is_absolute():
            root = self.assets_root / "embodiments"
            path = (root / path).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Robot paths must stay inside assets/embodiments.")
        if path.is_dir():
            path = path / "robot.py"
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if path not in self._robots:
            name = "evolve_embodiment_" + hashlib.sha256(str(path).encode()).hexdigest()[:20]
            module = sys.modules.get(name)
            if module is None:
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                try:
                    spec.loader.exec_module(module)
                    if factory := getattr(module, "make_robot_cfg", None):
                        # Different embodiments can share the very same USD.
                        @wraps(factory)
                        def make_robot_cfg(*args, **kwargs):
                            cfg = factory(*args, **kwargs)
                            cfg.metadata = {"embodiment": path.parent.name, **cfg.metadata}
                            return cfg

                        module.make_robot_cfg = make_robot_cfg
                except BaseException:
                    sys.modules.pop(name, None)
                    raise
            self._robots[path] = module
        return self._robots[path]

    @property
    def stage(self) -> Any | None:
        return self._stage

    def load_background(self, kind: str, res_path: str | Path) -> BackgroundResource:
        """Resolve/cache HDR, PLY and USD paths relative to their asset directories."""
        self._check_open()
        if kind not in {"hdr", "usd", "3dgs"}:
            raise ValueError(f"Unknown background resource kind: {kind!r}")
        path = Path(res_path).expanduser()
        if not path.is_absolute():
            folder = {"hdr": "hdr", "3dgs": "3DGS/pointcloud", "usd": "usd"}[kind]
            root = (self.assets_root / "background" / folder).resolve()
            # Calibrated HDRs ship with their scans, separately from standalone environments.
            if kind == "hdr" and not (root / path).is_file():
                root = (self.assets_root / "background/3DGS/lighting").resolve()
            path = (root / path).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Relative background paths must stay inside their asset directory.")
        if path.is_dir() and kind == "usd":
            path = path / "scene.usda"
        elif path.is_dir() and kind == "3dgs":
            candidates = [path / name for name in ("3dgs_compressed.ply", "point_cloud.ply")]
            found = [p for p in candidates if p.is_file()]
            if len(found) != 1:
                raise ValueError(f"Specify an explicit PLY path; found {len(found)} known PLYs in {path}")
            path = found[0]
        # The same compressed-to-full fallback applies to direct and pooled backgrounds.
        if kind == "3dgs" and not path.is_file() and path.name.endswith("_compressed.ply"):
            path = path.with_name(path.name.removesuffix("_compressed.ply") + ".ply")
        path = path.resolve()
        key = (kind, path)
        if key in self._backgrounds:
            return self._backgrounds[key]
        if not path.is_file():
            raise FileNotFoundError(path)
        resource = None
        if kind == "3dgs":
            if path.suffix.lower() != ".ply":
                raise ValueError("3DGS backgrounds require a PLY file for CameraMix3DGS")
        elif kind == "hdr":
            if path.suffix.lower() not in {".hdr", ".exr"}:
                raise ValueError("HDR backgrounds require a .hdr or .exr texture.")
        else:
            resource = self.load(path, kind=ResourceKind.BACKGROUND,
                name="background_" + hashlib.sha256(str(path).encode()).hexdigest()[:20])
        entry = BackgroundResource(kind, path, resource)
        self._backgrounds[key] = entry
        return entry

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("LayoutManager is closed.")

    def bind_stage(self, stage: Any) -> None:
        self._check_open()
        if stage is None:
            raise TypeError("stage must not be None.")
        if self._stage is not None and self._stage is not stage:
            raise ValueError("LayoutManager is already bound to a different Stage.")
        self._stage = stage
        if self._structure is None and hasattr(stage, "GetPseudoRoot"):
            from pxr import Tf, Usd
            from roboevolve.utils.usd_structure import StageStructure
            self._structure = StageStructure(stage)
            self._path_listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged,
                                                     self._on_instance_paths_changed, stage)

    def rigid_body_paths(self, stage):
        """Resolve live bodies in USD order after clone creation, before native views exist."""
        from pxr import UsdPhysics
        self._check_open()
        if stage is not self._stage:
            raise ValueError("Rigid body lookup requires the bound stage")
        paths = self._structure.paths(stage.GetPseudoRoot(), UsdPhysics.RigidBodyAPI, proxies=True)
        return [path for path in paths if UsdPhysics.RigidBodyAPI(
            stage.GetPrimAtPath(path)).GetRigidBodyEnabledAttr().Get() is not False]

    def instance_paths(self, expression: str, *, num_envs: int | None = None,
                       prim_paths=None) -> tuple[str, ...]:
        """Read this stage's ordered instance paths, or validate explicit logical rows."""
        from roboevolve.utils.indexing import find_instance_paths, resolve_prim_paths

        self._check_open()
        if num_envs is not None and (type(num_envs) is not int or num_envs < 1):
            raise ValueError("num_envs must be an integer >= 1.")
        if prim_paths is not None and len(prim_paths):
            # Selected-env edits can reserve logical rows without authored USD prims.
            count = num_envs if num_envs is not None else (1 if isinstance(prim_paths, str) else len(prim_paths))
            return resolve_prim_paths(prim_paths, expression, count)
        if self._stage is None:
            raise RuntimeError("Instance path lookup requires a bound stage.")
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("Instance path lookup requires a nonempty USD expression.")
        from isaaclab.cloner.cloner_cfg import expand_env_regex_ns

        key = expand_env_regex_ns(expression)
        cache = self._instance_paths
        if key not in cache:
            cache[key] = find_instance_paths(key, stage=self._stage)
        paths = cache[key]
        if num_envs is not None and len(paths) != num_envs:
            raise ValueError(f"Expected one unique prim path per environment ({num_envs}), got {len(paths)}.")
        return paths

    def publish_instance_bindings(self, kind: str, bindings: Mapping[str, InstanceBinding | str]) -> None:
        """Publish one owner's bindings after native initialization succeeds."""
        self._check_open()
        self._bindings[kind] = dict(bindings)

    def instance_binding(self, kind: str, name: str) -> InstanceBinding:
        """Look up a bound component. Multi-body sensor selectors resolve on demand."""
        self._check_open()
        value = self._bindings[kind][name]
        return InstanceBinding(self.instance_paths(value)) if isinstance(value, str) else value

    def forget_instance_binding(self, kind: str, name: str | None = None) -> None:
        if name is None:
            self._bindings.pop(kind, None)
        elif kind in self._bindings:
            self._bindings[kind].pop(name, None)

    def _on_instance_paths_changed(self, notice, stage):
        if not self._instance_paths and not self._structure.cache:
            return
        # Pose and render-product values change frequently without editing the tree.
        resynced = notice.GetResyncedPaths()
        if (any(p.IsPrimPath() or p.IsAbsoluteRootPath() for p in resynced)
                or any((p.IsPrimPath() or p.IsAbsoluteRootPath())
                       and set(notice.GetChangedFields(p)) & {"primOrder", "apiSchemas", "typeName"}
                       for p in notice.GetChangedInfoOnlyPaths())):
            self._instance_paths.clear()
            self._structure.cache.clear()
        elif any(p.name in self._structure.attributes for p in resynced):
            self._structure.cache.clear()

    @staticmethod
    def _name(value: str | None, path: Path) -> str:
        name = path.stem if value is None else str(value).strip()
        if not name or "/" in name or "\\" in name:
            raise ValueError("Resource name must be a non-empty single path component.")
        return name

    def validate_visual(self, path, inputs):
        from .utils.visuals import _validate_asset

        self._check_open()
        key = path, inputs
        if key not in self._validated_visuals:
            _validate_asset(path, inputs, stage=self.source_stage(path))
            self._validated_visuals.add(key)

    def source_stage(self, path: str | Path) -> Any:
        """Borrow a read-only asset stage for this catalog's lifetime."""
        self._check_open()
        path = Path(path)
        if path not in self._source_stages:
            path = path.resolve()
        return self._open_source(path)

    def _open_source(self, path: Path) -> Any:
        _, Usd, _, _ = _pxr()
        stage = self._source_stages.get(path)
        if stage is None:
            stage = Usd.Stage.Open(str(path))
            if stage is None:
                raise ValueError(f"Unable to open USD asset: {path}")
            from roboevolve.utils.usd_structure import StageStructure
            self._source_structures[path] = StageStructure(stage)
            self._source_stages[path] = stage
        return stage

    @staticmethod
    def _select_source_prim(stage: Any, explicit: str | None) -> str:
        if explicit is not None:
            path = str(explicit)
            if not path.startswith("/") or path == "/":
                raise ValueError("source_prim_path must be an absolute non-root prim path.")
        else:
            default = stage.GetDefaultPrim()
            if default and default.IsValid():
                path = str(default.GetPath())
            else:
                roots = [p for p in stage.GetPseudoRoot().GetChildren() if p.IsDefined()]
                if len(roots) != 1:
                    raise ValueError(
                        "USD asset must have a defaultPrim or exactly one defined root prim."
                    )
                path = str(roots[0].GetPath())
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.IsDefined():
            raise ValueError(f"USD source prim does not exist: {path}")
        if not prim.IsActive():
            raise ValueError(f"USD source prim is inactive: {path}")
        return path

    def load(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        kind: ResourceKind = ResourceKind.ASSET,
        source_prim_path: str | None = None,
    ) -> Resource:
        self._check_open()
        file_path = Path(path).expanduser().resolve()
        if file_path.suffix.lower() not in {".usd", ".usda", ".usdc"}:
            raise ValueError("Resource path must have a .usd, .usda, or .usdc suffix.")
        if not file_path.is_file():
            raise FileNotFoundError(file_path)
        try:
            resource_kind = kind if isinstance(kind, ResourceKind) else ResourceKind(kind)
        except ValueError as exc:
            raise ValueError(f"Unknown resource kind: {kind!r}") from exc
        resource_name = self._name(name, file_path)
        source = self._select_source_prim(self._open_source(file_path), source_prim_path)
        resource = Resource(resource_name, resource_kind, file_path, source)
        previous = self._resources.get(resource_name)
        if previous is not None:
            if previous.usd_path != file_path or previous.source_prim_path != source:
                raise ValueError(f"Resource name already refers to another asset: {resource_name!r}")
            if previous.kind != resource_kind:
                raise ValueError(f"Resource name already has kind {previous.kind.value!r}.")
            return previous
        self._resources[resource_name] = resource
        return resource

    def get(self, name: str) -> Resource:
        self._check_open()
        try:
            return self._resources[name]
        except KeyError as exc:
            raise KeyError(f"Unknown resource: {name!r}") from exc

    def list(self, kind: ResourceKind | None = None) -> tuple[Resource, ...]:
        self._check_open()
        if kind is None:
            return tuple(self._resources.values())
        resource_kind = kind if isinstance(kind, ResourceKind) else ResourceKind(kind)
        return tuple(r for r in self._resources.values() if r.kind is resource_kind)

    def _resolve_resource(self, resource: Resource | str) -> Resource:
        result = self.get(resource) if isinstance(resource, str) else resource
        registered = self._resources.get(result.name)
        if registered != result:
            raise ValueError("Resource is not registered with this LayoutManager.")
        return result

    def _preflight_path(self, prim_path: str) -> str:
        if self._stage is None:
            raise RuntimeError("LayoutManager is not bound to a Stage.")
        Sdf, _, _, _ = _pxr()
        path = str(prim_path)
        sdf_path = Sdf.Path(path)
        if not sdf_path.IsAbsolutePath() or not sdf_path.IsPrimPath() or path == "/":
            raise ValueError(f"Target prim path must be an absolute prim path: {path!r}")
        existing = self._stage.GetPrimAtPath(sdf_path)
        if existing and existing.IsValid():
            raise ValueError(f"Target prim already exists: {path}")
        ancestor = sdf_path.GetParentPath()
        while ancestor and ancestor != Sdf.Path("/"):
            prim = self._stage.GetPrimAtPath(ancestor)
            if prim and prim.IsValid() and not prim.IsActive():
                raise ValueError(f"Target ancestor is inactive: {ancestor}")
            ancestor = ancestor.GetParentPath()
        return path

    def _missing_ancestors(self, path: str) -> list[str]:
        Sdf, _, _, _ = _pxr()
        result: list[str] = []
        ancestor = Sdf.Path(path).GetParentPath()
        while ancestor and ancestor != Sdf.Path("/"):
            prim = self._stage.GetPrimAtPath(ancestor)
            if not prim or not prim.IsValid():
                result.append(str(ancestor))
            ancestor = ancestor.GetParentPath()
        return result

    def _cleanup_empty_ancestors(self, paths: Iterable[str]) -> None:
        Sdf, _, _, _ = _pxr()
        for value in sorted(set(paths), key=lambda p: p.count("/"), reverse=True):
            path = Sdf.Path(value)
            prim = self._stage.GetPrimAtPath(path)
            if prim and prim.IsValid() and not prim.GetChildren():
                self._stage.RemovePrim(path)

    def _create_reference_unchecked(self, resource: Resource, path: str, instanceable: bool | None) -> Any:
        prim = self._stage.DefinePrim(path)
        try:
            refs = prim.GetReferences()
            if not refs.AddReference(str(resource.usd_path), resource.source_prim_path):
                raise RuntimeError(f"Unable to add USD reference for {resource.name!r}.")
            if instanceable is not None:
                prim.SetInstanceable(bool(instanceable))
            return prim
        except BaseException:
            self._stage.RemovePrim(path)
            raise

    def create_reference(
        self,
        resource: Resource | str,
        prim_path: str,
        *,
        instanceable: bool | None = None,
    ) -> Any:
        self._check_open()
        resolved = self._resolve_resource(resource)
        path = self._preflight_path(prim_path)
        ancestors = self._missing_ancestors(path)
        try:
            return self._create_reference_unchecked(resolved, path, instanceable)
        except BaseException:
            self._cleanup_empty_ancestors(ancestors)
            raise

    def create_references(
        self,
        resource: Resource | str | Iterable[Resource | str],
        prim_paths: Iterable[str],
        *,
        instanceable: bool | None = None,
    ) -> tuple[Any, ...]:
        self._check_open()
        paths = tuple(self._preflight_path(path) for path in prim_paths)
        resources = (resource,) * len(paths) if isinstance(resource, (Resource, str)) else tuple(resource)
        if len(resources) != len(paths):
            raise ValueError("Expected one resource per target prim path")
        resolved = tuple(self._resolve_resource(item) for item in resources)
        if len(set(paths)) != len(paths):
            raise ValueError("create_references() received duplicate prim paths.")
        ancestors = [ancestor for path in paths for ancestor in self._missing_ancestors(path)]
        created: list[str] = []
        try:
            result = []
            for item, path in zip(resolved, paths):
                result.append(self._create_reference_unchecked(item, path, instanceable))
                created.append(path)
            return tuple(result)
        except BaseException:
            for path in reversed(created):
                self._stage.RemovePrim(path)
            self._cleanup_empty_ancestors(ancestors)
            raise

    def create_env_references(self, resources, relative_prim_path, env_prim_paths, *, instanceable=None):
        """Author different assets at the same relative prim path in selected envs atomically."""
        from pathlib import PurePosixPath
        path = PurePosixPath(relative_prim_path)
        if path.is_absolute() or not path.parts or any(p in (".", "..") for p in str(relative_prim_path).split("/")):
            raise ValueError("relative_prim_path must stay inside each environment")
        return self.create_references(resources, (str(PurePosixPath(env) / path) for env in env_prim_paths),
                                      instanceable=instanceable)

    def get_bbox(self, resource: Resource | str, *, include_root_transform: bool = True) -> Any:
        """Return the source asset's local ``[min, max]`` bounding box.

        The default includes the source root's authored transform, which is
        part of the geometry seen after composing a reference.  Set
        ``include_root_transform=False`` when the caller will replace the
        reference root transform and needs the untransformed descendant box.
        A clone is returned so callers cannot corrupt the manager's cache.
        """
        self._check_open()
        resolved = self._resolve_resource(resource)
        cache_key = (resolved, include_root_transform)
        cached = self._bbox_cache.get(cache_key)
        if cached is not None:
            return cached.clone()
        _, Usd, UsdGeom, _ = _pxr()
        stage = self._open_source(resolved.usd_path)
        root = stage.GetPrimAtPath(resolved.source_prim_path)
        if not root or not root.IsValid() or not root.IsActive():
            raise ValueError(f"USD source prim is unavailable: {resolved.source_prim_path}")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        bound = (
            cache.ComputeLocalBound(root)
            if include_root_transform
            else cache.ComputeUntransformedBound(root)
        )
        aligned = bound.ComputeAlignedRange()
        if aligned.IsEmpty():
            raise ValueError(f"Resource has no geometric extent: {resolved.name!r}")
        tensor = torch.tensor([list(aligned.GetMin()), list(aligned.GetMax())], dtype=torch.float32)
        self._bbox_cache[cache_key] = tensor
        return tensor.clone()

    def get_bboxes(self, resources: Iterable[Resource]) -> torch.Tensor:
        """Materialize one env batch, reading each distinct resource only once."""
        resources = tuple(resources)
        actors = {entry.resource: entry for entry in self._actors.values()}
        boxes = {resource: self.get_bbox(
                     self.prepare_actor(actors[resource]).resource if resource in actors else resource,
                     include_root_transform=False)
                 for resource in dict.fromkeys(resources)}
        return torch.stack([boxes[resource] for resource in resources])

    def get_collision_geometry(self, entry):
        """Conservative convex parts of a rigid resource in its root frame."""
        from .collision_geometry import usd_collision_geometry
        if entry.metadata.get('physics', 'rigid') not in ('rigid', 'static'):
            return None
        resource = entry.resource
        key = ('usd', resource)
        if key not in self._collision_geometry:
            self._collision_geometry[key] = usd_collision_geometry(
                self._open_source(resource.usd_path), resource.source_prim_path)
        return self._collision_geometry[key]

    def get_robot_collision_geometry(self, spec):
        """Full URDF link geometry and initial FK, cached independently of poses."""
        from .collision_geometry import urdf_collision_geometry
        key = ('urdf', json.dumps(spec, sort_keys=True))
        if key not in self._collision_geometry:
            self._collision_geometry[key] = urdf_collision_geometry(spec)
        return self._collision_geometry[key]

    def close(self) -> None:
        if self._path_listener is not None:
            self._path_listener.Revoke()
            self._path_listener = None
        self._instance_paths.clear()
        self._bindings.clear()
        self._collision_geometry.clear()
        self._metadata_files.clear()
        self._validated_visuals.clear()
        self._processors.clear()
        self._prepared.clear()
        self._descriptions.clear()
        self._backgrounds.clear()
        self._actors.clear()
        self._actor_paths.clear()
        self._catalog.clear()
        self._robots.clear()
        self._resources.clear()
        self._bbox_cache.clear()
        self._source_stages.clear()
        self._source_structures.clear()
        self._structure = None
        self._closed = True



# Existing public name retained for catalog clients; layout state lives in BuildView.
LayoutManager = ResourceManager
