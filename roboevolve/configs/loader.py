"""Composable collection configuration, independent of simulation startup."""
from copy import deepcopy
import re
from pathlib import Path
from typing import Any, Mapping

from omegaconf import OmegaConf

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"
DEFAULT_COLLECT_CONFIG = CONFIG_ROOT / "script/collect/default.yml"
DEFAULT_BACKGROUND_CONFIG = CONFIG_ROOT / "world/background/3dgs.yml"
_DOCUMENT_CACHE = {}


def compose_config(path: str | Path, *, base: Any = None,
                   group_overrides: Mapping[str, str] | None = None,
                   _stack: tuple[Path, ...] = (), _sources: set[Path] | None = None):
    """Compose files and `group@package: variant` mounts in declaration order."""
    path = Path(path).expanduser().resolve()
    if path in _stack:
        raise ValueError(f"Configuration include cycle: {' -> '.join(map(str, (*_stack, path)))}")
    if _sources is not None:
        _sources.add(path)
    local = OmegaConf.load(path)
    if not OmegaConf.is_dict(local):
        raise ValueError(f"Configuration must be a mapping: {path}")
    defaults = local.pop("defaults", [])
    if not isinstance(defaults, (list, tuple)) and not OmegaConf.is_list(defaults):
        raise ValueError("defaults must be a list of relative YAML paths")
    entries = list(defaults)
    if "_self_" not in entries:
        entries.append("_self_")
    result = OmegaConf.merge({}, base or {})
    for entry in entries:
        if isinstance(entry, str):
            source = local if entry == "_self_" else compose_config(
                path.parent / entry, group_overrides=group_overrides, _stack=(*_stack, path), _sources=_sources)
            result = OmegaConf.merge(result, source)
        elif OmegaConf.is_dict(entry) and len(entry) == 1:
            mount, variant = next(iter(entry.items()))
            group, sep, package = mount.partition("@")
            if not sep or not group or not package or not re.fullmatch(r"[A-Za-z_]\w*(?:(?:\.[A-Za-z_]\w*)|(?:\[[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\]))*", package):
                raise ValueError("Config group entries must use group@package: variant")
            variant = (group_overrides or {}).get(mount, variant)
            if not isinstance(variant, str) or not variant:
                raise ValueError("Config group variant must be a nonempty filename")
            filename = Path(variant)
            if not filename.suffix:
                filename = filename.with_suffix(".yml")
            source = compose_config(path.parent / group / filename,
                group_overrides=group_overrides, _stack=(*_stack, path), _sources=_sources)
            # Switching formats replaces the namespace, preventing options from
            # the previous plugin from leaking into the newly selected format.
            OmegaConf.update(result, package, source, merge=False)
        else:
            raise ValueError("defaults entries must be filenames, _self_, or group@package mappings")
    return result


def resolve_config(config: Any, overrides: Mapping[str, Any] | None = None,
                   dotlist: list[str] | None = None) -> dict:
    merged = OmegaConf.merge(config, overrides or {}, OmegaConf.from_dotlist(dotlist or []))
    result = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    if not isinstance(result, dict):
        raise ValueError("Configuration must resolve to a mapping")
    return result


def save_config(path: str | Path, config: Mapping[str, Any]) -> None:
    """Write concrete values exclusively; never overwrite another collection."""
    value = resolve_config(OmegaConf.create(dict(config)))
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(OmegaConf.to_yaml(OmegaConf.create(value), resolve=True))


def _stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def read_config(path):
    """Read a composed YAML mapping; cache dependencies and return an owned copy."""
    path = Path(path).expanduser().resolve()
    cached = _DOCUMENT_CACHE.get(path)
    if cached is not None and all(file.is_file() and _stamp(file) == stamp for file, stamp in cached[0].items()):
        return deepcopy(cached[1])
    sources = set()
    value = resolve_config(compose_config(path, _sources=sources))
    if len(_DOCUMENT_CACHE) >= 16:
        _DOCUMENT_CACHE.pop(next(iter(_DOCUMENT_CACHE)))
    _DOCUMENT_CACHE[path] = ({file: _stamp(file) for file in sources}, value)
    return deepcopy(value)
