"""Plugin contracts, extension lifecycle and tool registration without simulation handles."""
from __future__ import annotations

from roboevolve.utils.config import config_node, config_values, plugin_config
from inspect import signature, Parameter
from copy import deepcopy
from threading import RLock
from datetime import datetime, timezone


import torch
import json
from abc import ABC
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable
from collections.abc import Hashable, Mapping, Sequence
from contextvars import ContextVar
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
import sys
import tomllib
from roboevolve.runtime.service.service_manager import ServiceManager
from roboevolve.interface.action import compose_actions

@cache
def _core_packages():
    # In a checkout the build configuration is authoritative. An installed wheel
    # enumerates the same shipped packages in its distribution file list.
    root = Path(__file__).resolve().parents[2]
    config = root / "pyproject.toml"
    if config.is_file() and (root / "roboevolve" / "__init__.py").is_file():
        metadata = tomllib.loads(config.read_text())
        if metadata.get("project", {}).get("name") == "roboevolve":
            includes = metadata["tool"]["setuptools"]["packages"]["find"]["include"]
            return {name for name in includes if name == "plugin" or name.startswith("plugin.")}
    return {
        ".".join(path.parent.parts)
        for path in distribution("roboevolve").files or ()
        if path.parts[0] == "plugin" and path.name == "__init__.py"
    }


def _import_core(name):
    supplied = sys.modules.get(name)
    if supplied is not None and not getattr(supplied, "__file__", None) and not hasattr(supplied, "__path__"):
        # Callers can provide an already-created, in-memory registration module.
        return supplied
    # The benchmark is distributed separately. Only its declared registration
    # modules may participate in the built-in World loading protocol.
    if name in {"plugin.RoboRSIBench", "plugin.RoboRSIBench.core.navigation"}:
        try:
            entries = distribution("roborsibench").entry_points
        except PackageNotFoundError as exc:
            raise ModuleNotFoundError("Install RoboRSIBench to load the benchmark") from exc
        for entry in entries.select(group="roboevolve.benchmark", name=name):
            if entry.value == name:
                return entry.load()
    packages = _core_packages()
    if name not in packages:
        parent = name.rpartition(".")[0]
        if parent in packages:
            spec = find_spec(name)
            if spec is None or spec.submodule_search_locations is None:
                return import_module(name)
        raise ValueError(f"{name} is outside the supported plugin packages")
    return import_module(name)


@dataclass(frozen=True)
class ExecutionSpec:
    """Console scheduling policy, independent of tool name and category.

    observe permits inspection/diagnostics on busy or suspended environments.
    exclusive requires idle environments. reset/sync are session controls;
    actual commands still pass through the interpreter and Runtime validators.
    This policy does not change execution of calls inside a task closure.
    """

    console_dispatch: Literal["batch", "per_env"] = "batch"
    access: Literal["exclusive", "observe", "reset", "sync"] = "exclusive"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str = ""
    parameters: Mapping[str, Any] = field(default_factory=dict)
    category: str = "tool"
    positional_parameters: tuple[str, ...] = ()
    batch_parameters: tuple[str, ...] = ()
    batch_items: tuple[str, ...] = ()
    execution: ExecutionSpec = field(default_factory=ExecutionSpec)


class BaseTool(ABC):
    def __init__(self, spec: ToolSpec) -> None:
        object.__setattr__(self, "spec", spec)

    def run(self, observation: Any = None, **kwargs: Any) -> Any:
        """Compatibility hook for existing component tools."""
        raise NotImplementedError

    def __call__(self, observation: Any, args: Mapping[str, Any]) -> Any:
        return self.run(observation, **args)

    def invoke(self, observation: Any = None, arguments: Mapping[str, Any] | None = None) -> Any:
        """Return data, one command, or a generator driven only by SessionInterpreter.

        Registered tools receive an ordered env_ids tuple (also for N=1).
        Internals may calculate serially; each executable command covers the
        whole selected batch. Generators yield Action/Interaction and receive Observation via send();
        their return value is final data. This method never executes commands.
        """
        if arguments is None:
            values: Mapping[str, Any] = {}
        elif isinstance(arguments, Mapping):
            values = arguments
        else:
            raise TypeError("tool arguments must be a mapping or None")
        return self(observation, values)

    def close(self) -> None:
        """Release owned resources; stateless tools may keep the default."""
        return None


class FunctionTool(BaseTool):
    def __init__(self, spec: ToolSpec, function: Any) -> None:
        super().__init__(spec)
        self.function = function

    def __call__(self, observation: Any, args: Mapping[str, Any]) -> Any:
        return self.function(observation, args)


def tool(name: str, *, category: str = "tool", description: str = "", parameters=None,
         batch_parameters=(), batch_items=(), execution: ExecutionSpec = ExecutionSpec()):
    """Declare a tool; registration into a Manager is explicit and local."""
    def decorate(function):
        return FunctionTool(ToolSpec(name, description, parameters or {}, category,
                                    batch_parameters=tuple(batch_parameters), batch_items=tuple(batch_items),
                                    execution=execution), function)
    return decorate


@dataclass(frozen=True)
class CalculationRequest:
    observation: Any
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class PackedBatch:
    observation: Any
    arguments: Mapping[str, Any]
    layout: Any = None


@runtime_checkable
class BatchAdapter(Protocol):
    """Pure synchronous packing operations; no Runtime access or execution.

    A None key opts a request out of merging. pack retains enough layout to
    return exactly one value per original request, including multi-row calls.
    Tensor validation/conversion rules belong to the domain adapter.
    """

    def compatibility_key(self, request: CalculationRequest) -> Hashable | None: ...
    def pack(self, requests: Sequence[CalculationRequest]) -> PackedBatch: ...
    def unpack(self, result: Any, batch: PackedBatch) -> Sequence[Any]: ...


def split_arguments(arguments, parameters, count, items=()):
    """Split declared signals, including dotted paths and sequence wildcards.

    Structured signals preserve shared string options. Callables remain lazy:
    each env evaluates and selects its row only when the skill consumes it.
    """
    from roboevolve.utils.pose import Pose
    def select(value, index, name):
        if value is None or isinstance(value, str):
            return value
        if callable(value):
            return lambda: select(value(), index, name)
        if isinstance(value, dict):
            return {key: select(item, index, name + '.' + key) for key, item in value.items()}
        if isinstance(value, (list, tuple)) and count > 1:
            return type(value)(select(item, index, name) for item in value)
        data = value[:] if isinstance(value, Pose) else value
        if count > 1 and (not isinstance(data, torch.Tensor) or data.ndim < 1 or data.shape[0] != count):
            raise ValueError(f'{name} requires an explicit batch Tensor with {count} rows')
        if isinstance(data, torch.Tensor) and data.ndim > 0 and data.shape[0] == count:
            selected = data[index:index + 1]
            return Pose(selected) if isinstance(value, Pose) else selected
        return value

    def at_path(value, path, index, name):
        if not path:
            return select(value, index, name)
        if value is None:
            return None
        key, *tail = path
        if key == '*':
            if isinstance(value, dict):
                return {k: at_path(v, tail, index, name) for k, v in value.items()}
            return type(value)(at_path(v, tail, index, name) for v in value)
        if not isinstance(value, dict):
            if callable(value):
                return lambda: at_path(value(), path, index, name)
            raise TypeError(f'{name} requires a parameter mapping')
        result = dict(value)
        if key in result:
            result[key] = at_path(result[key], tail, index, name)
        return result

    rows = [dict(arguments) for _ in range(count)]
    for name in items:
        if name in arguments:
            value = arguments[name]
            if not isinstance(value, tuple) or len(value) != count:
                raise ValueError(f'{name} requires one result tuple item per selected env')
            for index, row in enumerate(rows):
                row[name] = value[index:index + 1]
    for name in parameters:
        for index, row in enumerate(rows):
            rows[index] = at_path(row, name.split('.'), index, name)
    return rows


# Installed only while a scheduler executes a tool calculation. Nested batched
# calls enqueue work; tools still have no Runtime submission capability.
calculation_dispatch = ContextVar("calculation_dispatch", default=None)


@dataclass
class PluginManagerCfg:
    module_options: dict[str, dict[str, Any]] = field(default_factory=dict)
    modules: list[str] = field(default_factory=list)


class PluginManager:
    def __init__(self, cfg: PluginManagerCfg | None = None, *, service_manager=None):
        self.cfg = cfg if cfg is not None else PluginManagerCfg()
        self.services = service_manager if service_manager is not None else ServiceManager()
        self._owns_services = service_manager is None
        self._tools = {}
        self._batch_adapters = {}
        self._closed = False
        self._modules = set()
        self._loaded_definitions = {}
        self._extensions = {}
        self._owned_extensions = set()
        self._loading_modules = set()
        self._registration_lock = RLock()
        self.registration_events = []
        self.config_revision = 0
        self._module_options = {self._module_name(name): dict(options)
                                for name, options in self.cfg.module_options.items()}
        self.cfg.module_options = deepcopy(self._module_options)

    @staticmethod
    def extension_type(target):
        """Load a plugin-owned service by its explicit module:attribute path."""
        module, separator, attribute = target.partition(":")
        if not separator or not attribute.isidentifier() or not all(p.isidentifier() for p in module.split(".")):
            raise ValueError("Extension target must be module:attribute")
        return getattr(import_module(module), attribute)

    def create_extension(self, name, target, **kwargs):
        """Create an owned extension whose close() releases its resources."""
        if self._closed:
            raise RuntimeError("PluginManager is closed")
        if name in self._extensions:
            raise ValueError(f"Extension already registered: {name}")
        instance = self.extension_type(target)(**kwargs)
        self._extensions[name] = instance
        self._owned_extensions.add(name)
        return instance

    def extension(self, name):
        if self._closed:
            raise RuntimeError("PluginManager is closed")
        return self._extensions[name]

    def register(self, tool: BaseTool, *, batch_adapter: BatchAdapter | None = None) -> BaseTool:
        if self._closed:
            raise RuntimeError("PluginManager is closed")
        if tool.spec.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.spec.name!r}")
        self._tools[tool.spec.name] = tool
        if batch_adapter is not None:
            self._batch_adapters[tool.spec.name] = batch_adapter
        return tool

    def batch_adapter(self, name):
        self.get(name)  # Also reject closed managers and unknown tools.
        return self._batch_adapters.get(name)

    @staticmethod
    def _module_name(path):
        if not isinstance(path, str):
            raise TypeError("Tool module paths must be strings")
        name = path.removeprefix("roboevolve.tools.").removeprefix("plugin.")
        if name == "datasets" or name.startswith("datasets."):
            name = "dataset" + name[len("datasets"):]

        if not name or any(not part.isidentifier() or part.startswith("_") for part in name.split(".")):
            raise ValueError(f"Invalid tool module path: {path!r}")
        return "plugin." + name

    def load_modules(self, paths=None, *, cfg=None, options=None):
        """Register a module/dependency transaction; keep configuration in memory only.

        Modules may expose resolve_config(cfg) to materialize and validate defaults.
        Legacy register keyword defaults are also recorded. Failed registrations
        restore configuration and close all newly owned tools and extensions.
        """
        with self._registration_lock:
            if self._closed:
                raise RuntimeError("PluginManager is closed")
            if cfg is not None and options is not None:
                raise TypeError("Pass plugin cfg or legacy options, not both")
            options = cfg if cfg is not None else options
            paths = tuple(options or {}) if paths is None else paths
            paths = (paths,) if isinstance(paths, str) else tuple(paths)
            outer = not self._loading_modules
            old_options = deepcopy(self._module_options)
            old_cfg = deepcopy(config_values(self.cfg.module_options))
            old_declared = list(self.cfg.modules)
            old_modules = self._modules.copy()
            old_tools, old_extensions = set(self._tools), set(self._extensions)
            try:
                for path, values in (options or {}).items():
                    name = self._module_name(path)
                    values = config_values(plugin_config(values))
                    if name in self._modules:
                        # Compare resolved defaults as well as explicit parameters.
                        values = self._resolve_module(self._loaded_definitions[name], values)
                        if values != self._module_options[name]:
                            raise ValueError(f"Cannot reconfigure loaded tool module: {name}")
                    self._module_options[name] = values
                for path in paths:
                    name = self._module_name(path)
                    if name in self._modules:
                        continue
                    if name in self._loading_modules:
                        raise ValueError(f"Circular tool module dependency: {name}")
                    self._loading_modules.add(name)
                    try:
                        module = _import_core(name)
                        if not callable(getattr(module, 'register', None)):
                            raise TypeError(f"{name} must expose register(manager)")
                        values = self._resolve_module(module, self._module_options.get(name, {}))
                        self._module_options[name] = values
                        parsed = plugin_config(values)
                        if "cfg" in signature(module.register).parameters:
                            module.register(self, cfg=parsed)
                        else:
                            module.register(self, **config_values(parsed))
                        self._modules.add(name)
                        self._loaded_definitions[name] = module
                        self.cfg.module_options[name] = deepcopy(values)
                        if name not in self.cfg.modules:
                            self.cfg.modules.append(name)
                    finally:
                        self._loading_modules.remove(name)
                if outer and self._modules != old_modules:
                    self.config_revision += 1
                    self.registration_events.append({
                        "revision": self.config_revision, "status": "registered",
                        "modules": sorted(self._modules - old_modules),
                        "time": datetime.now(timezone.utc).isoformat()})
            except BaseException as original:
                cleanup = []
                for key in reversed(tuple(self._tools)):
                    if key not in old_tools:
                        self._batch_adapters.pop(key, None)
                        try:
                            self._tools.pop(key).close()
                        except BaseException as exc:
                            cleanup.append(exc)
                for key in reversed(tuple(self._extensions)):
                    if key not in old_extensions:
                        extension = self._extensions.pop(key)
                        self._owned_extensions.discard(key)
                        try:
                            extension.close()
                        except BaseException as exc:
                            cleanup.append(exc)
                self._loaded_definitions = {k: self._loaded_definitions[k] for k in old_modules}
                self._modules = old_modules
                self._module_options = old_options
                self.cfg.module_options = old_cfg
                self.cfg.modules = old_declared
                if outer:
                    self.registration_events.append({"revision": self.config_revision,
                        "status": "failed", "modules": list(paths),
                        "time": datetime.now(timezone.utc).isoformat(),
                        "error": {"type": type(original).__name__, "message": str(original)}})
                if cleanup:
                    raise BaseExceptionGroup("Plugin registration and cleanup failed", [original, *cleanup])
                raise

    def configuration_snapshot(self):
        """Owned in-memory state; readers never observe a partial registration."""
        with self._registration_lock:
            return {'config': deepcopy(config_values(self.cfg)),
                    'revision': self.config_revision,
                    'events': deepcopy(self.registration_events)}

    @staticmethod
    def _resolve_module(module, values):
        resolver = getattr(module, "resolve_config", None)
        if resolver is not None:
            return config_values(plugin_config(resolver(plugin_config(values))))
        defaults = {name: parameter.default for name, parameter in signature(module.register).parameters.items()
                    if name not in ("manager", "cfg") and parameter.default is not Parameter.empty
                    and parameter.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)}
        return config_values(plugin_config(values, defaults=defaults))

    def create(self, name, factory, *args, **kwargs):
        value = factory(*args, **kwargs)
        return self.register(value)

    def get(self, name):
        if self._closed:
            raise RuntimeError("PluginManager is closed")
        return self._tools[name]

    def specs(self):
        return tuple(value.spec for value in self._tools.values())

    def invoke(self, name, arguments=None, observation=None, *, args=None):
        if args is not None:
            if arguments is not None:
                raise TypeError("pass args or arguments, not both")
            arguments = args
        tool = self.get(name)
        dispatch = calculation_dispatch.get()
        if dispatch is not None and name in self._batch_adapters:
            return dispatch(name, arguments, observation)
        return tool.invoke(observation, arguments)

    def invoke_json(self, payload, observation=None):
        data = json.loads(payload) if isinstance(payload, str) else payload
        if not isinstance(data, Mapping) or not isinstance(data.get("tool_name"), str):
            raise ValueError("tool payload requires tool_name and args")
        return self.invoke(data["tool_name"], data.get("args", {}), observation)

    compose_actions = staticmethod(compose_actions)

    def close(self):
        if self._closed:
            return
        self._closed = True
        errors = []
        for value in reversed(tuple(self._tools.values())):
            try:
                value.close()
            except Exception as exc:
                errors.append(exc)
        self._tools.clear()
        self._batch_adapters.clear()
        for name in reversed(tuple(self._extensions)):
            if name in self._owned_extensions:
                try:
                    self._extensions[name].close()
                except Exception as exc:
                    errors.append(exc)
        self._extensions.clear()
        self._owned_extensions.clear()
        if self._owns_services:
            try:
                self.services.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise RuntimeError(f"PluginManager close failed: {errors}") from errors[0]

