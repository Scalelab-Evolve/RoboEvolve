"""Route robot control groups to deduplicated ServiceManager-owned planners."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import threading
from typing import Any

from roboevolve.runtime.service.service_manager import ServiceCfg, ServiceManager

from plugin.tool.planner.curobo_planner.config import ControlGroupConfig, groups_from_robot
from plugin.tool.planner.curobo_planner.protocol import PlanRequest, PlanResponse, TargetFrame
from plugin.tool.planner.curobo_planner.server import PlannerClient, UnixSocketPlannerClient, planner_python


class CuroboPlannerManager:
    """A local routing object; every native backend lives in its service process.

    A robot may define any number of named groups and choose a planner per
    group. Pink and cuRobo share the URDF group contract and JSON transport.
    """
    def __init__(self, robot_cfg: Any | None = None, *, control_groups: Sequence[Any] | None = None,
                 service_manager: Any | None = None, client_factory: Callable[[Mapping[str, Any]], PlannerClient] | None = None,
                 backend: str = "curobo_v2", python: str | Path | None = None,
                 timeout: float = 120.0, backend_options: Mapping[str, Any] | None = None):
        if control_groups is not None:
            class _RobotGroups:
                pass
            source = _RobotGroups()
            source.control_groups = tuple(control_groups)
        elif robot_cfg is not None:
            source = robot_cfg
        else:
            raise ValueError("CuroboPlannerManager requires robot_cfg or control_groups")
        self.groups = {group.name: group for group in groups_from_robot(source)}
        self.service_manager = service_manager if service_manager is not None else ServiceManager()
        self._owns_service_manager = service_manager is None
        self.client_factory = client_factory
        self.backend = str(backend)
        self.python = planner_python(python, backend=self.backend)
        self.timeout = float(timeout)
        self.backend_options = deepcopy(dict(backend_options or {}))
        self._services: dict[str, str] = {}
        self._lock = threading.RLock()
        self._socket_dir = self.service_manager.directory
        self._closed = False

    @property
    def service_names(self) -> tuple[str, ...]:
        return tuple(self._services.values())

    def _service_for(self, group: ControlGroupConfig, dt: float, collision_id=None, *, path_limits=None) -> str:
        if group.planner != "curobo_planner" and not (self.backend == "pink" and group.planner == "pink_planner"):
            raise ValueError(f"unsupported planner {group.planner!r} for group {group.name!r}")
        config = deepcopy(group.backend_config())
        overrides = deepcopy(self.backend_options)
        options = {**config.get("options", {}), **overrides.pop("options", {})}
        config.update(overrides)
        config["options"] = {**options, "dt": dt}
        config["backend"] = self.backend
        config["interpolation_dt"] = dt
        if path_limits is not None:
            # Separate native path solver: stable timing maps dense samples to
            # waypoint intervals, while request limits belong to its cache key.
            config['path_limits'] = path_limits
            if self.backend != "pink":
                config['options']['enable_timeopt'] = False
                config['options'].setdefault('num_knots', 64)
        key_value = {"binding": group.fingerprint(), "config": config, "python": self.python, "collision_id": collision_id}
        key = hashlib.sha256(json.dumps(key_value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        with self._lock:
            if self._closed:
                raise RuntimeError("CuroboPlannerManager is closed")
            if key in self._services:
                return self._services[key]
            name = "planner:" + key[:24]
            parameters = {"group": group.name, "backend": self.backend, "fingerprint": key}
            if self.client_factory is not None:
                client = self.client_factory(config)
                cfg = ServiceCfg(name=name, parameters=parameters)
            else:
                socket_path = str(self._socket_dir / (key[:16] + ".sock"))
                client = UnixSocketPlannerClient(socket_path, timeout=self.timeout)
                root = Path(__file__).resolve().parents[4]
                command = (self.python, "-m", "plugin.tool.planner.curobo_planner.server", "--socket", socket_path, "--config-json", json.dumps(config, sort_keys=True, allow_nan=False))
                cfg = ServiceCfg(name=name, parameters=parameters, command=command, cwd=str(root),
                                 env={"PYTHONPATH": str(root)}, startup_timeout=self.timeout,
                                 log_path=self._socket_dir / (key[:16] + ".log"))
            self.service_manager.register_shared(cfg, client)
            self._services[key] = name
            return name

    def plan(self, group: str, qpos: Sequence[float], target_frame: TargetFrame | Mapping[str, Any] | Sequence[float], *,
             qpos_joint_names: Sequence[str] | None = None, dt: float = 0.01,
             max_attempts: int = 10, world: Mapping[str, Any] | None = None,
             metadata: Mapping[str, Any] | None = None) -> PlanResponse:
        try:
            binding = self.groups[group]
        except KeyError as exc:
            raise ValueError(f"unknown robot control group {group!r}; expected {tuple(self.groups)}") from exc
        if self.backend_options.get("options", {}).get("disable_collision_world", False):
            world = None
        request = PlanRequest(group=group, qpos=qpos, target_frame=target_frame,
                              qpos_joint_names=qpos_joint_names, dt=dt, max_attempts=max_attempts,
                              world=world, metadata=metadata or {})
        request.targets(binding.tool_frames)
        path_limits = ([request.metadata.get('max_velocity'), request.metadata.get('max_acceleration')]
                       if 'cartesian_path' in request.metadata else None)
        name = self._service_for(binding, request.dt, (request.world or {}).get("id"), path_limits=path_limits)
        self._ensure_running(name)
        result = self.service_manager.request(name, "plan_path", **request.to_dict())
        return PlanResponse.from_dict(result)

    plan_path = plan

    def plan_batch(self, requests: Sequence[PlanRequest]) -> tuple[PlanResponse, ...]:
        """One service request for independent targets of the same embodiment/group."""
        requests = tuple(requests)
        if not requests:
            raise ValueError("planning batch cannot be empty")
        if self.backend_options.get("options", {}).get("disable_collision_world", False):
            requests = tuple(replace(request, world=None) for request in requests)
        first = requests[0]
        # Share the point cloud on the wire. The server groups exact base poses.
        worlds = {}
        for index, request in enumerate(requests):
            signature = None if request.world is None else request.world.signature[:3]
            limits = ([request.metadata.get('max_velocity'), request.metadata.get('max_acceleration')]
                      if 'cartesian_path' in request.metadata else None)
            worlds.setdefault((signature, json.dumps(limits), request.target_joints is not None), []).append((index, request))
        if len(worlds) > 1:
            output = [None] * len(requests)
            for batch in worlds.values():
                for (index, _), response in zip(batch, self.plan_batch(tuple(r for _, r in batch))):
                    output[index] = response
            return tuple(output)
        binding = self.groups[first.group]
        for request in requests:
            if (request.group, request.dt, request.max_attempts) != (
                first.group, first.dt, first.max_attempts
            ):
                raise ValueError("batch must share control group, dt and attempts")
            if first.world is not None and request.world.geometry != first.world.geometry:
                raise ValueError("inconsistent geometry for the same collision publication")
            if request.target_joints is None:
                request.targets(binding.tool_frames)
            elif len(request.target_joints) != len(binding.joint_names):
                raise ValueError("target_joints must match the control group width")
        path_limits = ([first.metadata.get('max_velocity'), first.metadata.get('max_acceleration')]
                       if 'cartesian_path' in first.metadata else None)
        name = self._service_for(binding, first.dt, (first.world or {}).get("id"), path_limits=path_limits)
        self._ensure_running(name)
        rows = [r.to_dict() for r in requests]
        for row, request in zip(rows, requests, strict=True):
            row.pop('world', None)
            if request.world is not None and request.world.pose != first.world.pose:
                row["world_pose"] = request.world.pose
        result = self.service_manager.request(name, "plan_batch", requests=rows,
            world=None if first.world is None else dict(first.world))
        responses = tuple(PlanResponse.from_dict(item) for item in result["results"])
        if len(responses) != len(requests):
            raise ValueError("planner batch response size differs from request")
        return responses

    def _ensure_running(self, name: str) -> None:
        try:
            self.service_manager.ensure_running(name)
        except (RuntimeError, TimeoutError, OSError) as exc:
            log = self._socket_dir / (name.removeprefix("planner:")[:16] + ".log")
            details = log.read_text(errors="replace")[-4000:] if log.is_file() else ""
            raise RuntimeError(f"{exc}\n{details}") from exc

    def status(self) -> Mapping[str, Any]:
        return {name: self.service_manager.status(name) for name in self.service_names}

    def preflight(self, dt: float, *, groups=None, collision_id=None) -> None:
        """Start the same solver instances that subsequent plans will use."""
        if self.backend_options.get("options", {}).get("disable_collision_world", False):
            collision_id = None
        for key in (self.groups if groups is None else groups):
            group = self.groups[key]
            name = self._service_for(group, dt, collision_id)
            self._ensure_running(name)
            if not self.service_manager.request(name, "health").get("ready"):
                raise RuntimeError(f"Planner group {group.name!r} did not become ready")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._owns_service_manager:
                self.service_manager.close()

    def __enter__(self) -> "CuroboPlannerManager":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
