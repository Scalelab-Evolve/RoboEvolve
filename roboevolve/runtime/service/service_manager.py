"""Local service lifecycle, independent of transport and domain libraries."""
from __future__ import annotations


from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import tempfile
from typing import Any, Mapping, Protocol


class ServiceClient(Protocol):
    """A transport adapter with bounded I/O and reconnectable ``close``.

    Managed processes answer the configured health operation with
    ``{"ready": True}`` after initialization. ``close`` releases connections;
    a subsequent request must be able to reconnect after service restart.
    """

    def request(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class ServiceCfg:
    name: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    command: tuple[str, ...] = ()
    cwd: str | Path | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    startup_timeout: float = 60.0
    shutdown_timeout: float = 10.0
    poll_interval: float = 0.05
    health_operation: str = "health"
    log_path: str | Path | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Service name must be a non-empty string.")
        if isinstance(self.command, (str, bytes)) or any(
            not isinstance(arg, str) or not arg for arg in self.command
        ):
            raise TypeError("command must be a sequence of non-empty string arguments.")
        object.__setattr__(self, "command", tuple(self.command))
        for name in ("startup_timeout", "shutdown_timeout", "poll_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not isinstance(self.health_operation, str) or not self.health_operation:
            raise ValueError("health_operation must be a non-empty string.")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in self.env.items()):
            raise TypeError("env must map strings to strings.")


@dataclass
class _Service:
    cfg: ServiceCfg
    client: ServiceClient
    lock: Any = field(default_factory=threading.RLock)
    process: subprocess.Popen | None = None
    state: str = "registered"
    last_error: str | None = None
    returncode: int | None = None


@dataclass
class ServiceManagerCfg:
    """Optional parent directory for the manager-owned temporary directory."""
    directory: str | Path | None = None


class ServiceManager:
    """Own reusable service processes while clients own wire protocols.

    Registration is lazy. A service starts on ``ensure_running`` or the first
    request. Requests and lifecycle changes serialize per service; independent
    services may run concurrently. Failed requests are never automatically
    replayed, since they may have committed remote side effects.

    An empty command registers an externally owned, already available client.
    Its connection is closed on shutdown, but no external process is killed.
    """

    def __init__(self, cfg: ServiceManagerCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else ServiceManagerCfg()
        self._services: dict[str, _Service] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._directory = tempfile.TemporaryDirectory(prefix="evolve-services-", dir=self.cfg.directory)

    @property
    def directory(self) -> Path:
        """Service sockets/logs share the lifecycle of their process owner."""
        self._check_open()
        return Path(self._directory.name)

    def register_shared(self, cfg: ServiceCfg, client: ServiceClient) -> None:
        """Reuse an exactly identical registration; reject conflicting ownership."""
        with self._lock:
            self._check_open()
            previous = self._services.get(cfg.name)
            if previous is not None:
                if previous.cfg != cfg:
                    client.close()
                    raise ValueError(f"Conflicting service registration: {cfg.name!r}")
                if previous.client is not client:
                    client.close()
                return
            self.register(cfg, client)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("ServiceManager is closed.")

    def _get(self, name: str) -> _Service:
        with self._lock:
            try:
                return self._services[name]
            except KeyError as exc:
                raise KeyError(f"Unknown service: {name!r}") from exc

    def register(self, cfg: ServiceCfg, client: ServiceClient) -> None:
        if not isinstance(cfg, ServiceCfg):
            raise TypeError("cfg must be a ServiceCfg.")
        with self._lock:
            self._check_open()
            previous = self._services.get(cfg.name)
            if previous is not None:
                raise ValueError(f"Service already registered: {cfg.name!r}")
            self._services[cfg.name] = _Service(cfg, client)

    @staticmethod
    def _status(service: _Service) -> dict[str, Any]:
        process = service.process
        if process is not None and process.poll() is not None:
            service.returncode = process.returncode
            if service.state in {"starting", "running"}:
                service.state = "failed"
                service.last_error = f"Service exited with code {process.returncode}."
        return {
            "name": service.cfg.name,
            "state": service.state,
            "running": service.state == "running",
            "pid": process.pid if process is not None and process.poll() is None else None,
            "returncode": service.returncode,
            "last_error": service.last_error,
        }

    def status(self, name: str) -> Mapping[str, Any]:
        service = self._get(name)
        with service.lock:
            return self._status(service)

    @staticmethod
    def _terminate(service: _Service) -> None:
        process = service.process
        if process is None:
            return
        # A dedicated session also contains descendants launched by a service.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=service.cfg.shutdown_timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=service.cfg.shutdown_timeout)
        # A worker can exit while leaving descendants that ignored SIGTERM.
        # Reap the whole owned group even when its supervisor already exited.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        service.returncode = process.returncode
        service.process = None

    def _stop(self, service: _Service) -> None:
        errors = []
        try:
            self._terminate(service)
        except Exception as exc:
            errors.append(exc)
        try:
            service.client.close()
        except Exception as exc:
            errors.append(exc)
        service.state = "failed" if errors else "stopped"
        if errors:
            service.last_error = "; ".join(str(error) for error in errors)
            raise RuntimeError(f"Unable to stop service {service.cfg.name!r}: {service.last_error}") from errors[0]

    def _ensure_running(self, service: _Service) -> Mapping[str, Any]:
        self._check_open()
        if self._status(service)["running"]:
            return self._status(service)
        if service.process is not None:
            self._stop(service)
        service.last_error = None
        service.returncode = None
        if not service.cfg.command:
            service.state = "running"
            return self._status(service)

        service.state = "starting"
        cfg = service.cfg
        log = None
        try:
            if cfg.log_path is not None:
                path = Path(cfg.log_path).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                log = path.open("ab")
            try:
                service.process = subprocess.Popen(
                    # env immediately execs Python. A debugger must not rewrite
                    # this bootstrap into a child waiting for debugger attach
                    # before its owner-lifetime monitor has even started.
                    ("/usr/bin/env", sys.executable, "-S", str(Path(__file__).with_name("_service_process.py")),
                     str(os.getpid()), *cfg.command),
                    cwd=cfg.cwd,
                    env={**os.environ, **cfg.env},
                    stdin=subprocess.DEVNULL,
                    stdout=log if log is not None else subprocess.DEVNULL,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                if log is not None:
                    log.close()
            deadline = time.monotonic() + cfg.startup_timeout
            health_error = None
            while True:
                if service.process.poll() is not None:
                    raise RuntimeError(f"Service {cfg.name!r} exited during startup with code {service.process.returncode}.")
                try:
                    response = service.client.request(cfg.health_operation, {})
                    if response.get("ready") is True:
                        # Health replies must not conceal a process that exited.
                        if service.process.poll() is not None:
                            continue
                        service.state = "running"
                        return self._status(service)
                except Exception as exc:
                    health_error = exc
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = f" Last health error: {health_error}" if health_error else ""
                    raise TimeoutError(f"Service {cfg.name!r} was not ready within {cfg.startup_timeout}s.{detail}")
                time.sleep(min(cfg.poll_interval, remaining))
        except BaseException as exc:
            try:
                self._stop(service)
            except Exception as cleanup_error:
                exc.add_note(f"Service cleanup failed: {cleanup_error}")
            service.state = "failed"
            service.last_error = str(exc)
            raise

    def ensure_running(self, name: str) -> Mapping[str, Any]:
        service = self._get(name)
        with service.lock:
            return self._ensure_running(service)

    def request(self, name: str, operation: str, **payload: Any) -> Mapping[str, Any]:
        service = self._get(name)
        with service.lock:
            self._ensure_running(service)
            try:
                result = service.client.request(operation, payload)
                if not isinstance(result, Mapping):
                    raise TypeError("Service response must be a mapping.")
                return result
            except Exception as exc:
                service.last_error = str(exc)
                raise

    def restart(self, name: str) -> Mapping[str, Any]:
        service = self._get(name)
        with service.lock:
            self._check_open()
            self._stop(service)
            return self._ensure_running(service)

    def shutdown(self, name: str) -> Mapping[str, Any]:
        service = self._get(name)
        with service.lock:
            self._check_open()
            if service.state != "stopped":
                self._stop(service)
            return self._status(service)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            services = tuple(self._services.values())
        errors = []
        for service in services:
            with service.lock:
                if service.state == "stopped":
                    continue
                try:
                    self._stop(service)
                except Exception as exc:
                    errors.append(exc)
        try:
            self._directory.cleanup()
        except Exception as exc:
            errors.append(exc)
        if errors:
            raise ExceptionGroup("ServiceManager close failed", errors)


__all__ = ["ServiceClient", "ServiceCfg", "ServiceManager", "ServiceManagerCfg"]
