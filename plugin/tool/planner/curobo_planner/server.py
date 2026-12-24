"""JSON-lines planner service and synchronous local transport clients."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from typing import Any, Protocol, Callable

from plugin.tool.planner.curobo_planner.backend import PlannerBackend, create_backend
from plugin.tool.planner.curobo_planner.protocol import CollisionWorld, PlanRequest, PlanResponse


def planner_python(python=None, *, backend="curobo_v2"):
    """Explicit interpreter, operator override, backend environment, then the current interpreter."""
    local = Path(__file__).parent / ".venv/bin/python"
    if backend == "pink":
        local = Path(__file__).resolve().parents[4] / ".cache/pink/bin/python"
    return str(python or os.getenv("PLANNER_PYTHON") or (local if local.is_file() else sys.executable))


class PlannerClient(Protocol):
    def request(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def close(self) -> None: ...


class PlannerServer:
    def __init__(self, config: Mapping[str, Any], backend_factory: Callable[[Mapping[str, Any]], PlannerBackend] = create_backend):
        self.config = dict(config)
        self.backend = backend_factory(self.config)
        self.closed = False

    def request(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        trace = os.environ.get('ROBOEVOLVE_PLANNER_TRACE')
        if trace and operation in {'plan_batch', 'plan_path'}:
            directory = Path(trace)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f'planner_{os.getpid()}.jsonl'
            started = time.monotonic()
            with path.open('a') as stream:
                stream.write(json.dumps({'event': 'request', 'time': time.time(),
                    'config': self.config, 'operation': operation, 'payload': dict(payload)}) + '\n')
            try:
                result = self._request(operation, payload)
            except Exception as error:
                with path.open('a') as stream:
                    stream.write(json.dumps({'event': 'error', 'seconds': time.monotonic()-started,
                        'error': repr(error)}) + '\n')
                raise
            with path.open('a') as stream:
                stream.write(json.dumps({'event': 'response', 'seconds': time.monotonic()-started,
                    'result': result}) + '\n')
            return result
        return self._request(operation, payload)

    def _request(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if operation in {"status", "health", "ping"}:
            return {"ready": not self.closed, "pid": os.getpid(), "backend": self.config.get("backend", "curobo_v2")}
        if operation == "close":
            self.close()
            return {"ready": False}
        if self.closed:
            raise RuntimeError("planner server is closed")
        if operation == "plan_batch":
            world = payload['world']
            world = None if world is None else CollisionWorld.from_value(world)
            rows = payload["requests"]
            if not rows:
                raise ValueError("planning batch cannot be empty")
            groups = {}
            for index, row in enumerate(rows):
                pose = tuple(row["world_pose"]) if "world_pose" in row else None
                groups.setdefault(pose, []).append(index)
            results = [None] * len(rows)
            for pose, indices in groups.items():
                scene = world if pose is None else world.with_pose(pose)
                requests = tuple(PlanRequest.from_dict({**rows[i], "world": scene}) for i in indices)
                for i, response in zip(indices, self.backend.plan_batch(requests), strict=True):
                    results[i] = response.to_dict()
            return {"results": results}
        if operation != "plan_path":
            raise ValueError(f"unsupported planner operation {operation!r}")
        request = PlanRequest.from_dict(payload)
        return self.backend.plan(request).to_dict()

    def close(self) -> None:
        if not self.closed:
            self.backend.close()
            self.closed = True


class InProcessPlannerClient:
    """Identical JSON boundary without a child process, for unit tests."""
    def __init__(self, config: Mapping[str, Any]):
        self.server = PlannerServer(config)

    def request(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        wire = json.loads(json.dumps(payload, allow_nan=False))
        return json.loads(json.dumps(self.server.request(operation, wire), allow_nan=False))

    def close(self) -> None:
        self.server.close()


class JsonLinePlannerClient:
    """One dedicated child interpreter and solver per normalized binding.

    Each request is serialized under a lock. Stdout is exclusively a wire
    channel; CUDA/cuRobo logging is redirected to inherited stderr by server.
    A timeout terminates the child so a stale reply cannot corrupt the next
    request. A ServiceManager restart creates/starts a fresh process.
    """
    def __init__(self, config: Mapping[str, Any], *, python: str | Path | None = None, timeout: float = 120.0, cwd: str | Path | None = None):
        self.config = dict(config)
        self.python = planner_python(python)
        self.timeout = float(timeout)
        self.cwd = str(cwd or Path(__file__).resolve().parents[4])
        self._process: subprocess.Popen | None = None
        self._lock = threading.RLock()
        self._seq = 0
        self._closed = False

    def start(self) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return
            self._closed = False
            env = os.environ.copy()
            env["PYTHONPATH"] = self.cwd + os.pathsep + env.get("PYTHONPATH", "")
            self._process = subprocess.Popen([self.python, "-m", "plugin.tool.planner.curobo_planner.server"], cwd=self.cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            self._exchange("initialize", self.config)

    def _exchange(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        process = self._process
        if process is None or process.poll() is not None:
            raise RuntimeError("planner service process is not running")
        self._seq += 1
        request_id = self._seq
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(json.dumps({"id": request_id, "operation": operation, "payload": dict(payload)}, allow_nan=False) + "\n")
        process.stdin.flush()
        readable, _, _ = select.select([process.stdout], [], [], self.timeout)
        if not readable:
            self._terminate()
            raise TimeoutError(f"planner service timed out during {operation}")
        line = process.stdout.readline()
        if not line:
            code = process.poll()
            self._terminate()
            raise RuntimeError(f"planner service exited during {operation} (exit={code})")
        response = json.loads(line)
        if response.get("id") != request_id:
            self._terminate()
            raise RuntimeError("planner service response id mismatch")
        if "error" in response:
            self._terminate()
            raise RuntimeError(f"planner service {operation} failed: {response['error']}")
        return response["result"]

    def request(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("planner client is closed")
            self.start()
            return self._exchange(operation, payload)

    def _terminate(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        for stream in (process.stdin, process.stdout):
            if stream:
                stream.close()

    def close(self) -> None:
        with self._lock:
            self._terminate()
            self._closed = True


def _stdio_main() -> None:
    server = None
    wire = sys.stdout
    try:
        for line in sys.stdin:
            request_id = None
            try:
                envelope = json.loads(line)
                request_id = envelope.get("id")
                operation, payload = envelope["operation"], envelope.get("payload", {})
                with redirect_stdout(sys.stderr):
                    if operation == "initialize":
                        if server is not None:
                            raise RuntimeError("planner service is already initialized")
                        server = PlannerServer(payload)
                        result = server.request("health", {})
                    elif server is None:
                        raise RuntimeError("planner service must be initialized first")
                    else:
                        result = server.request(operation, payload)
                response = {"id": request_id, "result": result}
            except Exception as exc:
                response = {"id": request_id, "error": f"{type(exc).__name__}: {exc}"}
            wire.write(json.dumps(response, allow_nan=False) + "\n")
            wire.flush()
    finally:
        if server is not None:
            with redirect_stdout(sys.stderr):
                server.close()


def _planner_address(path):
    """Optional Linux abstract socket for workspaces without filesystem sockets."""
    if os.environ.get("ROBOEVOLVE_ABSTRACT_PLANNER") == "1":
        import hashlib
        return "\0roboevolve-" + hashlib.sha256(os.fsencode(path)).hexdigest()
    return str(path)


def _check_local_peer(connection):
    import struct
    _, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")))
    return uid == os.geteuid()


class UnixSocketPlannerClient:
    """Stateless reconnectable client; ServiceManager owns the process."""
    def __init__(self, path: str | Path, *, timeout: float = 120.0):
        self.path = str(path)
        self.timeout = float(timeout)

    def request(self, operation: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout)
            endpoint = _planner_address(self.path)
            connection.connect(endpoint)
            if endpoint.startswith("\0") and not _check_local_peer(connection):
                raise PermissionError("Planner UID mismatch")
            connection.sendall((json.dumps({"operation": operation, "payload": dict(payload)}, allow_nan=False) + "\n").encode())
            with connection.makefile("rb") as stream:
                line = stream.readline()
            if not line:
                raise RuntimeError("planner service closed without a response")
            response = json.loads(line)
            if "error" in response:
                raise RuntimeError(response["error"])
            return response["result"]

    def close(self) -> None:
        pass  # each request owns its own connection; restart reconnects automatically


def _socket_main(path: str, config: Mapping[str, Any]) -> None:
    address = Path(path)
    endpoint = _planner_address(address)
    abstract = endpoint.startswith("\0")
    if not abstract:
        address.parent.mkdir(parents=True, exist_ok=True)
        address.unlink(missing_ok=True)
    server = PlannerServer(config)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(endpoint)
            if not abstract:
                os.chmod(address, 0o600)
            listener.listen(16)
            while not server.closed:
                connection, _ = listener.accept()
                with connection:
                    if abstract and not _check_local_peer(connection):
                        continue
                    with connection.makefile("rb") as stream:
                        line = stream.readline()
                    try:
                        envelope = json.loads(line)
                        result = server.request(envelope["operation"], envelope.get("payload", {}))
                        response = {"result": result}
                    except Exception as exc:
                        response = {"error": f"{type(exc).__name__}: {exc}"}
                    connection.sendall((json.dumps(response, allow_nan=False) + "\n").encode())
    finally:
        server.close()
        if not abstract:
            address.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket")
    parser.add_argument("--config-json", default="{}")
    args = parser.parse_args()
    if args.socket:
        _socket_main(args.socket, json.loads(args.config_json))
    else:
        _stdio_main()


if __name__ == "__main__":
    main()
