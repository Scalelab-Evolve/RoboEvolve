"""Driver-owned planner services shared by isolated Runtime processes.

Only JSON crosses this local socket. ServiceManager serializes requests per
solver; GPU namespaces keep the same embodiment's solvers on their own device.
"""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import secrets
import socketserver
import threading

from roboevolve.runtime.service.service_manager import ServiceCfg, ServiceManagerCfg
from .curobo_planner.server import UnixSocketPlannerClient


class PlannerPool:
    def __init__(self, services, gpus, *, affinity='per_gpu', shared_gpu=None):
        self.services = services
        self.gpus = tuple(gpus)
        if not self.gpus or affinity not in ('per_gpu', 'shared'):
            raise ValueError('Planner affinity must be per_gpu or shared, with at least one GPU')
        self.affinity = affinity
        self.shared_gpu = self.gpus[0] if shared_gpu is None else shared_gpu
        if self.shared_gpu not in self.gpus:
            raise ValueError('Shared planner GPU must belong to the pool')
        self.token = secrets.token_hex(24)
        self._registrations = {}
        self._lock = threading.Lock()
        self.path = services.directory / 'planner-pool.sock'
        pool = self
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    request = json.loads(self.rfile.readline())
                    if request.pop('token') != pool.token:
                        raise PermissionError('Invalid planner pool client')
                    result = pool.dispatch(**request)
                    response = {'result': result}
                except Exception as exc:
                    response = {'error': f'{type(exc).__name__}: {exc}'}
                self.wfile.write((json.dumps(response, default=str) + '\n').encode())
        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True
        self.server = Server(str(self.path), Handler)
        os.chmod(self.path, 0o600)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def connection(self, gpu, *, client_id=None):
        if gpu not in self.gpus:
            raise ValueError('Runtime GPU must belong to the pool')
        gpu = gpu if self.affinity == 'per_gpu' else self.shared_gpu
        directory = self.services.directory / f'gpu{gpu}'
        directory.mkdir(exist_ok=True)
        return dict(path=str(self.path), token=self.token, gpu=gpu, directory=str(directory), client_id=client_id)

    def dispatch(self, gpu, operation, client_id=None, **payload):
        if gpu not in self.gpus:
            raise ValueError('GPU does not belong to this planner pool')
        if operation == 'register':
            cfg = ServiceCfg(**payload['config'])
            socket_path = cfg.command[cfg.command.index('--socket') + 1]
            cfg = replace(cfg, name=f'gpu{gpu}:{cfg.name}', env={**cfg.env, 'CUDA_VISIBLE_DEVICES': str(gpu)})
            self.services.register_shared(cfg, UnixSocketPlannerClient(socket_path, timeout=cfg.startup_timeout))
            with self._lock:
                entry = self._registrations.setdefault(cfg.name, dict(gpu=gpu, group=cfg.parameters.get('group'),
                    clients=[], requests=0, state='registered', pid=None))
                if client_id is not None and client_id not in entry['clients']:
                    entry['clients'].append(client_id)
            return None
        name = f'gpu{gpu}:{payload.pop("name")}'
        if operation == 'ensure_running':
            status = self.services.ensure_running(name)
            with self._lock:
                self._registrations[name].update(state=status['state'], pid=status['pid'])
            return None
        if operation == 'status':
            return self.services.status(name)
        if operation == 'request':
            with self._lock:
                self._registrations[name]['requests'] += 1
            return self.services.request(name, payload['method'], **payload['payload'])
        raise ValueError(f'Unsupported planner pool operation: {operation}')

    def snapshot(self):
        # Do not acquire a solver's request lock in the timeout supervisor.
        with self._lock:
            return json.loads(json.dumps(self._registrations))

    def verify_running(self):
        with self._lock:
            started = [name for name, entry in self._registrations.items() if entry["state"] == "running"]
        for name in started:
            status = self.services.status(name)
            if not status["running"]:
                raise RuntimeError(f"Planner service {name} failed: {status['last_error'] or status['state']}")

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.path.unlink(missing_ok=True)
        with self._lock:
            for entry in self._registrations.values():
                entry.update(state='pool_closed', last_pid=entry['pid'], pid=None)


class PlannerPoolClient:
    """ServiceManager-compatible borrowed handle; closing it never stops solvers."""
    def __init__(self, *, path, token, gpu, directory, client_id=None, timeout=300.):
        self.path, self.token, self.gpu = path, token, gpu
        self.directory = Path(directory)
        self.timeout = timeout
        self.client_id = client_id
        self.cfg = ServiceManagerCfg()

    def _call(self, operation, **payload):
        import socket
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout)
            connection.connect(self.path)
            connection.sendall((json.dumps(dict(token=self.token, gpu=self.gpu, operation=operation,
                                               client_id=self.client_id, **payload),
                                           default=str, allow_nan=False)+'\n').encode())
            with connection.makefile('rb') as stream:
                response = json.loads(stream.readline())
            if 'error' in response:
                raise RuntimeError(response['error'])
            return response['result']

    def register_shared(self, cfg, client):
        try:
            return self._call('register', config=asdict(cfg))
        finally:
            client.close()

    def ensure_running(self, name):
        return self._call('ensure_running', name=name)

    def request(self, name, operation, **payload):
        return self._call('request', name=name, method=operation, payload=payload)

    def status(self, name):
        return self._call('status', name=name)

    def close(self):
        pass
