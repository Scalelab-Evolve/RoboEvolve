"""Process-isolated RuntimeManager control plane for resident local workers.

Workers own native RuntimeManager instances. This manager owns process lifetime,
GPU capacity, and parallel command dispatch; it never imports native simulation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

from .process_control import request
from .runtime.world_registry import WorldSelection


_NATIVE_CRASH = b'[crash] A crash has occurred.'
_CRASH_SIGNALS = (signal.SIGABRT, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGSEGV)
_CRASH_REPORT_GRACE = 8


@dataclass
class WorkerProcess:
    process: subprocess.Popen
    gpu: str
    socket: Path
    log: Path
    deadline: float | None = None
    closing: bool = False
    kill_deadline: float | None = None
    log_offset: int = 0
    crash_deadline: float | None = None


class ProcessRuntimeManager:
    def __init__(self, directory, *, launcher, device_capacity=2):
        if type(device_capacity) is not int or device_capacity < 1:
            raise ValueError('device_capacity must be a positive integer')
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.device_capacity = device_capacity
        self.launcher = list(launcher)
        self.workers = {}
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.watchdog = threading.Thread(target=self._watch, daemon=True)
        self.watchdog.start()

    def create_runtime(self, name, *, gpu, environment=None):
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,48}', name):
            raise ValueError('Runtime ID must contain 1-48 letters, digits, underscores or hyphens')
        gpu = str(gpu)
        if not re.fullmatch(r'\d+|GPU-[a-fA-F0-9-]+', gpu):
            raise ValueError('Select one physical GPU index or UUID')
        with self.lock:
            if self.closed.is_set():
                raise RuntimeError('Manager is closed')
            if name in self.workers:
                raise ValueError(f'Runtime already exists: {name}')
            if sum(w.gpu == gpu and w.process.poll() is None for w in self.workers.values()) >= self.device_capacity:
                raise RuntimeError(f'GPU {gpu} is at capacity')
            address = self.directory / f'{name}.sock'
            if address.exists():
                raise RuntimeError(f'Socket already exists: {address}')
            log = self.directory / f'{name}.log'
            env = {**os.environ, **(environment or {}), 'CUDA_VISIBLE_DEVICES': gpu,
                   'PYTHONUNBUFFERED': '1'}
            with log.open('ab') as output:
                log_offset = output.tell()
                process = subprocess.Popen(self.launcher + ['--socket', str(address)], env=env,
                                           stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            worker = WorkerProcess(process, gpu, address, log, log_offset=log_offset)
            self.workers[name] = worker
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if failure := self._crash_error(worker):
                    raise RuntimeError(failure)
                if process.poll() is not None:
                    raise RuntimeError(f'Worker exited ({process.returncode}); see {log}')
                if address.exists():
                    return {'runtime': name, 'pid': process.pid, 'gpu': gpu,
                            'state': request(address, {'op': 'status'}, timeout=5), 'log': str(log)}
                time.sleep(.05)
            raise TimeoutError(f'Worker startup timed out; see {log}')
        except BaseException:
            self.destroy_runtime(name)
            raise

    def _get(self, name):
        with self.lock:
            if name not in self.workers:
                raise KeyError(f'Unknown Runtime: {name}')
            return self.workers[name]

    @staticmethod
    def _crash_error(worker):
        status = worker.process.poll()
        if status is not None and -status in _CRASH_SIGNALS:
            return f'Native runtime crashed with {signal.Signals(-status).name}; see {worker.log}'
        if worker.crash_deadline is not None:
            return f'Native runtime crashed during simulation; see {worker.log}'
        if status is not None:
            return f'Native runtime worker exited ({status}); see {worker.log}'
        return None

    def request_runtime(self, name, payload, *, timeout):
        worker = self._get(name)
        if failure := self._crash_error(worker):
            raise RuntimeError(failure)
        try:
            return request(worker.socket, payload, timeout=timeout)
        except (OSError, RuntimeError) as exc:
            if failure := self._crash_error(worker):
                raise RuntimeError(failure) from exc
            raise

    @staticmethod
    def _check_crash_log(worker, now):
        if worker.crash_deadline is not None:
            if now >= worker.crash_deadline and worker.process.poll() is None:
                try:
                    os.killpg(worker.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            return
        try:
            with worker.log.open('rb') as stream:
                stream.seek(worker.log_offset)
                data = stream.read(256 * 1024)
                if _NATIVE_CRASH in data:
                    worker.crash_deadline = now + _CRASH_REPORT_GRACE
                # Keep enough overlap for a crash marker split across writes.
                worker.log_offset += max(0, len(data) - len(_NATIVE_CRASH) + 1)
        except OSError:
            return

    def status(self):
        with self.lock:
            workers = tuple(self.workers.items())
        result = {}
        for name, worker in workers:
            value = {'pid': worker.process.pid, 'gpu': worker.gpu, 'log': str(worker.log)}
            if worker.process.poll() is not None:
                value.update(phase='exited', exit_code=worker.process.returncode)
            else:
                try:
                    value.update(request(worker.socket, {'op': 'status'}, timeout=2))
                except Exception as exc:
                    value.update(phase='unreachable', error=str(exc))
            result[name] = value
        return result

    def load_world(self, name, config, *, mode='interactive', timeout=3600):
        worker = self._get(name)
        if timeout is not None and (isinstance(timeout, bool) or
                not isinstance(timeout, (int, float)) or not 0 < timeout <= 86400):
            raise ValueError('timeout must be null (unlimited) or between 0 and 86400 seconds')
        result = request(worker.socket, {'op': 'load', 'config': str(Path(config).resolve()), 'mode': mode})
        # Attempt timeout includes initialization and visual review, as the launcher does.
        worker.deadline = time.monotonic() + timeout if mode == 'collect' and timeout is not None else None
        return result

    def execute(self, selection, source, *, timeout=120):
        """Dispatch to all selected worlds first, then wait for every result.

        Selection maps runtime IDs to env ID lists (or None for the whole world).
        Each worker uses SessionConsole; the transport does not interpret Python.
        """
        if isinstance(selection, WorldSelection):
            selection = {name: list(envs) for name, envs in selection}
        if not isinstance(selection, dict) or not selection:
            raise ValueError('selection must map Runtime IDs to env lists or null')
        workers = {}
        for name, envs in selection.items():
            if envs is not None and (not isinstance(envs, list) or not envs or
                    any(type(env) is not int or env < 0 for env in envs) or len(set(envs)) != len(envs)):
                raise ValueError('env IDs must be a nonempty unique list of nonnegative integers')
            workers[name] = self._get(name)
        resolved, errors = {}, {}
        for name, envs in selection.items():
            try:
                resolved[name] = tuple(envs) if envs is not None else tuple(request(
                    workers[name].socket, {'op': 'status'}, timeout=2)['env_ids'])
            except Exception as exc:
                errors[name] = {'success': False, 'error': str(exc), 'output': ''}
        normalized = WorldSelection(tuple(resolved), tuple(resolved.values()))
        def dispatch(name):
            try:
                return request(workers[name].socket, {'op': 'exec', 'source': source,
                    'envs': list(normalized.for_world(name)), 'timeout': timeout}, timeout=timeout + 5)
            except Exception as exc:
                return {'success': False, 'error': str(exc), 'output': ''}
        with ThreadPoolExecutor(max_workers=max(1, len(resolved))) as executor:
            results = {**errors, **dict(zip(resolved, executor.map(dispatch, resolved)))}
        return {name: results[name] for name in selection}

    def unload_world(self, name):
        worker = self._get(name)
        result = request(worker.socket, {'op': 'unload'})
        return result

    def destroy_runtime(self, name, *, grace=10):
        with self.lock:
            worker = self._get(name)
            if worker.closing:
                return {'runtime': name, 'phase': 'destroying'}
            worker.closing = True
        # Only signal the process group created and owned by this manager.
        if worker.process.poll() is None:
            try:
                worker.process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                worker.process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                os.killpg(worker.process.pid, signal.SIGKILL)
                worker.process.wait(timeout=10)
        # Reap helper processes too, even if the worker has already exited.
        try:
            os.killpg(worker.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        worker.socket.unlink(missing_ok=True)
        with self.lock:
            self.workers.pop(name, None)
        return {'runtime': name, 'exit_code': worker.process.returncode}

    def _watch(self):
        while not self.closed.wait(1):
            with self.lock:
                workers = tuple(self.workers.items())
            for name, worker in workers:
                if worker.closing:
                    continue
                now = time.monotonic()
                self._check_crash_log(worker, now)
                if worker.crash_deadline is not None:
                    continue
                if worker.kill_deadline is not None:
                    if worker.process.poll() is not None or now >= worker.kill_deadline:
                        try:
                            self.destroy_runtime(name, grace=0)
                        except KeyError:
                            pass
                    continue
                if worker.deadline is None:
                    continue
                # Enforce wall time even when the worker's RPC thread is unresponsive.
                if now >= worker.deadline:
                    worker.deadline = None
                    worker.kill_deadline = now + 300
                    try:
                        worker.process.send_signal(signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    continue
                try:
                    state = request(worker.socket, {'op': 'status'}, timeout=2)
                    if state['phase'] in ('idle', 'failed'):
                        worker.deadline = None
                except (OSError, RuntimeError, KeyError):
                    continue

    def close(self):
        self.closed.set()
        with self.lock:
            names = tuple(self.workers)
        with ThreadPoolExecutor(max_workers=max(1, len(names))) as executor:
            list(executor.map(self.destroy_runtime, names))
        self.watchdog.join(timeout=5)
