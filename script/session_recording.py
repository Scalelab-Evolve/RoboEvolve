"""Script-owned Session storage. Runtime managers never call this module."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

import torch
from omegaconf import OmegaConf


def atomic_write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def drain_capture_on_exit(drain):
    """Keep a physics failure visible even if there was no frame to encode."""
    from roboevolve.engine.physics.backend import PhysicsStepError

    failure = None
    try:
        yield
    except PhysicsStepError as exc:
        failure = exc
        raise
    finally:
        try:
            drain()
        except Exception as secondary:
            if failure is None:
                raise
            failure.add_note(f"Capture cleanup also failed: {secondary!r}")


class SessionRecording:
    """Own bounded frame delivery, live dataset writers and Session metadata."""
    def __init__(self, path, *, max_pending=4):
        self.path = Path(path).expanduser().resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        # Never append to or replace an existing Session, even after a crash.
        self._lock = (self.path / '.recording.lock').open('a+')
        import fcntl
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (self.path / 'metadata.json').exists() or (self.path / '.cache').exists():
                raise FileExistsError(f'Session already exists: {self.path}; export it instead of recapturing')
        except BaseException:
            self._lock.close()
            raise
        if type(max_pending) is not int or max_pending < 1:
            self._lock.close()
            raise ValueError('max_pending must be a positive integer')
        for name in ('configs/worlds', 'datasets', 'logs'):
            (self.path / name).mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.metadata = {'schema_version': 2, 'storage': 'direct', 'session_id': uuid4().hex, 'name': self.path.name,
                         'status': 'starting', 'started_at': now(), 'frames_written': 0,
                         'worlds': {}, 'episodes': [], 'configs': {}, 'exports': {}}
        self.worlds = {}
        self._episodes = {}
        self.dataset_specs = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='session-datasets')
        self._writers = {}
        self._failure = None
        self._finished = False
        self._pending = deque()
        self._next_frame = 0
        self.camera_sources = {}
        self._max_pending = max_pending
        self._closed = False
        self.write_metadata()

    @contextmanager
    def logging(self):
        """Capture Python and native process output; restore caller descriptors."""
        sys.stdout.flush(); sys.stderr.flush()
        saved = [os.dup(fd) for fd in (1, 2)]
        with (self.path / 'logs/collect.log').open('ab', buffering=0) as log:
            try:
                for fd in (1, 2):
                    os.dup2(log.fileno(), fd)
                yield
            finally:
                sys.stdout.flush(); sys.stderr.flush()
                for fd, original in zip((1, 2), saved):
                    os.dup2(original, fd)
                    os.close(original)

    def write_metadata(self):
        self.metadata['elapsed_seconds'] = time.monotonic() - self.started
        self.metadata['updated_at'] = now()
        atomic_write(self.path / 'metadata.json', json_bytes(self.metadata))

    def _config(self, relative, value):
        from roboevolve.utils.config import config_values
        content = OmegaConf.to_yaml(OmegaConf.create(config_values(value)), resolve=True).encode()
        digest = hashlib.sha256(content).hexdigest()
        previous = self.metadata['configs'].get(relative)
        if previous and previous['sha256'] == digest:
            return
        atomic_write(self.path / 'configs' / relative, content)
        self.metadata['configs'][relative] = {
            'sha256': digest, 'revision': 1 if previous is None else previous['revision'] + 1,
            'effective_from_frame': self._next_frame, 'updated_at': now()}

    def configure(self, runtime_cfg, worlds):
        from roboevolve.utils.config import config_values
        self._config('runtime.yml', runtime_cfg)
        self.worlds.update({name: config_values(cfg) for name, cfg in worlds.items()})
        for name, cfg in self.worlds.items():
            # IDs may contain ':' or '/', so do not use them as filesystem paths.
            filename = hashlib.sha256(name.encode()).hexdigest()[:16] + '.yml'
            self._config('worlds/' + filename, cfg)
            self.metadata['worlds'].setdefault(name, {})['config'] = 'configs/worlds/' + filename
        self.write_metadata()

    def sync(self, manager):
        snapshot = manager.configuration_snapshot()
        self.configure(snapshot['runtime'], snapshot['worlds'])
        self.metadata['plugin_registrations'] = snapshot['plugin_registrations']
        self.write_metadata()

    def prepare(self, *, available_keys, dataset_specs, control_dt, save_depth=False):
        from plugin.dataset.common.collection import capture_keys
        from roboevolve.observation.utils.storage import validate_storage_keys
        for name, cfg in self.worlds.items():
            policy = cfg['persistence']
            if type(policy['every_n_steps']) is not int or policy['every_n_steps'] < 1:
                raise ValueError('WorldCfg.persistence.every_n_steps must be positive')
            selected = capture_keys(policy['keys'], available_keys[name], save_depth=save_depth)
            if not selected:
                raise ValueError(f'World {name} has no selected persistent fields')
            policy['resolved_keys'] = selected
            self.metadata['worlds'][name]['control_dt'] = control_dt[name]
        from plugin.dataset.common.loading import dataset_class
        for name, spec in dataset_specs.items():
            if not name.isidentifier():
                raise ValueError(f'Invalid dataset name: {name}')
            for pattern in spec['keys']:
                if not any(c in pattern for c in '*?['):
                    validate_storage_keys((pattern,))
            self._writers[name] = self._executor.submit(
                dataset_class(spec['type']), self.path / 'datasets' / name,
                **spec.get('options', {})).result()
            self.metadata['exports'][name] = {'status': 'writing', 'started_at': now()}
        self.dataset_specs = dataset_specs
        self.metadata['datasets'] = dataset_specs
        self.metadata['status'] = 'running'
        self.configure(OmegaConf.load(self.path / 'configs/runtime.yml'), self.worlds)

    def progress(self, *, checks=None, rows=None, states=None, check_env_ids=()):
        if checks is not None:
            self.metadata['checks'] = checks
        if rows is not None:
            self.metadata['active_rows'] = rows
        if states is not None:
            for state in states:
                world = state.get('world_id')
                if world is not None:
                    instance = next((name for name, cfg in self.worlds.items() if cfg.get('world_id') == world), None)
                    if instance is None and len(self.worlds) == 1:
                        instance = next(iter(self.worlds))
                    self.metadata['worlds'].setdefault(instance or world, {}).update(
                        {k: state[k] for k in ('physics_step_count', 'simulation_time', 'revision') if k in state})
        for row in rows or ():
            key = (row['world_id'], row['env_id'], row['episode_id'])
            item = self._episodes.setdefault(key, {**row, 'frames': 0, 'started_at': now(),
                'start_elapsed_seconds': time.monotonic() - self.started, 'status': 'running'})
            state = next((w for w in states or () if w.get('world_id') == row['world_id']), {})
            if item['status'] == 'running':
                item['elapsed_seconds'] = time.monotonic() - self.started - item['start_elapsed_seconds']
                item.setdefault('start_physics_step', state.get('physics_step_count', 0))
                item['physics_steps'] = state.get('physics_step_count', 0) - item['start_physics_step']
                for name, check in (checks or {}).items():
                    if row['env_id'] in check_env_ids:
                        index = tuple(check_env_ids).index(row['env_id'])
                        item.setdefault('checks', {})[name] = {k: check[k][index]
                            for k in ('task_state', 'success', 'failure', 'terminated', 'progress') if k in check}
                        if check['success'][index] and check['terminated'][index]:
                            item.update(status='success', success=True, outcome='success', finished_at=now())
        self.metadata['episodes'] = list(self._episodes.values())
        self.write_metadata()

    def _apply_training_errors(self, outcomes):
        errors = {key: reason for writer in self._writers.values()
                  for key, reason in getattr(writer, "training_errors", {}).items()}
        for row in outcomes:
            key = (row["world_id"], row["env_id"], row["episode_id"])
            if key in errors:
                row.update(success=False, complete=False, outcome="invalid", training_error=errors[key])
        return bool(errors)

    def record_outcomes(self, outcomes):
        self._drain()
        for writer in self._writers.values():
            self._executor.submit(writer.finish_episodes, outcomes).result()
        self._apply_training_errors(outcomes)
        for outcome in outcomes:
            key = (outcome['world_id'], outcome['env_id'], outcome['episode_id'])
            item = self._episodes.setdefault(key, {'frames': 0})
            item.update(outcome)
            item.update(status=outcome['outcome'], finished_at=now())
        self.metadata['episodes'] = list(self._episodes.values())
        self.write_metadata()

    def save(self, observation, *, metadata, bindings):
        """One frame can contain heterogeneous World partitions and selected env rows."""
        from roboevolve.observation.utils.storage import validate_storage_data
        if self._finished or self._closed:
            raise RuntimeError('Session is closed for writing')
        if self._failure is not None:
            raise RuntimeError('Session dataset writer failed') from self._failure
        while self._pending and (self._pending[0].done() or len(self._pending) >= self._max_pending):
            self._consume()
        partitions = {}
        for world_id in dict.fromkeys(row['world_id'] for row in metadata['rows']):
            rows = [dict(row) for row in metadata['rows'] if row['world_id'] == world_id]
            instance = bindings[world_id]
            cfg = self.worlds[instance]
            keys = cfg['persistence']['resolved_keys']
            env_ids = tuple(row['env_id'] for row in rows)
            camera = self.camera_sources.get(world_id)
            rgb = tuple(k for k in keys if k.startswith("sensor/") and k.endswith("/rgb"))
            request = camera.submit_rgb([k.split("/")[1] for k in rgb]) if camera and rgb else None
            if request is not None:
                keys = [k for k in keys if k not in rgb]
            values = observation.read_many(keys, world_ids=(world_id,), env_ids=env_ids, target_device='cpu') if keys else {}
            validate_storage_data(values)
            data = {key: value.detach().cpu().clone() for key, value in values.items()}
            for row in rows:
                row['runtime_id'] = instance
                key = (row['world_id'], row['env_id'], row['episode_id'])
                item = self._episodes.setdefault(key, {**row, 'frames': 0, 'status': 'running'})
                item['runtime_id'] = instance
                item['frames'] += 1
            state = next(w for w in metadata['worlds'] if w['world_id'] == world_id)
            partitions[world_id] = {'data': data, 'rows': rows,
                'state': {key: state[key] for key in ('world_id', 'physics_step_count', 'simulation_time', 'revision') if key in state}}
            if request is not None:
                partitions[world_id]["pending_rgb"] = request, rgb, env_ids
        frame = {'frame_index': self._next_frame, 'capture_time': now(), 'observations': partitions}
        self._pending.append(self._executor.submit(self._write_frame, frame))
        self._next_frame += 1
        self.write_metadata()

    def _write_frame(self, frame):
        if self._failure is not None:
            raise RuntimeError('Session dataset writer previously failed') from self._failure
        for partition in frame['observations'].values():
            pending = partition.pop("pending_rgb", None)
            if pending is not None:
                request, keys, env_ids = pending
                images = request.result()
                for key in keys:
                    partition["data"][key] = images[key.split("/")[1]][list(env_ids)].cpu()
        for name, writer in self._writers.items():
            try:
                selected = select_frame(frame, self.dataset_specs[name])
                writer.write(frame['frame_index'], selected['data'], selected['metadata'])
            except Exception as exc:
                self._failure = exc
                self.metadata['exports'][name].update(status='failed', error=str(exc))
                raise

    def _consume(self):
        try:
            self._pending.popleft().result()
            self.metadata['frames_written'] += 1
        except Exception as exc:
            self._failure = exc
            raise

    def _drain(self):
        errors = []
        while self._pending:
            try:
                self._consume()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup('Session dataset writing failed', errors)
        if self._failure is not None:
            raise RuntimeError('Session dataset writing failed') from self._failure

    def finish(self, report):
        if self._finished:
            if self._failure is not None:
                raise RuntimeError('Session dataset writing failed') from self._failure
            return
        errors = []
        try:
            self._drain()
        except Exception as exc:
            errors.append(exc)
        finally:
            for name, writer in self._writers.items():
                try:
                    self._executor.submit(writer.set_episode_outcomes, report.get('episodes', [])).result()
                except Exception as exc:
                    errors.append(exc)
                try:
                    self._executor.submit(writer.close).result()
                    if errors or self.metadata['exports'][name]['status'] == 'failed':
                        self.metadata['exports'][name]['status'] = 'failed'
                    else:
                        marker = writer.path / 'complete.json'
                        if not marker.exists():
                            atomic_write(marker, json_bytes({'frames': self.metadata['frames_written']}))
                        self.metadata['exports'][name].update(status='completed', finished_at=now())
                except Exception as exc:
                    self.metadata['exports'][name].update(status='failed', error=str(exc))
                    errors.append(exc)
            self._executor.shutdown(wait=True)
            self._finished = True
        if self._apply_training_errors(report.get("episodes", [])):
            report["success"] = False
        for outcome in report.get('episodes', []):
            key = (outcome['world_id'], outcome['env_id'], outcome['episode_id'])
            self._episodes.setdefault(key, {}).update(outcome)
            self._episodes[key]['status'] = outcome['outcome']
            self._episodes[key].setdefault('finished_at', now())
        self.metadata.update({k: v for k, v in report.items() if k not in ('history', 'final_observation', 'episodes')})
        self.metadata['episodes'] = list(self._episodes.values())
        self.metadata['status'] = ('cancelled' if report.get('cancelled') else
                                   'error' if report.get('error') else 'completed')
        self.metadata['finished_at'] = now()
        if errors:
            self._failure = errors[0]
            self.metadata.update(status='error', write_error=str(errors[0]))
        self.write_metadata()
        if errors:
            raise ExceptionGroup('Session dataset finalization failed', errors)

    def export(self):
        """Compatibility check: new Sessions are already written by finish()."""
        if not self._finished or self._failure is not None:
            raise RuntimeError('Session has not finished writing successfully')

    def capture_service_logs(self, manager):
        import shutil
        services = {'global': getattr(manager, 'service_manager', None),
                    **getattr(manager, 'world_services', {})}
        for scope, service in services.items():
            if service is None:
                continue
            try:
                directory = service.directory
            except RuntimeError:
                continue
            target = self.path / 'logs/services' / hashlib.sha256(scope.encode()).hexdigest()[:16]
            for source in directory.glob('*.log'):
                target.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target / source.name)

    def close(self):
        if not self._closed:
            try:
                if not self._finished:
                    self.finish({'cancelled': True, 'episodes': [row for row in self._episodes.values()
                                                               if type(row.get('success')) is bool]})
            finally:
                self._executor.shutdown(wait=True)
                self._lock.close()
                self._closed = True


class SessionFrames:
    """CPU-only cache reader used by exporters; contains no runtime imports."""
    def __init__(self, root, spec):
        self.root, self.spec = Path(root), spec

    def read(self, frame_index, keys=None):
        frame = torch.load(self.root / '.cache' / f'frame_{frame_index:012d}.pt', map_location='cpu', weights_only=True)
        return select_frame(frame, self.spec, keys)


def select_frame(frame, spec, keys=None):
    """Select a dataset view of an owned frame without a disk round trip."""
    columns, rows, worlds = {}, [], []
    expected = None
    for part in frame['observations'].values():
        selected = {k: v for k, v in part['data'].items()
                    if any(fnmatchcase(k, pattern) for pattern in spec['keys'])}
        if expected is not None and set(selected) != expected:
            raise ValueError('Dataset spans incompatible World schemas; configure separate dataset field selections')
        expected = set(selected)
        for k, v in selected.items():
            columns.setdefault(k, []).append(v)
        rows.extend(part['rows']); worlds.append(part['state'])
    if not columns and keys is None:
        raise ValueError('Dataset selects no observation fields')
    values = {k: torch.cat(v, dim=0) if len(v) > 1 else v[0]
              for k, v in columns.items() if keys is None or k in keys}
    return {'frame_index': frame['frame_index'], 'data': values,
            'metadata': {'rows': rows, 'worlds': worlds}}


def export_session(root, name, *, _locked=False):
    """Idempotent retry entrypoint; publish only a completed staging directory."""
    import shutil
    root = Path(root)
    if not name.isidentifier():
        raise ValueError('Invalid dataset name')
    if not _locked:
        import fcntl
        with (root / '.recording.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return export_session(root, name, _locked=True)
    metadata = json.loads((root / 'metadata.json').read_text())
    if metadata.get('storage') == 'direct':
        if metadata.get('exports', {}).get(name, {}).get('status') == 'completed':
            return
        raise RuntimeError('Direct-write Session has no source cache to re-export')
    spec = metadata['datasets'][name]
    destination = root / 'datasets' / name
    identity = hashlib.sha256(json_bytes({'spec': spec, 'frames': metadata['frames_written']})).hexdigest()
    if destination.exists():
        if (destination / 'complete.json').exists() and json.loads((destination / 'complete.json').read_text()).get('source_identity') == identity:
            return
        raise FileExistsError(f'Incomplete published dataset: {destination}')
    staging = root / 'datasets' / ('.' + name + '.staging')
    if staging.exists():
        shutil.rmtree(staging)  # Derived staging only; never the source cache.
    frames = sorted((root / '.cache').glob('frame_*.pt'))
    if not frames:
        raise ValueError('No completed frames to export')
    if spec['type'] == 'lerobot':
        python = spec.get('options', {}).get('python', sys.executable)
        with (root / 'logs' / f'export-{name}.log').open('ab') as log:
            process = subprocess.run([str(python), '-m', 'plugin.dataset.lerobot_export',
                str(root), '--session-dataset', name], stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            raise RuntimeError(f'Export failed: {root / "logs" / f"export-{name}.log"}')
    else:
        from plugin.dataset.common.loading import dataset_class
        reader = SessionFrames(root, spec)
        with dataset_class(spec['type'])(staging, **spec.get('options', {})) as writer:
            for path in frames:
                index = int(path.stem.removeprefix('frame_'))
                frame = reader.read(index)
                writer.write(index, frame['data'], frame['metadata'])
            writer.set_episode_outcomes(metadata.get('episodes', []))
        atomic_write(staging / 'complete.json', json_bytes({'frames': len(frames)}))
    if not (staging / 'complete.json').exists():
        raise RuntimeError('Exporter did not finish its dataset')
    complete = json.loads((staging / 'complete.json').read_text())
    complete['source_identity'] = identity
    atomic_write(staging / 'complete.json', json_bytes(complete))
    staging.rename(destination)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Retry dataset conversion from an existing Session cache')
    parser.add_argument('session', type=Path)
    parser.add_argument('--dataset', required=True)
    args = parser.parse_args()
    import fcntl
    with (args.session / '.recording.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.session / 'metadata.json'
        metadata = json.loads(path.read_text())
        try:
            export_session(args.session, args.dataset, _locked=True)
        except BaseException as exc:
            metadata.setdefault('exports', {})[args.dataset] = {'status': 'failed', 'error': str(exc), 'updated_at': now()}
            atomic_write(path, json_bytes(metadata))
            raise
        metadata.setdefault('exports', {})[args.dataset] = {'status': 'completed', 'finished_at': now()}
        atomic_write(path, json_bytes(metadata))
