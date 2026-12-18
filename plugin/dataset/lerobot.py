"""Live LeRobot v3 writer using an isolated SDK process and bounded in-memory IPC."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import socket
from multiprocessing.connection import Connection
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from threading import Event, Timer

import torch

from plugin.dataset.common.base import BaseDataset
from plugin.dataset.lerobot_index import read_frame_index
from roboevolve.observation.utils.storage import validate_storage_data, storage_metadata
from plugin.dataset.stream_protocol import send, receive


class LeRobotDataset(BaseDataset):
    DEFAULT_OPTIONS = {
        "python": sys.executable, "fps": None, "robot_type": "aloha-agilex",
        "task": "Perform the task", "feature_map": {
            "robot/robot/qpos": "observation.state", "robot/robot/target_qpos": "action"},
        "compression": "zstd", "level": 3,
        "image_mode": "video", "vcodec": "h264", "video_backend": "torchcodec",
        "video_workers": 8, "video_batch_size": 8, "encoder_threads": 1, "decoder_threads": 1,
        "video_crf": 20, "video_gop": 60, "video_preset": "veryfast",
        "gpu_device": 0, "gpu_preset": "p4", "worker_timeout": 600,
        "decode_device": "cpu",
    }

    def __init__(self, path, *, mode="w", **options):
        resolved = self.resolve_options(options)
        if resolved["image_mode"] not in ("image", "video"):
            raise ValueError("LeRobot image_mode must be 'image' or 'video'")
        if type(resolved["fps"]) is not int or resolved["fps"] <= 0:
            raise ValueError("LeRobot fps must be a positive integer (or inferred from collection control_dt)")
        if resolved['vcodec'] not in ('h264', 'libx264', 'h264_nvenc'):
            raise ValueError('Live LeRobot vcodec must be h264 (CPU) or h264_nvenc (GPU)')
        if resolved['decode_device'] not in ('cpu', 'cuda'):
            raise ValueError('decode_device must be cpu or cuda')
        if type(resolved['gpu_device']) is not int or resolved['gpu_device'] < 0:
            raise ValueError('gpu_device must be a nonnegative device ordinal')
        for key in ('video_workers', 'video_batch_size', 'encoder_threads', 'decoder_threads',
                    'video_gop', 'worker_timeout'):
            if type(resolved[key]) is not int or resolved[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
        if type(resolved['video_crf']) is not int or not 0 <= resolved['video_crf'] <= 51:
            raise ValueError('video_crf must be an integer between 0 and 51')
        self._env = dict(os.environ)
        project = str(Path(__file__).resolve().parents[2])
        self._env["PYTHONPATH"] = project + os.pathsep + self._env.get("PYTHONPATH", "")
        # Check both the SDK and worker dependencies before capturing frames.
        # The SDK alone can import even when the live worker dependencies cannot.
        if mode == "w":
            result = subprocess.run([str(resolved["python"]), "-c",
                "from lerobot.datasets.lerobot_dataset import LeRobotDataset; "
                "from plugin.dataset.lerobot_stream import LiveWriter"],
                env=self._env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError("LeRobot Python cannot import its SDK or live writer. Configure options.python "
                                   "with a separate LeRobot environment and install the project's dependencies there.\n"
                                   + result.stderr[-4000:])
        super().__init__(path, mode=mode, **resolved)
        self._count = 0
        self._schema = None
        self._closed = False
        self._failure = None
        self._process = self._connection = self._log = None
        if mode == "w":
            (self.path / "index").mkdir()
            self._manifest = {"options": self.options, "schema": None}
            self._write_manifest()
            parent, child = socket.socketpair()
            self._connection = Connection(parent.detach())
            self._log = (self.path / 'writer.log').open('w')
            try:
                self._process = subprocess.Popen([str(resolved['python']), '-m',
                    'plugin.dataset.lerobot_stream', '--fd', str(child.fileno())],
                    pass_fds=(child.fileno(),), env=self._env,
                    stdout=self._log, stderr=subprocess.STDOUT)
                child.close()
                self._request({'op': 'init', 'root': str(self.path), 'options': self.options})
            except BaseException:
                child.close()
                self._stop_worker()
                raise
        else:
            self._manifest = json.loads((self.path / "manifest.json").read_text())
            self._schema = self._manifest["schema"]
        self._video_metadata = None

    def _write_manifest(self):
        temporary = self.path / "manifest.json.tmp"
        temporary.write_text(json.dumps(self._manifest, ensure_ascii=False, indent=2))
        temporary.replace(self.path / "manifest.json")

    def _describe(self, data):
        result = {}
        reserved = {"timestamp", "frame_index", "episode_index", "index", "task_index", "task"}
        for key, value in data.items():
            image = key.endswith("/rgb") and value.dtype == torch.uint8 and value.ndim == 4 and value.shape[-1] == 3
            fallback = "observation.images." + key.removeprefix("sensor/").replace("/", ".") if image else "observation." + key.replace("/", ".")
            name = self.options["feature_map"].get(key, fallback)
            if not isinstance(name, str) or not name or "/" in name or name in reserved:
                raise ValueError(f"Invalid LeRobot feature name: {name!r}")
            dtype = str(value.dtype).removeprefix("torch.")
            if dtype not in ("uint8", "int8", "int16", "int32", "int64", "float16", "float32", "float64", "bool"):
                raise ValueError(f"LeRobot cannot represent {key} dtype {dtype}; use base for this field")
            result[key] = {"feature": name, "shape": list(value.shape[1:]), "dtype": dtype, "image": image}
        if len({item["feature"] for item in result.values()}) != len(result):
            raise ValueError("LeRobot feature_map maps multiple source keys to the same feature")
        return result

    def write(self, frame_index, data, metadata):
        validate_storage_data(data)
        metadata = storage_metadata(metadata)
        if self.mode != "w" or self._closed:
            raise RuntimeError("Dataset is not open for writing")
        if type(frame_index) is not int or frame_index != self._count:
            raise ValueError('LeRobot frame indices must be contiguous from zero')
        rows = metadata.get("rows", [])
        if not rows or any(value.shape[0] != len(rows) for value in data.values()):
            raise ValueError("LeRobot requires explicit world/env metadata for every Tensor row")
        identities = [(row["world_id"], row["env_id"], row.get("episode_id", 0)) for row in rows]
        if len(set(identities)) != len(identities):
            raise ValueError("Duplicate world/env rows in a LeRobot frame")
        schema = self._describe(data)
        if self._schema is None:
            self._schema = self._manifest["schema"] = schema
            self._write_manifest()
        elif schema != self._schema:
            raise ValueError("LeRobot feature schema changed during collection")
        self._request({'op': 'write', 'frame_index': frame_index, 'data': dict(data),
                       'metadata': metadata, 'schema': schema})
        self._count += 1

    def read(self, frame_index, keys=None):
        if self.mode == "w" and not self._closed:
            raise RuntimeError('Seal the writer before reading the LeRobot dataset')
        import numpy as np
        import pyarrow.dataset as ds
        from PIL import Image
        entry = read_frame_index(self.path / "index", frame_index)
        keys = tuple(self._schema) if keys is None else tuple(keys)
        video = self._manifest["options"].get("image_mode", "image") == "video"
        columns = [self._schema[key]["feature"] for key in keys if not (video and self._schema[key]["image"])]
        dataset = ds.dataset(self.path / "dataset" / "data", format="parquet")
        table = dataset.to_table(columns=["index", "episode_index", "timestamp", *columns],
                                filter=ds.field("index").isin(entry["indices"]))
        records = {item["index"]: item for item in table.to_pylist()}
        def read_key(key):
            spec = self._schema[key]
            values = []
            for index in entry["indices"]:
                record = records[index]
                if spec["image"] and video:
                    values.append(self._read_video(record, spec["feature"]))
                    continue
                value = record[spec["feature"]]
                if spec["image"]:
                    with Image.open(io.BytesIO(value["bytes"])) as image:
                        array = np.array(image, copy=True)
                else:
                    array = np.array(value, dtype=spec["dtype"]).reshape(spec["shape"])
                values.append(torch.from_numpy(array))
            return key, torch.stack(values)
        with ThreadPoolExecutor(max_workers=self.options['video_workers']) as pool:
            data = dict(pool.map(read_key, keys))
        return {"frame_index": frame_index, "data": data, "metadata": entry["metadata"]}

    def _read_video(self, record, feature):
        import av
        import pyarrow.dataset as ds

        if self._video_metadata is None:
            root = self.path / "dataset"
            info = json.loads((root / "meta/info.json").read_text())
            episodes = ds.dataset(root / "meta/episodes", format="parquet").to_table().to_pylist()
            self._video_metadata = info, {row["episode_index"]: row for row in episodes}
        info, episodes = self._video_metadata
        episode = episodes[record["episode_index"]]
        prefix = f"videos/{feature}"
        path = self.path / "dataset" / info["video_path"].format(
            video_key=feature, chunk_index=episode[f"{prefix}/chunk_index"],
            file_index=episode[f"{prefix}/file_index"])
        timestamp = record["timestamp"] + episode[f"{prefix}/from_timestamp"]
        decode_options = {}
        if self.options['decode_device'] == 'cuda':
            from av.codec.hwaccel import HWAccel
            # Hardware errors must be visible, rather than silently falling back.
            av.logging.restore_default_callback()
            decode_options['hwaccel'] = HWAccel('cuda', device=str(self.options['gpu_device']),
                                               allow_software_fallback=False)
        with av.open(str(path), **decode_options) as container:
            stream = container.streams.video[0]
            stream.thread_count = self.options['decoder_threads']
            container.seek(int(timestamp / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                time = float(frame.pts * stream.time_base)
                if abs(time - timestamp) < 0.5 / info["fps"]:
                    return torch.from_numpy(frame.to_ndarray(format="rgb24").copy())
                if time > timestamp + 0.5 / info["fps"]:
                    break
        raise RuntimeError(f"Missing video frame at {timestamp}s in {path}")

    def close(self):
        if self._closed or self.mode == "r":
            return
        self._closed = True
        try:
            self._request({'op': 'close'})
        finally:
            self._stop_worker()

    def finish_episodes(self, outcomes):
        self.set_episode_outcomes(outcomes)
        self._request({'op': 'finish', 'outcomes': outcomes})

    def set_episode_outcomes(self, outcomes):
        path = self.path / 'episode_outcomes.json'
        previous = json.loads(path.read_text()) if path.exists() else []
        merged = {(r['world_id'], r['env_id'], r['episode_id']): r for r in previous}
        merged.update({(r['world_id'], r['env_id'], r['episode_id']): r for r in outcomes})
        super().set_episode_outcomes(list(merged.values()))

    def _request(self, request):
        if self._failure is not None:
            raise RuntimeError('LeRobot live writer previously failed') from self._failure
        expired = Event()
        def terminate_stalled_worker():
            expired.set()
            if self._process is not None and self._process.poll() is None:
                self._process.kill()
        # Also cover a blocked send: a stalled worker can fill the socket before
        # the caller reaches poll(). Killing it unblocks both send and receive.
        watchdog = Timer(self.options['worker_timeout'], terminate_stalled_worker)
        watchdog.daemon = True
        watchdog.start()
        try:
            send(self._connection, request)
            if not self._connection.poll(self.options['worker_timeout']):
                raise TimeoutError('LeRobot live writer timed out')
            response = receive(self._connection)
            if response.get('error'):
                raise RuntimeError(response['error'])
            return response
        except Exception as exc:
            if expired.is_set():
                exc = TimeoutError('LeRobot live writer timed out')
            self._failure = exc
            raise RuntimeError(f'LeRobot live writer failed; see {self.path / "writer.log"}: {exc}') from exc
        finally:
            watchdog.cancel()

    def _stop_worker(self):
        if self._connection is not None:
            self._connection.close()
        if self._process is not None:
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.terminate()
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
        if self._log is not None:
            self._log.close()
