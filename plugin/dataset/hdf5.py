"""Per-env HDF5 trajectories and streaming, multi-view MP4 previews."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import math
from pathlib import Path
from threading import Condition

import numpy as np
import torch

from plugin.dataset.aloha_validation import validate_episode, validate_fields
from plugin.dataset.common.base import BaseDataset
from roboevolve.observation.utils.storage import validate_storage_data, storage_metadata


class _Episode:
    """One trajectory; HDF5 runs on the writer, encoding on the video pool."""

    def __init__(self, owner, identity, number):
        import h5py
        self.owner, self.container, self.stream = owner, None, None
        self.record = dict(zip(("world_id", "env_id", "episode_id"), identity))
        self.record.update(id=number, data=f"data/episode{number}.hdf5", video=None,
                           frames=0, video_frames=0, complete=False, success=None, outcome="unknown")
        self.file = h5py.File(owner.path / self.record["data"], "x")
        self.file.attrs.update(format_version=2, **self.attributes())
        self.fields = {}
        for key, spec in owner.schema.items():
            shape = tuple(spec["storage_shape"])
            # Keep time chunks independent for images; planar RGB chunks improve
            # lossless compression without changing the public HWC array layout.
            chunk = 1 if key.startswith("sensor/") else owner.options["buffer_frames"]
            chunks = (chunk, *(max(1, d) for d in shape))
            if key.startswith("sensor/") and key.endswith("/rgb") and len(shape) == 3 and shape[-1] == 3:
                chunks = (*chunks[:-1], 1)
            self.fields[key] = self.file.create_dataset(f"data/{key}",
                shape=(0, *shape), maxshape=(None, *(d or None for d in shape)),
                chunks=chunks, dtype=spec["storage_dtype"],
                **owner.filters)
            self.fields[key].attrs.update(dtype=spec["dtype"], shape=spec["shape"], encoding=spec["encoding"])
        for key, dtype in (("frame_index", "i8"), ("row_index", "i4"),
                           ("simulation_time", "f8"), ("physics_step_count", "i8"),
                           ("frame_metadata", h5py.string_dtype())):
            self.file.create_dataset(f"index/{key}", shape=(0,), maxshape=(None,), dtype=dtype)

    def attributes(self):
        return {key: json.dumps(value, allow_nan=False) if isinstance(value, dict) else value
                for key, value in self.record.items() if value is not None} | {"video": self.record["video"] or ""}

    def append(self, rows):
        start, end = self.record["frames"], self.record["frames"] + len(rows)
        for key, field in self.fields.items():
            field.resize(end, axis=0)
            if field.size:
                field[start:end] = np.stack([row["data"][key] for row in rows])
        for key, field in self.file["index"].items():
            field.resize(end, axis=0)
            field[start:end] = [row[key] for row in rows]
        self.file.flush()
        self.record["frames"] = end

    def encode(self, rows):
        import av
        owner = self.owner
        if self.container is None:
            self.partial = owner.path / "video" / f".episode{self.record['id']}.partial.mp4"
            self.container = av.open(str(self.partial), "w", format="mp4")
            self.stream = self.container.add_stream("libx264", rate=owner.rate)
            self.stream.width, self.stream.height = owner.canvas
            self.stream.pix_fmt = "yuv420p"
            self.stream.thread_count = 1
            self.stream.options = {"preset": "veryfast", "crf": str(owner.options["video_crf"]),
                                   "tune": "zerolatency"}
        for row in rows:
            canvas = np.zeros((owner.canvas[1], owner.canvas[0], 3), dtype=np.uint8)
            for key, (x, y, width, height) in owner.views.items():
                canvas[y:y + height, x:x + width] = row["data"][key]
            frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
            frame.pts = self.record["video_frames"]
            frame.time_base = 1 / owner.rate
            for packet in self.stream.encode(frame):
                self.container.mux(packet)
            self.record["video_frames"] += 1

    def close(self, *, complete):
        try:
            if complete and self.owner.views and self.record["video_frames"] != self.record["frames"]:
                raise RuntimeError("HDF5/video frame count mismatch")
            if self.container is not None:
                try:
                    for packet in self.stream.encode():
                        self.container.mux(packet)
                finally:
                    self.container.close()
                    self.container = None
                if complete:
                    destination = f"video/episode{self.record['id']}.mp4"
                    self.partial.rename(self.owner.path / destination)
                    self.record["video"] = destination
            if complete and self.owner.options["training_robot"]:
                try:
                    validate_episode(self.file, self.owner.options["training_robot"], self.record["frames"])
                except (KeyError, ValueError) as error:
                    identity = tuple(self.record[k] for k in ("world_id", "env_id", "episode_id"))
                    self.owner.training_errors[identity] = str(error)
                    self.record.update(success=False, outcome="invalid", training_error=str(error))
                    complete = False
            self.record["complete"] = complete
            self.file.attrs.update(**self.attributes())
        finally:
            self.file.close()


class Hdf5Dataset(BaseDataset):
    DEFAULT_OPTIONS = {"compression": "lzf", "level": 4, "shuffle": True,
        "directory": ".", "buffer_frames": 16, "buffer_mb": 64,
        "video": True, "video_fps": None, "video_columns": 2, "video_crf": 20, "video_workers": 4,
        "video_order": [], "training_robot": None}

    def __init__(self, path, *, mode="w", **options):
        import h5py
        self.options = self.resolve_options(options)
        opts = self.options
        if mode not in ("w", "r") or opts["directory"] not in (".", ".."):
            raise ValueError("mode must be w/r and directory must be . or ..")
        if opts["compression"] not in ("gzip", "lzf", "none"):
            raise ValueError("HDF5 compression must be gzip, lzf or none")
        for key, low, high in (("level", 0, 9), ("buffer_frames", 1, None), ("buffer_mb", 1, None),
                               ("video_columns", 1, None), ("video_workers", 1, None), ("video_crf", 0, 51)):
            value = opts[key]
            if type(value) is not int or value < low or (high is not None and value > high):
                raise ValueError(f"Invalid HDF5 option {key}: {value}")
        if type(opts["video"]) is not bool or type(opts["shuffle"]) is not bool:
            raise ValueError("video and shuffle must be booleans")
        order = opts["video_order"]
        if not isinstance(order, (list, tuple)) or not all(isinstance(k, str) for k in order) or len(set(order)) != len(order):
            raise ValueError("video_order must contain unique observation keys")
        self.path, self.mode = (Path(path).expanduser() / opts["directory"]).resolve(), mode
        self._condition, self._closed, self._failure = Condition(), False, None
        self._next_frame, self._buffer_bytes, self._buffer_count = 0, 0, 0
        self._episodes, self._active, self._buffer = [], {}, {}
        self.training_errors = {}
        self.schema, self.views, self.canvas, self.rate = {}, {}, None, None
        self._legacy, self._pool, self._read_index = None, None, None
        if mode == "r":
            if (self.path / "frames.h5").exists():
                self._legacy = h5py.File(self.path / "frames.h5", "r")
            else:
                self._manifest = json.loads((self.path / "metadata.json").read_text())
                self.schema = self._manifest["fields"]
            return
        for name in ("data", "video", "metadata.json", "frames.h5"):
            if (self.path / name).exists():
                raise FileExistsError(self.path / name)
        self.filters = {} if opts["compression"] == "none" else {
            "compression": opts["compression"], "shuffle": opts["shuffle"]}
        if opts["compression"] == "gzip":
            self.filters["compression_opts"] = opts["level"]
        fps = opts["video_fps"]
        # The collector already persists the effective control rate before opening plugins.
        for config_path in (self.path / "config.yml", self.path.parent / "config.yml"):
            if config_path.exists():
                from omegaconf import OmegaConf
                config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
                dt = config.get("effective", {}).get("control_dt")
                if dt is not None:
                    expected = 1 / (dt * config["data"]["every_n_steps"])
                    if fps is not None and not math.isclose(fps, expected, rel_tol=1e-6):
                        raise ValueError("video_fps must match control_dt * every_n_steps")
                    fps = expected
                break
        if fps is not None:
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("video_fps must be finite and positive")
            self.rate = Fraction(str(fps)).limit_denominator(1_000_000)
        if opts["video"]:
            import av
            av.Codec("libx264", "w")  # Fail early, before writing any observations.
        (self.path / "data").mkdir(parents=True)
        self._pool = ThreadPoolExecutor(max_workers=opts["video_workers"], thread_name_prefix="hdf5-video")
        self._save_metadata()

    def _save_metadata(self):
        manifest = {"format": "roboevolve.hdf5", "version": 2, "fields": self.schema,
            "config": "config.yml" if (self.path / "config.yml").exists() else None,
            "video": {"fps": float(self.rate) if self.rate else None, "codec": "h264",
                      "views": self.views, "size": self.canvas},
            "episodes": [episode.record for episode in self._episodes]}
        temporary = self.path / ".metadata.json.tmp"
        temporary.write_text(json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n")
        temporary.replace(self.path / "metadata.json")

    def set_episode_outcomes(self, outcomes):
        import h5py
        with self._condition:
            if self._closed or self.mode != "w":
                raise RuntimeError("Dataset is closed or read-only")
            keys = ("world_id", "env_id", "episode_id")
            labels = {tuple(row[key] for key in keys): row for row in outcomes}
            if len(labels) != len(outcomes) or any(type(row.get("success")) is not bool for row in outcomes):
                raise ValueError("Episode outcomes require unique identities and boolean success")
            for episode in self._episodes:
                label = labels.get(tuple(episode.record[key] for key in keys))
                if label is None or "training_error" in episode.record:
                    continue  # Earlier/reset episodes remain explicitly unknown.
                episode.record.update({key: label[key] for key in
                    ("success", "outcome", "error", "session_state", "checks", "interruption_reason", "failure") if key in label})
                if episode.file.id.valid:
                    episode.file.attrs.update(**episode.attributes())
                else:
                    with h5py.File(self.path / episode.record["data"], "r+") as source:
                        source.attrs.update(**episode.attributes())
            self._save_metadata()

    def finish_episodes(self, outcomes):
        with self._condition:
            self._flush()
            self.set_episode_outcomes(outcomes)
            identities = {(row["world_id"], row["env_id"], row["episode_id"]) for row in outcomes}
            for address, episode in tuple(self._active.items()):
                identity = (*address, episode.record["episode_id"])
                if identity in identities:
                    episode.close(complete=True)
                    del self._active[address]
            self._save_metadata()

    def _prepare(self, data, metadata):
        rows = metadata.get("rows", [])
        if not rows or not data:
            raise ValueError("HDF5 requires observation fields and metadata.rows identifying each env")
        identities = [(row["world_id"], row["env_id"], row["episode_id"]) for row in rows]
        if any(not isinstance(world, str) or not world or type(env) is not int or env < 0
               or type(episode) is not int or episode < 0 for world, env, episode in identities):
            raise ValueError("metadata.rows requires world_id strings and nonnegative env_id/episode_id integers")
        if len({identity[:2] for identity in identities}) != len(rows):
            raise ValueError("metadata.rows contains duplicate world/env identities")
        encoded_metadata = json.dumps(metadata, separators=(",", ":"), allow_nan=False)
        arrays, schema = {}, {}
        for key, value in data.items():
            if not key or any(part in ("", ".", "..") for part in key.split("/")):
                raise ValueError(f"Invalid observation key: {key!r}")
            if (not isinstance(value, torch.Tensor) or value.ndim == 0 or value.device.type != "cpu"
                    or value.layout != torch.strided or value.shape[0] != len(rows)):
                raise TypeError(f"{key}: expected a CPU Tensor with {len(rows)} rows")
            value = value.detach().contiguous()
            try:
                array = value.numpy().copy()
                encoding = "native"
            except TypeError:
                array = value.view(torch.uint8).reshape(len(rows), -1).numpy().copy()
                encoding = "bytes"
            arrays[key] = array
            schema[key] = {"dtype": str(value.dtype).removeprefix("torch."), "shape": list(value.shape[1:]),
                "encoding": encoding, "storage_shape": list(array.shape[1:]), "storage_dtype": array.dtype.str}
        for key in schema:
            if any("/".join(key.split("/")[:i]) in schema for i in range(1, len(key.split("/")))):
                raise ValueError(f"Observation keys conflict at {key}")
        if self.schema and schema != self.schema:
            raise ValueError("HDF5 observation schema changed within a collection")
        if not self.schema:
            if self.options["training_robot"]:
                validate_fields(arrays, self.options["training_robot"], len(rows))
            cameras = sorted(key for key in schema if key.startswith("sensor/") and key.endswith("/rgb"))
            order = {key: i for i, key in enumerate(self.options["video_order"])}
            cameras.sort(key=lambda key: (order.get(key, len(order)), key))
            if cameras and self.options["video"]:
                if self.rate is None:
                    raise ValueError("Set video_fps for standalone RGB writers, or provide collection config.yml")
                for key in cameras:
                    if schema[key]["dtype"] != "uint8" or len(schema[key]["shape"]) != 3 or schema[key]["shape"][-1] != 3:
                        raise ValueError(f"{key}: video requires uint8 [N, H, W, 3] RGB")
                height = max(schema[key]["shape"][0] for key in cameras)
                width = max(schema[key]["shape"][1] for key in cameras)
                columns = min(len(cameras), self.options["video_columns"])
                for i, key in enumerate(cameras):
                    h, w, _ = schema[key]["shape"]
                    self.views[key] = (i % columns * width, i // columns * height, w, h)
                self.canvas = (math.ceil(width * columns / 2) * 2,
                               math.ceil(height * math.ceil(len(cameras) / columns) / 2) * 2)
                (self.path / "video").mkdir()
            self.schema = schema
        return identities, arrays, encoded_metadata

    def write(self, frame_index, data, metadata):
        validate_storage_data(data)
        metadata = storage_metadata(metadata)
        # A local collector can have multiple workers. Serialize HDF5 and preserve
        # global frame order; only independent episode video encoders run in parallel.
        with self._condition:
            if self._closed or self.mode != "w":
                raise RuntimeError("Dataset is closed or read-only")
            if type(frame_index) is not int or frame_index < 0:
                raise ValueError("frame_index must be a nonnegative integer starting at zero")
            while frame_index > self._next_frame and not self._closed and self._failure is None:
                expected = self._next_frame
                notified = self._condition.wait(timeout=60)
                if not notified and self._next_frame == expected and self._failure is None and not self._closed:
                    self._failure = RuntimeError(f"Missing HDF5 frame {expected}; indices must be contiguous from zero")
                    self._condition.notify_all()
            if self._closed or self.mode != "w":
                raise RuntimeError("Dataset is closed or read-only")
            if self._failure is not None:
                raise self._failure
            if frame_index < self._next_frame:
                raise FileExistsError(f"Frame {frame_index} already exists")
            try:
                identities, arrays, encoded = self._prepare(data, metadata)
                worlds = {world["world_id"]: world for world in metadata.get("worlds", [])}
                for row_index, identity in enumerate(identities):
                    previous = self._active.get(identity[:2])
                    if previous is not None and previous.record["episode_id"] != identity[2]:
                        if identity[2] <= previous.record["episode_id"]:
                            raise ValueError("episode_id must increase on reset")
                        self._flush()
                        previous.close(complete=True)
                        del self._active[identity[:2]]
                    episode = self._active.get(identity[:2])
                    if episode is None:
                        episode = _Episode(self, identity, len(self._episodes))
                        self._episodes.append(episode)
                        self._active[identity[:2]] = episode
                    row = metadata['rows'][row_index]
                    if row.get('instruction') and 'description' not in episode.record:
                        import h5py
                        primary = row['instruction']
                        choices = row.get('instructions', [primary])
                        if not choices or choices[0] != primary:
                            raise ValueError('The primary instruction must be first in the episode descriptions')
                        episode.file.create_dataset('instructions', data=choices, dtype=h5py.string_dtype('utf-8'))
                        episode.file.attrs['description'] = episode.record['description'] = primary
                    world = worlds.get(identity[0], {})
                    self._buffer.setdefault(episode, []).append({"frame_index": frame_index,
                        "row_index": row_index, "simulation_time": world.get("simulation_time", float("nan")),
                        "physics_step_count": world.get("physics_step_count", -1),
                        # Keep shared metadata once, not once per env/camera.
                        "frame_metadata": encoded if row_index == 0 else "",
                        "data": {key: array[row_index] for key, array in arrays.items()}})
                self._buffer_bytes += sum(array.nbytes for array in arrays.values())
                self._buffer_count += 1
                self._next_frame += 1
                if (self._buffer_count >= self.options["buffer_frames"]
                        or self._buffer_bytes >= self.options["buffer_mb"] * 1024**2):
                    self._flush()
            except BaseException as error:
                self._failure = error
                raise
            finally:
                self._condition.notify_all()

    def _flush(self):
        buffers, self._buffer = self._buffer, {}
        self._buffer_count = self._buffer_bytes = 0
        futures = []
        errors = []
        try:
            for episode, rows in buffers.items():
                episode.append(rows)
                if self.views:
                    futures.append(self._pool.submit(episode.encode, rows))
        except Exception as error:
            errors.append(error)
        # Drain every encoder even if HDF5 or a sibling encoder fails.
        for future in futures:
            try:
                future.result()
            except Exception as error:
                errors.append(error)
        if errors:
            self._failure = ExceptionGroup("HDF5 writing/encoding failed", errors)
            raise self._failure
        self._save_metadata()
        self._read_index = None

    def read(self, frame_index, keys=None):
        import h5py
        with self._condition:
            if self._legacy is not None:
                group = self._legacy[str(frame_index)]
                fields = {field.attrs["key"]: field for field in group.values()}
                data = {}
                for key in fields if keys is None else keys:
                    field = fields[key]
                    raw = torch.from_numpy(field[...]).reshape(-1)
                    data[key] = raw.view(getattr(torch, field.attrs["dtype"])).reshape(tuple(field.attrs["shape"]))
                return {"frame_index": frame_index, "data": data, "metadata": json.loads(group.attrs["metadata"])}
            if self.mode == "w" and not self._closed:
                self._flush()
            if self._read_index is None:
                manifest = json.loads((self.path / "metadata.json").read_text())
                self._read_index = {}
                for episode in manifest["episodes"]:
                    with h5py.File(self.path / episode["data"], "r") as source:
                        for offset, (index, row) in enumerate(zip(source["index/frame_index"][:], source["index/row_index"][:])):
                            self._read_index.setdefault(int(index), []).append((int(row), episode["data"], offset))
            selected = list(self.schema if keys is None else keys)
            for key in selected:
                if key not in self.schema:
                    raise KeyError(key)
            data, metadata = {key: [] for key in selected}, None
            entries = sorted(self._read_index[frame_index])
            for _, filename, offset in entries:
                with h5py.File(self.path / filename, "r") as source:
                    encoded = source["index/frame_metadata"].asstr()[offset]
                    if encoded:
                        metadata = json.loads(encoded)
                    for key in selected:
                        spec = self.schema[key]
                        value = torch.from_numpy(np.array(source[f"data/{key}"][offset], copy=True))
                        if spec["encoding"] == "bytes":
                            value = value.view(getattr(torch, spec["dtype"])).reshape(spec["shape"])
                        data[key].append(value)
            if metadata is None or [row for row, _, _ in entries] != list(range(len(metadata["rows"]))):
                raise ValueError(f"Incomplete HDF5 frame {frame_index}")
            return {"frame_index": frame_index, "data": {key: torch.stack(values) for key, values in data.items()},
                    "metadata": metadata}

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
            if self.mode == "r":
                if self._legacy is not None:
                    self._legacy.close()
                return
            errors = [self._failure] if self._failure is not None else []
            try:
                if not errors:
                    self._flush()
            except Exception as error:
                errors.append(error)
            for episode in self._active.values():
                try:
                    episode.close(complete=not errors)
                except Exception as error:
                    errors.append(error)
            self._pool.shutdown(wait=True)
            self._buffer.clear()
            self._save_metadata()
            if errors:
                raise ExceptionGroup("HDF5 collection failed", errors)
