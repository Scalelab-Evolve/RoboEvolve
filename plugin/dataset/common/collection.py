"""One shared Observation read and bounded, ordered writes to Dataset plugins."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fnmatch import fnmatchcase
from pathlib import Path
import math

from roboevolve.configs import save_config
from plugin.dataset.common.loading import dataset_class
from roboevolve.observation.utils.storage import is_storable_key, validate_storage_keys, storage_metadata


_DEPTH_FIELDS = {
    "depth", "raw_depth", "background_depth", "distance_to_image_plane", "distance_to_camera",
}


def capture_keys(patterns, available_keys, *, save_depth=False, robot=True):
    """Select fields before reading observations for collection and evaluation."""
    if type(save_depth) is not bool:
        raise TypeError("data.save_depth must be a boolean")
    selected = {}
    for pattern in patterns:
        if any(char in pattern for char in "*?["):
            matches = (key for key in available_keys if fnmatchcase(key, pattern))
        else:
            validate_storage_keys((pattern,))
            matches = (pattern,)  # Explicit fields like effort can be lazy.
        for key in matches:
            if not is_storable_key(key) or (not robot and key.startswith("robot/")):
                continue
            if not save_depth and key.startswith("sensor/") and key.rsplit("/", 1)[-1] in _DEPTH_FIELDS:
                continue
            selected[key] = None
    return list(selected)


class DatasetCollection:
    def __init__(self, config, *, available_keys):
        self.config = deepcopy(config)
        data = self.config["data"]
        self.every_n_steps = data["every_n_steps"]
        self.max_pending = data["max_pending"]
        self.camera_source = None
        for name in ("every_n_steps", "max_pending"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"data.{name} must be a positive integer")
        if type(data["robot"]) is not bool:
            raise ValueError("data.robot must be a boolean")
        if not data["datasets"]:
            raise ValueError("Configure at least one Dataset")
        self.path = Path(data["path"]).expanduser().resolve()
        data["path"] = str(self.path)
        classes = {}
        for name, spec in data["datasets"].items():
            if not name.isidentifier():
                raise ValueError("Dataset names must be Python identifiers")
            if set(spec) - {"type", "keys", "options", "resolved_keys"}:
                raise ValueError(f"Unknown Dataset configuration fields for {name}")
            cls = classes[name] = dataset_class(spec["type"])
            spec["options"] = cls.resolve_options(spec.get("options", {}))
            if "fps" in spec["options"]:
                dt = self.config.get("effective", {}).get("control_dt")
                if dt is not None:
                    rate = 1 / (dt * self.every_n_steps)
                    fps = spec["options"]["fps"]
                    if fps is None:
                        fps = spec["options"]["fps"] = round(rate)
                    if not math.isclose(fps, rate, rel_tol=1e-6):
                        raise ValueError("Dataset fps must match control_dt * every_n_steps")
            patterns = spec["keys"]
            if not isinstance(patterns, list) or not all(isinstance(key, str) and key for key in patterns):
                raise ValueError("Dataset keys must be a list of nonempty field names/patterns")
            spec["resolved_keys"] = capture_keys(patterns, available_keys, robot=data["robot"],
                                                 save_depth=data.get("save_depth", False))
            if not spec["resolved_keys"]:
                raise ValueError(f"Dataset {name!r} selects no observation fields")
        self.keys = tuple(dict.fromkeys(key for spec in data["datasets"].values() for key in spec["resolved_keys"]))
        self._datasets = {}
        self._pending = deque()
        self._frame_index = self._calls = 0
        self._closed = False
        self._failure = None
        self.path.mkdir(parents=True, exist_ok=True)
        # Reject an existing collection before opening any plugin for writing.
        save_config(self.path / "config.yml", self.config)
        try:
            for name, cls in classes.items():
                self._datasets[name] = cls(self.path / name, **data["datasets"][name]["options"])
        except BaseException:
            for dataset in self._datasets.values():
                dataset.close()
            raise
        # Preserve frame order and the BaseDataset single-writer contract.
        # Video backends own their bounded parallel encoder pools.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dataset-writer")

    def _check_pending(self):
        if self._failure is not None:
            raise self._failure
        while self._pending and (self._pending[0].done() or len(self._pending) >= self.max_pending):
            try:
                self._pending.popleft().result()
            except BaseException as error:
                self._failure = error
                raise

    def save(self, observation, *, world_ids=None, env_ids=None, metadata=None, force=False, on_frame=None):
        if self._closed:
            raise RuntimeError("Dataset collection is closed")
        self._check_pending()
        call = self._calls
        self._calls += 1
        if not force and call % self.every_n_steps:
            return None
        # Capacity is acquired before fetching/cloning large image buffers.
        request = None
        keys = self.keys
        if self.camera_source is not None and hasattr(observation, "permits") and observation.permits(keys):
            names = [k.split("/")[1] for k in keys if k.startswith("sensor/") and k.endswith("/rgb")]
            if names:
                request = self.camera_source.current_camera_frame(observation.metadata, names)
            if request is not None:
                keys = tuple(k for k in keys if not (k.startswith("sensor/") and k.endswith("/rgb")))
        values = observation.read_many(keys, world_ids=world_ids, env_ids=env_ids, target_device="cpu")
        data = {}
        for key, value in values.items():
            data[key] = value.detach().clone()
        frame = self._frame_index
        self._frame_index += 1
        meta = deepcopy(storage_metadata(metadata or {}))
        indices = None if env_ids is None else tuple(env_ids)

        def write_frame():
            if request is not None:
                images = request.result()
                for key in self.keys:
                    if key.startswith("sensor/") and key.endswith("/rgb"):
                        rgb = images[key.split("/")[1]]["rgb"]
                        data[key] = rgb.to("cpu", copy=True) if indices is None else rgb[list(indices)].cpu()
            if on_frame is not None:
                on_frame(data)
            return self._write(frame, data, meta)

        future = self._executor.submit(write_frame)
        self._pending.append(future)
        return future

    def _write(self, index, values, metadata):
        result = {}
        for name, dataset in self._datasets.items():
            keys = self.config["data"]["datasets"][name]["resolved_keys"]
            result[name] = dataset.write(index, {key: values[key] for key in keys}, metadata)
        return result

    def finish_episodes(self, outcomes):
        # The Session barrier prevents new frames while this queue is drained.
        for future in self._pending:
            future.result()
        self._pending.clear()
        for dataset in self._datasets.values():
            self._executor.submit(dataset.finish_episodes, outcomes).result()

    def close(self, *, outcomes=None):
        if self._closed:
            return
        self._closed = True
        errors = []
        for future in self._pending:
            try:
                future.result()
            except Exception as error:
                errors.append(error)
        # Close plugins even if one writer/close failed, on the writer thread.
        for dataset in self._datasets.values():
            if outcomes is not None:
                try:
                    self._executor.submit(dataset.set_episode_outcomes, outcomes).result()
                except Exception as error:
                    errors.append(error)
            try:
                self._executor.submit(dataset.close).result()
            except Exception as error:
                errors.append(error)
        self._executor.shutdown(wait=True)
        if self._failure is not None:
            errors.insert(0, self._failure)
        if errors:
            raise ExceptionGroup("Dataset collection failed", errors)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
