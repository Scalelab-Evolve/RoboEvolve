"""Process-local, lazy manager for sensors owned by one BaseScene."""
from __future__ import annotations


from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Iterator

import torch

from roboevolve.utils.routing import PathRouter
from roboevolve.utils.indexing import as_tensor, select_env_ids
from roboevolve.engine.renderer.camera import CameraSensor
from roboevolve.engine._isaaclab.arrays import tensor_data

from roboevolve.scene.sensor.sensors.base_sensor import BaseSensor, SensorCfg, SensorSample, SensorWrapperCfg
from roboevolve.scene.sensor.sensors.camera_mix_3dgs import CameraMix3DGS


_POSITION_FIELDS = {"pos_w": "pos", "contact_pos_w": "contact_pos"}


@dataclass
class SensorManagerCfg:
    """Sensor registry behavior; sensor instances are declared by EnvBuilder."""

    relax_camera_rotation: bool = False


class SensorManager:
    """Bind Scene-owned sensors and expose their data on demand.

    Scene owns imported resources. ``sample`` schedules requested camera batches
    through their renderer before running image wrappers and publishing data.
    """

    def __init__(self, cfg: SensorManagerCfg | None = None, *, world: Any | None = None,
                 runtime: Any | None = None) -> None:
        self.cfg = cfg if cfg is not None else SensorManagerCfg()
        self.world = world
        self.runtime = runtime
        self._sensors: dict[str, BaseSensor] = {}
        self._natives: dict[str, BaseSensor] = {}
        self._wrappers: dict[str, Any] = {}
        self._wrapper_configs: dict[str, SensorWrapperCfg] = {}
        self._renderers = {}
        self._rgb_executor = None
        self._stream_names = ()
        self._prefetched_rgb = None
        self._configs: dict[str, Any] = {}
        self._declarations: dict[str, Any] = {}
        self._samples: dict[str, Any] = {}
        self._camera_rows: dict[str, set[int]] = {}
        self._capture_plan: tuple[str, ...] | None = None
        self._requests: set[str] = set()
        self._state: Any = None
        self._env_nums = None if world is None else int(world.cfg.scene.num_envs)
        self._initialized = False
        self._closed = False

        self.register_observation()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("SensorManager is closed.")

    def register_observation(self):
        self._observations = PathRouter()
        for native_field, field in _POSITION_FIELDS.items():
            self._observations.register(f"<name>/{field}/env", self._read_env_position, field=native_field)
            self._observations.register(f"<name>/{field}/world", self._read_sensor, field=native_field)
        self._observations.register("<name>/<path:field>", self._read_sensor)

    @staticmethod
    def _name(sensor: Any, name: str | None = None) -> str:
        value = name if name is not None else sensor.name
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Sensor name must be a non-empty string.")
        return value.strip()

    def add(self, sensor: BaseSensor, name: str | None = None) -> Any:
        self._check_open()
        sensor_name = self._name(sensor, name)
        if sensor_name in self._sensors:
            raise ValueError(f"Sensor already exists: {sensor_name!r}.")
        self._validate_batch(sensor)
        self._sensors[sensor_name] = self._natives[sensor_name] = sensor
        if self._initialized:
            try:
                self._publish_instance_paths()
            except BaseException:
                self._sensors.pop(sensor_name)
                self._natives.pop(sensor_name)
                raise
        return sensor

    def create(self, cfg: SensorCfg) -> None:
        """Register one SensorCfg before the InteractiveScene is initialized."""
        self._check_open()
        name = str(cfg.name).strip()
        if name in self._sensors or name in self._declarations or name in self._configs:
            raise ValueError(f"Sensor already exists: {name!r}.")
        if cfg.wrapper is not None:
            cfg = replace(cfg, native_cfg=cfg.wrapper.prepare_native_cfg(cfg.native_cfg, world=self.world))
        from roboevolve.scene.rendering import bind_world_render
        bind_world_render(cfg.native_cfg, getattr(getattr(self.world, "cfg", None), "render", {}))
        self._declarations[name] = cfg
        if cfg.native_cfg is not None:
            self._configs[name] = cfg.native_cfg

    def register_configs(self, configs: Mapping[str, Any]) -> None:
        """Register sensor declarations before Scene native handles exist.

        The declaration is metadata only; this method never constructs a
        sensor or touches its ``data`` property.  :meth:`initialize` resolves
        each declaration against the already replicated InteractiveScene.
        """
        self._check_open()
        for name in configs:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Sensor config names must be non-empty strings.")
            if name in self._configs:
                if self._configs[name] != configs[name]:
                    raise ValueError(f"Sensor config already exists: {name!r}.")
        from roboevolve.scene.rendering import bind_world_render
        for native in configs.values():
            bind_world_render(native, getattr(getattr(self.world, "cfg", None), "render", {}))
        self._configs.update(configs)

    def configs(self) -> tuple[Any, ...]:
        return tuple(self._declarations.values())

    def has_config(self, name: str) -> bool:
        return name in self._configs

    def get(self, name: str) -> Any:
        try:
            return self._sensors[name]
        except KeyError as exc:
            raise KeyError(f"Unknown Sensor: {name!r}") from exc

    def camera(self, name: str) -> CameraSensor:
        """Resolve an observer's camera selection without exposing its SDK handle."""
        sensor = self._natives[name]
        if not isinstance(sensor, CameraSensor):
            raise ValueError(f"Sensor {name!r} is not a configurable camera")
        return sensor

    def _publish_instance_paths(self):
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            from roboevolve.scene.layout import InstanceBinding
            bindings = {}
            for name, sensor in self._natives.items():
                if hasattr(sensor, "camera_paths"):
                    bindings[name] = InstanceBinding(sensor.camera_paths, tuple(range(sensor.num_instances)))
                elif getattr(getattr(sensor, "cfg", None), "prim_path", None):
                    bindings[name] = sensor.cfg.prim_path
            resources.publish_instance_bindings("sensor", bindings)

    def remove(self, name: str, *, destroy: bool = False) -> Any:
        sensor = self._sensors.pop(name)
        self._natives.pop(name)
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            resources.forget_instance_binding("sensor", name)
        wrapper = self._wrappers.pop(name, None)
        self._wrapper_configs.pop(name, None)
        if destroy and wrapper is not None:
            wrapper.close()  # Only adapter resources; never destroy native.
        self._samples.pop(name, None)
        self._requests.discard(name)
        return sensor

    def wrap(self, name: str, config: SensorWrapperCfg) -> Any:
        """Bind a manager-owned wrapper to an already registered native sensor."""
        self._check_open()
        if name in self._wrappers:
            raise ValueError(f"Sensor {name!r} already has a wrapper")
        native = self.get(name)
        wrapped = config.bind(native, world=self.world)
        try:
            self._validate_batch(wrapped)
        except BaseException:
            wrapped.close()
            raise
        self._sensors[name] = self._wrappers[name] = wrapped
        self._wrapper_configs[name] = config
        self._samples.pop(name, None)
        return wrapped

    def items(self) -> tuple[tuple[str, Any], ...]:
        return tuple(self._sensors.items())

    def names(self) -> tuple[str, ...]:
        return tuple(self._sensors)

    def available_keys(self) -> tuple[str, ...]:
        # Enumerate declarations without accessing native data/rendering.
        keys = []
        configs = dict(self._configs)
        configs.update({name: sensor.cfg
                        for name, sensor in self._sensors.items()})
        for name, cfg in configs.items():
            # Native SDK configs differ: camera data_types is absent on contact/ray sensors.
            data_types = getattr(cfg, "data_types", None)
            declaration = self._declarations.get(name)
            if declaration is not None:
                keys.extend(f"{name}/{field}" for field in declaration.metadata.get("observation_fields", ()))
                if declaration.wrapper is not None:
                    keys.extend(f"{name}/{field}" for field in declaration.wrapper.output_fields)
            if data_types is not None:
                keys.extend(f"{name}/{field}" for field in data_types)
                keys.extend(f"{name}/{field}" for field in ("pos_w", "quat_w_world", "intrinsic_matrices"))
        for key in tuple(keys):
            name, _, native_field = key.partition("/")
            if native_field in _POSITION_FIELDS:
                keys.extend(f"{name}/{_POSITION_FIELDS[native_field]}/{frame}" for frame in ("env", "world"))
        return tuple(dict.fromkeys(keys))

    def values(self) -> tuple[Any, ...]:
        return tuple(self._sensors.values())

    def __contains__(self, name: str) -> bool:
        return name in self._sensors

    def __getitem__(self, name: str) -> Any:
        return self.get(name)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._sensors.values())

    def __len__(self) -> int:
        return len(self._sensors)

    def _validate_batch(self, sensor: Any) -> None:
        count = sensor.num_instances
        if self._env_nums is not None and count != self._env_nums:
            raise ValueError(f"Sensor batch has {count} instances; World has {self._env_nums} environments.")

    def _native_for(self, scene: Any, name: str) -> Any | None:
        declaration = self._declarations.get(name)
        return scene.sensors.get(declaration.scene_name if declaration else name)

    def initialize(self, *, env_nums: int | None = None,
                   sim: Any = None, scene: Any = None) -> None:
        self._check_open()
        from .isaaclab import bind_sensor

        if self.world is None:
            raise RuntimeError("SensorManager requires an owning BaseScene.")
        if self._initialized:
            return
        count = int(self.world.cfg.scene.num_envs)
        if env_nums is not None and env_nums != count:
            raise ValueError("env_nums does not match the owning World.")
        self._env_nums = env_nums if env_nums is not None else count
        select_env_ids(None, self._env_nums)
        if scene is None:
            scene = self.world.scene
        names = list(self._configs)
        for name, cfg in self._declarations.items():
            if name not in names:
                names.append(name)
        for name in names:
            if name in self._sensors:
                continue
            native = self._native_for(scene, name)
            if native is None:
                raise KeyError(f"Configured sensor {name!r} is missing from the InteractiveScene.")
            sensor = bind_sensor(native, world=self.world, sim=sim, renderers=self._renderers)
            self.add(sensor, name)
            declaration = self._declarations.get(name)
            if declaration is not None and declaration.wrapper is not None:
                try:
                    self.wrap(name, declaration.wrapper)
                except BaseException:
                    self._sensors.pop(name, None)
                    self._natives.pop(name, None)
                    raise
        for sensor in self._sensors.values():
            self._validate_batch(sensor)
        self._publish_instance_paths()
        self._initialized = True

    def _read_data(self, name: str, data: Any = None, *, publish=True) -> Any:
        if data is None:
            data = self.get(name).data
        state = self._state
        sample = SensorSample(
            payload=data,
            simulation_time=0.0 if state is None else float(state.simulation_time),
            physics_step_id=0 if state is None else int(state.physics_step_count),
            world_id="world" if self.world is None else self.world.world_id,
            env_ids=tuple(range(self._env_nums)) if self._env_nums is not None else None,
            resource_generation=0 if self.world is None else int(self.world.resource_generation),
            topology_generation=0 if self.world is None else int(self.world.topology_generation),
        )
        if publish:
            self._samples[name] = sample
        return sample

    def rebind(self, *, sim: Any, scene: Any) -> None:
        """Reborrow sensors after a native scene rebuild, without stepping physics.

        Recreate camera mounts, borrowed data buffers and renderer scene inputs.
        Merely setting _initialized=False would skip all existing sensor names.
        Standalone plugin sensors and capture subscriptions remain registered.
        """
        self._check_open()
        wrappers = {}
        for name in tuple(self._natives):
            if self._native_for(scene, name) is not None:
                if name in self._wrapper_configs:
                    wrappers[name] = self._wrapper_configs.pop(name)
                wrapper = self._wrappers.pop(name, None)
                if wrapper is not None:
                    wrapper.close()
                self._sensors.pop(name)
                self._natives.pop(name)
        for renderer in self._renderers.values():
            renderer.close()  # Adapters own their bindings, not the native sensors.
        self._renderers.clear()
        self.invalidate()
        self._initialized = False
        self.world.engine.rebind_scene_data()
        self.initialize(sim=sim, scene=scene)
        for name, config in wrappers.items():
            if name not in self._wrappers:
                self.wrap(name, config)

    def submit_camera_shards(self, fields, *, env_ids):
        """Select explicit image channels before exposing each worker's owned batch."""
        for name, channel in fields.values():
            camera = self._natives.get(name)
            if (not isinstance(camera, CameraSensor) or name in self._wrappers
                    or channel not in camera.cfg.data_types):
                raise ValueError(f"Not a native camera channel: {name}/{channel}")

        def select(shards):
            return {rows: {key: images[name][channel] for key, (name, channel) in fields.items()}
                    for rows, images in shards.items()}

        names = tuple(dict.fromkeys(name for name, _ in fields.values()))
        future = self.submit_rgb(names, select, env_ids=env_ids, all_channels=True, sharded=True)
        if future is None:
            raise ValueError("Camera shards require pipelined resident OVRTX cameras")
        return future

    def submit_rgb(self, names, consume=None, *, all_channels=False, env_ids=None, sharded=False):
        """Queue OVRTX camera tiles, or return None for the regular sensor path.

        Only the owner reads scene data. A single receiver copies every tile
        before releasing the worker's shared buffers. Futures contain owned tensors on the World device
        indexed by sensor name and then environment, in requested order. With
        sharded=True each environment tuple maps to its worker-local batch instead.
        """
        self._check_open()
        names = tuple(dict.fromkeys(names))
        if not names or not getattr(self.world.cfg, "render", {}).get("pipeline", True):
            return None
        rows = None if env_ids is None else select_env_ids(env_ids, self._env_nums)
        # The native tiles of an opted-in wrapper may be prefetched, but never
        # delivered as the wrapper's output. sample() applies its processing.
        if any(name in self._wrappers and not (
            all_channels and getattr(self._wrappers[name], "prefetch_native_rgb", False)
        ) for name in names):
            return None
        if (not sharded and self._prefetched_rgb is not None and not all_channels
                and set(names).issubset(self._stream_names)):
            # Preview and recording can share a command snapshot without a second render.
            snapshot = self._prefetched_rgb

            def select_rgb():
                channels = snapshot.result()
                images = {name: channels[name]["rgb"] for name in names}
                if rows is not None:
                    images = {k: v[list(rows)] for k, v in images.items()}
                return images if consume is None else consume(images)

            return self._rgb_executor.submit(select_rgb)
        cameras = [self._natives.get(n) for n in names]
        if any(not isinstance(c, CameraSensor) or "rgb" not in c.cfg.data_types
               or c.cfg.update_period for c in cameras):
            return None
        renderer = cameras[0].renderer
        if any(c.renderer is not renderer for c in cameras) or getattr(renderer, "backend_id", None) != "ovrtx":
            return None
        bridge = renderer.native
        resident = getattr(bridge, "resident_envs_per_worker", 0)
        if sharded and not resident:
            raise ValueError("Sharded output requires resident_envs_per_worker")
        if rows is None and (bridge.env_batch_size or resident):
            rows = select_env_ids(None, self._env_nums)
        if rows is None:
            paths = {p for c in cameras for p in c.camera_paths}
            if not bridge.engines or bridge.calibration_dirty or paths != bridge.camera_index.keys():
                self.sample(names=names, force=True)
        sizes = [len(c.camera_paths) if rows is None else len(rows) for c in cameras]
        if self._rgb_executor is None:
            self._rgb_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ovrtx-receive")

        device = getattr(self.world, "device_id", None)

        def stack(tiles):
            # Local IPC tiles are strided CUDA views. Ray and isolated workers
            # deliver host arrays, which can be uploaded in one batch.
            tensors = [torch.as_tensor(tile) for tile in tiles]
            if all(t.device == tensors[0].device for t in tensors):
                return torch.stack(tensors).to(device)
            return torch.stack([t.to(device) for t in tensors])

        def copy_images(tiles):
            offset = 0
            images = {}
            for name, count in zip(names, sizes):
                rows = tiles[offset:offset + count]
                if all_channels:
                    channels = {k: stack([t[k] for t in rows]) for k in rows[0]
                                if k != "rgb" or "rgba" not in rows[0]}
                    if "rgb" in rows[0] and "rgba" in rows[0]:
                        channels["rgb"] = channels["rgba"][..., :3]
                    images[name] = channels
                else:
                    images[name] = stack(rows)
                offset += count
            return images if consume is None else consume(images)

        if rows is not None:
            active, options = rows, {}
            if resident:
                from roboevolve.engine.renderer.ovrtx.resident import selected_rows
                from roboevolve.engine.renderer.ovrtx.transfer import CameraDelivery

                active = selected_rows(rows, self._env_nums, resident)
                target = torch.device("cpu" if device is None else device)
                options["delivery"] = CameraDelivery(names, tuple(rows), target, sharded, consume)
                options["available"] = tuple(c for c in self._natives.values()
                                             if isinstance(c, CameraSensor) and c.renderer is renderer)
            self.world.engine.prepare_capture(env_ids=active)
            return bridge.submit_rows(self.world.engine.fabric.read(), cameras, rows, self._rgb_executor,
                                      copy_images, all_channels=all_channels, **options)
        self.world.engine.prepare_capture()
        return bridge.submit_rgb(self.world.engine.fabric.read(), cameras, self._rgb_executor,
                                 copy_images, all_channels=all_channels)

    def stream_rgb(self, names):
        """Prefetch selected interactive views at the end of each physics command."""
        # Check-only camera sensors must share the fixed OVRTX product layout
        # even when a policy or recorder never requests their images.
        wrapped = [name for name, sensor in self._wrappers.items()
                   if getattr(sensor, "prefetch_native_rgb", False)]
        if getattr(self.world.cfg, "render", {}).get("on_demand", False):
            names = ()
        selected = tuple(dict.fromkeys([*names, *wrapped])) if names else ()
        if selected != self._stream_names:
            self._stream_names = selected
            self._prefetched_rgb = None

    def prefetch_rgb(self):
        if self._stream_names:
            self._prefetched_rgb = self.submit_rgb(self._stream_names, all_channels=True)

    def current_camera_frame(self, metadata, names):
        """Borrow only the owned result for this exact command revision."""
        if (self._prefetched_rgb is None or self._state is None
                or self.world.world_id != metadata.get("world_id")
                or self.world.revision != metadata.get("revision")
                or self._state.physics_step_count != metadata.get("physics_step")
                or not set(names).issubset(self._stream_names)
                or not self._wrappers.keys().isdisjoint(names)):
            return None
        return self._prefetched_rgb

    def sample(self, *, state: Any = None,
                     env_ids: Any = None, force: bool = False,
                     names: Any = None) -> dict[str, SensorSample]:
        if state is not None and state is not self._state:
            self.begin_frame(state)
        selected = self._normalize_names(names) if names is not None else tuple(
            name for name in self._sensors
            if self._capture_plan is None or name in self._capture_plan or name in self._requests
        )
        pending = tuple(name for name in selected if force or name not in self._samples)
        partial = {}
        if self._use_camera_pool(pending):
            rows = select_env_ids(env_ids, self._env_nums)
            captured = self._capture_rows(pending, rows, force=force)
            partial = {name: self._read_data(name, publish=False) for name in captured if name not in self._samples}
            pending = tuple(name for name in pending if name not in captured)
        camera_groups, capture_groups = {}, {}
        now = 0. if self._state is None else float(self._state.simulation_time)
        for name in pending:
            sensor = self.get(name)
            native = self._natives[name]
            if isinstance(native, CameraSensor):
                mask = native.due(now, force=force)
                if mask.any():
                    camera_groups.setdefault(native.renderer, []).append((native, mask))
            if isinstance(sensor, CameraMix3DGS):
                capture_groups.setdefault(type(sensor).capture_batch, []).append(name)
        step = 0 if self._state is None else int(self._state.physics_step_count)
        if not force and self._prefetched_rgb is not None:
            from roboevolve.engine.renderer.backend import RenderResult
            for name in pending:
                if name not in self._stream_names:
                    continue
                camera = self.camera(name)
                mask = camera.due(now)
                if not mask.any():
                    continue
                cameras = camera_groups[camera.renderer]
                cameras[:] = [(c, m) for c, m in cameras if c is not camera]
                camera.prepare_capture(mask, self.world.engine.fabric.read())
                data = camera.data
                for channel, value in self._prefetched_rgb.result()[name].items():
                    data.output[channel].copy_(value.reshape_as(data.output[channel]))
                camera.finish_capture(RenderResult(data.output, data.info))
                camera.mark_captured(now, mask)
        for renderer, cameras in camera_groups.items():
            if not cameras:
                continue
            scene_frame = self.world.engine.fabric.read()
            requests = tuple(camera.prepare_capture(mask, scene_frame) for camera, mask in cameras)
            results = self.world.engine.capture(renderer, requests, physics_step_count=step)
            for (camera, mask), result in zip(cameras, results, strict=True):
                camera.finish_capture(result)
                camera.mark_captured(now, mask)
        for batch, names in capture_groups.items():
            data = batch([self.get(name) for name in names])
            for name, value in zip(names, data, strict=True):
                self._read_data(name, value)
        for name in pending:
            if name not in self._samples or force and not any(name in names for names in capture_groups.values()):
                self._read_data(name)
        for name in selected:
            self._requests.discard(name)
        return self._export_samples(selected, env_ids, partial=partial)

    def _use_camera_pool(self, names):
        return (bool(names) and self.world is not None and self._prefetched_rgb is None
                and any(getattr(self.world.cfg, "render", {}).get(k, 0) > 0
                        for k in ("env_batch_size", "resident_envs_per_worker")))

    def _capture_rows(self, names, rows, *, force=False):
        """Commit only requested rows. Never expose a partial frame through collect()."""
        from roboevolve.engine.renderer.backend import RenderResult

        groups = {}
        captured = set()
        for name in names:
            if not force and name in self._samples:
                captured.add(name)
                continue
            camera = self._natives[name]
            if (not isinstance(camera, CameraSensor) or name in self._wrappers
                    or camera.cfg.update_period or "rgb" not in camera.cfg.data_types):
                continue
            cached = self._camera_rows.get(name, set())
            missing = tuple(r for r in rows if force or r not in cached)
            if missing:
                groups.setdefault((id(camera.renderer), missing), []).append(name)
            else:
                captured.add(name)
        for (_, missing), group in groups.items():
            future = self.submit_rgb(group, all_channels=True, env_ids=missing)
            if future is None:
                continue
            result = future.result()
            now = 0. if self._state is None else float(self._state.simulation_time)
            for name in group:
                camera = self.camera(name)
                mask = torch.zeros_like(camera.due(now))
                mask[list(missing)] = True
                camera.prepare_capture(mask, self.world.engine.fabric.read())
                data = camera.data
                for key, values in result[name].items():
                    output = data.output[key]
                    indices = torch.as_tensor(missing, device=output.device, dtype=torch.long)
                    output.index_copy_(0, indices, values.to(output.device).reshape(len(missing), *output.shape[1:]))
                camera.finish_capture(RenderResult(data.output, data.info))
                camera.mark_captured(now, mask)
                saved = self._camera_rows.setdefault(name, set())
                saved.update(missing)
                if len(saved) == self._env_nums:
                    self._read_data(name)
                captured.add(name)
        return captured

    def prepare_observations(self, keys: tuple[str, ...]) -> None:
        self.prepare_observation_rows(keys, env_ids=None)

    def prepare_observation_rows(self, keys: tuple[str, ...], *, env_ids) -> None:
        """Capture only sensors explicitly requested by one Observation batch."""
        names = []
        for key in keys:
            _, variables = self._observations.match(key)
            name = variables["name"]
            if name in self._sensors and name not in names:
                names.append(name)
        if self._use_camera_pool(names) and env_ids is not None:
            rows = select_env_ids(env_ids, self._env_nums)
            captured = self._capture_rows(names, rows)
            names = [n for n in names if n not in captured]
        if names:
            self.sample(names=tuple(names))

    def begin_frame(self, state: Any = None) -> None:
        """Invalidate samples for a new scene state without rendering cameras."""
        self._check_open()
        self._state = state
        self.invalidate()

    def _normalize_names(self, names: Any) -> tuple[str, ...]:
        selected = (names,) if isinstance(names, str) else tuple(names)
        for name in selected:
            self.get(name)
        return selected

    def set_capture_plan(self, names: Any) -> None:
        self._capture_plan = None if names is None else self._normalize_names(names)

    def request(self, name: str) -> None:
        self.get(name)
        self._requests.add(name)

    def invalidate(self, names=None) -> None:
        self._prefetched_rgb = None
        if names is None:
            self._samples.clear()
            self._camera_rows.clear()
        else:
            for name in self._normalize_names(names):
                self._samples.pop(name, None)
                self._camera_rows.pop(name, None)

    @staticmethod
    def _lookup(payload: Any, field: str) -> Any:
        if field in ("", "data"):
            return payload
        if isinstance(payload, Mapping):
            if field in payload:
                return payload[field]
        output = getattr(payload, "output", None)
        if isinstance(output, Mapping) and field in output:
            return output[field]
        value = payload
        for part in field.split("/"):
            if isinstance(value, Mapping):
                value = value[part]
            else:
                value = getattr(value, part)
        return value

    def read_observation(self, key: str, *, env_ids: Any = None) -> Any:
        return self._observations.read(key, env_ids=env_ids)

    def _read_sensor(self, name, field, env_ids):
        self.get(name)
        if name not in self._samples:
            if self._use_camera_pool((name,)) and env_ids is not None:
                env_ids = select_env_ids(env_ids, self._env_nums)
                if name not in self._capture_rows((name,), env_ids):
                    self.sample(names=(name,))
            else:
                self.sample(names=(name,))
        payload = self._samples[name].payload if name in self._samples else self.camera(name).data
        value = self._lookup(payload, field)
        value = self._as_tensor(value)
        return self._select_tensor(value, env_ids)

    def _read_env_position(self, name, field, env_ids):
        value = self._read_sensor(name, field, env_ids)
        origins = self._select_tensor(as_tensor(self.world.scene.env_origins), env_ids).to(value)
        return value - origins.reshape(len(origins), *([1] * (value.ndim - 2)), 3)

    @staticmethod
    def _as_tensor(value: Any) -> torch.Tensor:
        value = tensor_data(value)
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            raise TypeError("Sensor observation fields must be Tensors with an environment dimension.")
        return value

    def _select_tensor(self, value: torch.Tensor, env_ids: Any) -> torch.Tensor:
        count = self._env_nums if self._env_nums is not None else value.shape[0]
        if value.shape[0] != count:
            raise ValueError(f"Sensor Tensor has {value.shape[0]} rows; expected {count} environments.")
        if env_ids is None:
            return value
        selected = select_env_ids(env_ids, count)
        if selected == tuple(range(count)):
            return value
        indices = torch.as_tensor(selected, dtype=torch.long, device=value.device)
        return value.index_select(0, indices)

    def _select_payload(self, payload: Any, env_ids: Any) -> Any:
        payload = tensor_data(payload)
        if isinstance(payload, torch.Tensor):
            return self._select_tensor(self._as_tensor(payload), env_ids)
        if isinstance(payload, Mapping):
            return {key: self._select_payload(value, env_ids) for key, value in payload.items()}
        if is_dataclass(payload) and not isinstance(payload, type):
            return replace(payload, **{
                field.name: self._select_payload(getattr(payload, field.name), env_ids)
                for field in fields(payload) if field.init
            })
        # Native data containers may contain non-observation metadata (camera
        # image dimensions, strings, etc.); keep it as native metadata.
        return payload

    def _export_samples(self, names: Any, env_ids: Any, *, partial=None) -> dict[str, SensorSample]:
        if env_ids is None:
            return {name: self._samples[name] for name in names}
        if self._env_nums is None:
            raise RuntimeError("Initialize SensorManager before selecting environments.")
        selected = select_env_ids(env_ids, self._env_nums)
        samples = self._samples | partial if partial else self._samples
        return {
            name: replace(samples[name],
                          payload=self._select_payload(samples[name].payload, selected),
                          env_ids=selected)
            for name in names
        }

    def reset(self, env_ids: Any = None) -> None:
        self._prefetched_rgb = None
        for native in self._natives.values():
            if isinstance(native, CameraSensor):
                native.invalidate(env_ids)
        self._samples.clear()
        self._camera_rows.clear()
        for wrapper in self._wrappers.values():
            wrapper.invalidate()
            reset_envs = getattr(wrapper, "reset_envs", None)
            if reset_envs is not None:
                reset_envs(env_ids)

    def update(self, dt: float = 0.0) -> None:
        """Advance the local sensor lifecycle after the Scene update."""
        self._check_open()
        pass

    def apply_interaction(self, interaction: Any) -> bool:
        return False

    def apply_mutations(self, mutations: Any) -> None:
        if tuple(mutations):
            raise NotImplementedError("Sensor topology mutations require a Scene rebuild/rebind transaction.")

    def collect(self, env_ids: Any = None) -> dict[str, Any]:
        return self._export_samples(tuple(self._samples), env_ids)

    def close(self) -> None:
        if self._closed:
            return
        if (resources := getattr(self.world, "layout_manager", None)) is not None:
            resources.forget_instance_binding("sensor")
        errors = []
        if self._rgb_executor is not None:
            self._rgb_executor.shutdown(wait=True)
            self._rgb_executor = None
        self._prefetched_rgb = None
        for wrapper in self._wrappers.values():
            try:
                wrapper.close()
            except Exception as exc:
                errors.append(exc)
        for renderer in self._renderers.values():
            try:
                renderer.close()
            except Exception as exc:
                errors.append(exc)
        self._renderers.clear()
        self._wrappers.clear()
        self._wrapper_configs.clear()
        self._samples.clear()
        self._sensors.clear()
        self._natives.clear()
        self._configs.clear()
        self._declarations.clear()
        self._initialized = False
        self.world = None
        self._closed = True
        if errors:
            raise ExceptionGroup("Sensor wrapper cleanup failed", errors)


__all__ = ["SensorManager"]
