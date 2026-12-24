"""Lazy cross-world observations, in-memory history and transport management."""
from __future__ import annotations

import torch
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Mapping, Iterable
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field, replace
from roboevolve.runtime.runtime.world_registry import WorldRegistry, WorldSelection
from roboevolve.observation.observation import Observation, ObservationAccessError, ObservationFrame, ObservationSource, PerceptionRouter, _copy
from roboevolve.observation.world import WorldObservationSource
from roboevolve.observation.utils.transport import ObservationEndpoint, ObservationRequest, ObservationResponse
from roboevolve.observation.utils.compression import CompressedTensor, TensorTransfer
from roboevolve.observation.utils.values import (concat_observations, is_packed_points, select_observation,
                                           move_observation, observation_device,
                                           validate_observation_batch)

if TYPE_CHECKING:
    from roboevolve.scene.scene import WorldFrame, WorldState

@dataclass
class ObservationManagerCfg:
    max_history: int = 1000
    target_device: str | None = None
    transfer: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("max_history",):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")


class ObservationManager(WorldRegistry):
    """Route field reads to the owning World, Actor, Robot or Sensor source.

    A local source registered under ``actor``, ``robot`` or ``sensor`` is only
    called when a matching field is read. Remote worlds use the same request
    contract through an ObservationEndpoint. The manager concatenates selected
    env rows into one flat batch at the API boundary.
    """
    def __init__(self, observations: Mapping[str, Observation] | None = None, *, cfg: ObservationManagerCfg | None = None,
                 max_history: int | None = None,
                 history_size: int | None = None,
                 runtime: Any | None = None, perception_manager: PerceptionRouter | None = None,
                 target_device: Any | None = None,
                 transfer: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        overrides = {name: value for name, value in dict(
            max_history=history_size if history_size is not None else max_history,
            target_device=target_device, transfer=transfer).items() if value is not None}
        if cfg is not None and overrides:
            raise TypeError("Pass ObservationManagerCfg or legacy configuration keywords, not both")
        self.cfg = cfg if cfg is not None else ObservationManagerCfg(**overrides)
        self.runtime = runtime
        self.observations = dict(observations or {})
        self.max_history = self.cfg.max_history
        self.perception_manager = perception_manager
        self._sources: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        self._endpoints: dict[str, ObservationEndpoint] = {}
        self._latest: dict[str, dict[str, Any]] = {}
        self._history: dict[str, deque[ObservationFrame]] = defaultdict(lambda: deque(maxlen=self.max_history))
        self._registration_finalized = False
        self.target_device = torch.device(self.cfg.target_device) if self.cfg.target_device is not None else None
        self.transfer = TensorTransfer(self.cfg.transfer)
        self._wire_transfers: dict[tuple, TensorTransfer] = {}

    def configure_transfer(self, config: Mapping[str, Any]) -> None:
        self.transfer = TensorTransfer(config)
        self.cfg.transfer = self.transfer.configuration()
        for latest in self._latest.values():
            latest.pop("device_values", None)

    def register_world(self, *, world_id: str, world: Any, components: Any, env_nums: int):
        result = super().register_world(world_id=world_id, world=world, components=components, env_nums=env_nums)
        self._latest[world_id] = {"state": None, "frame": None, "revision": -1, "estimated": {},
                                  "values": {}, "available_keys": None}
        self.register_source(world_id=world_id, prefix="world", source=WorldObservationSource(
            world_id, env_nums, lambda: self._state(world_id)))
        self._register_perception_world(world_id, env_nums)
        return result

    def register_remote_world(self, *, world_id: str, env_nums: int,
                              endpoint: ObservationEndpoint | None = None):
        result = super().register_remote_world(world_id=world_id, env_nums=env_nums)
        self._latest[world_id] = {"state": None, "frame": None, "revision": -1, "estimated": {},
                                  "values": {}, "available_keys": None}
        if endpoint is not None:
            self._endpoints[world_id] = endpoint
        self._register_perception_world(world_id, env_nums)
        return result

    def _register_perception_world(self, world_id: str, env_nums: int) -> None:
        if self.perception_manager is not None and world_id not in self.perception_manager.world_ids:
            self.perception_manager.register_remote_world(world_id=world_id, env_nums=env_nums)
            self.perception_manager.initialize_world(world_id=world_id, env_nums=env_nums)

    def initialize_world(self, *, world_id: str, env_nums: int) -> None:
        super().initialize_world(world_id=world_id, env_nums=env_nums)
        if self.perception_manager is not None:
            self.perception_manager.initialize_world(world_id=world_id, env_nums=env_nums)

    def initialize(self, *, world_id: str, env_nums: int, sim: Any, scene: Any) -> None:
        del sim, scene
        self.initialize_world(world_id=world_id, env_nums=env_nums)

    def finalize_registration(self) -> None:
        self._registration_finalized = True

    def register_source(self, *, world_id: str, prefix: str, source: ObservationSource, estimated: bool = False) -> None:
        self.get_world(world_id)
        self._sources[world_id][prefix.rstrip("/")] = {"source": source, "estimated": estimated,
                                                          "source_name": type(source).__name__}

    def bind_endpoint(self, *, world_id: str, endpoint: ObservationEndpoint) -> None:
        """Attach a transport endpoint to an already registered remote World."""
        self.get_world(world_id)
        self._endpoints[world_id] = endpoint

    def unregister_world(self, world_id: str):
        self._sources.pop(world_id, None)
        self._endpoints.pop(world_id, None)
        self._latest.pop(world_id, None)
        return super().unregister_world(world_id)

    def create_observation(self, *, world_ids: Iterable[str] | str | None = None,
                           allowed_keys: Iterable[str] | None = None, admin: bool = True) -> Observation:
        worlds = self._world_ids(world_ids)
        return Observation(manager=self, allowed_keys=allowed_keys, admin=admin, world_ids=worlds,
                           metadata={"world_ids": list(worlds), "layout": self.layout_metadata()})

    def register(self, name: str, observation: Observation) -> None:
        self.observations[name] = observation

    def unregister(self, name: str) -> Observation:
        return self.observations.pop(name)

    def get(self, name: str) -> Observation:
        return self.observations[name]

    def available_keys(self, *, world_ids: Any = None, allowed_keys: Iterable[str] | None = None) -> tuple[str, ...]:
        worlds = self._world_ids(world_ids)
        if allowed_keys is not None:
            return tuple(sorted(allowed_keys))
        keys: set[str] = set()
        for world_id in worlds:
            endpoint = self._endpoints.get(world_id)
            if endpoint is not None:
                cached_keys = self._latest[world_id].get("available_keys")
                if cached_keys is None:
                    cached_keys = tuple(endpoint.available_keys(world_id))
                    self._latest[world_id]["available_keys"] = cached_keys
                keys.update(cached_keys)
            for prefix, info in self._sources[world_id].items():
                source = info["source"]
                keys.update(f"{prefix}/{key}" if prefix else key for key in source.available_keys())
            frame = self._latest[world_id].get("frame")
            payload = self._payload(frame)
            def add_tensor_leaves(value: Any, path: str) -> None:
                if isinstance(value, torch.Tensor):
                    keys.add(path)
                    return
                if isinstance(value, Mapping):
                    for name, child in value.items():
                        add_tensor_leaves(child, f"{path}/{name}" if path else str(name))
            add_tensor_leaves(payload, "")
        return tuple(sorted(keys))

    def can_resolve(self, key: str, allowed_keys: Iterable[str] | None) -> bool:
        route = self.perception_manager.route_for(key) if self.perception_manager is not None else None
        return route is not None and (allowed_keys is None or set(route.input_keys).issubset(set(allowed_keys)))

    def read(self, key: str, world_ids: Any = None, env_ids: Any = None, *,
             observation: Observation | None = None, target_device: Any = None) -> Any:
        values = self._read_keys((key,), world_ids=world_ids, env_ids=env_ids,
                                 observation=observation, target_device=target_device)
        return values[key]

    def read_many(self, keys: Iterable[str], world_ids: Any = None, env_ids: Any = None, *,
                  observation: Observation | None = None, target_device: Any = None) -> dict[str, Any]:
        """Read several fields with one owner/transport dispatch batch."""
        names = tuple(dict.fromkeys(keys))
        return dict(self._read_keys(names, world_ids=world_ids, env_ids=env_ids,
                                    observation=observation, target_device=target_device))

    def submit_camera_shards(self, keys, *, world_ids=None, env_ids=None):
        """Submit a fresh capture on the owner thread of one local World."""
        selection = self._selection(world_ids, env_ids)
        if len(selection.world_ids) != 1 or selection.world_ids[0] in self._endpoints:
            raise ValueError("Camera shards require exactly one local World")
        (world_id, rows), = selection
        if not rows or not keys:
            raise ValueError("Camera shards require nonempty rows and fields")
        sensors = self.get_world(world_id).world.sensor_manager
        fields = {}
        for key in keys:
            parts = key.split("/")
            source = self._find_source(world_id, key)
            if (len(parts) != 3 or parts[0] != "sensor" or source is None or source[0] is not sensors
                    or source[1]["estimated"]):
                raise ValueError(f"Expected native sensor/<camera>/<channel>, got {key!r}")
            fields[key] = tuple(parts[1:])
        return sensors.submit_camera_shards(fields, env_ids=rows)

    def provenance(self, key: str, world_ids: Any = None, env_ids: Any = None) -> list[dict[str, Any]]:
        selection = self._selection(world_ids, env_ids)
        responses = self._dispatch_requests((key,), selection)
        result = []
        for world_id, selected in selection:
            response = responses[(world_id, key)]
            result.extend({"world_id": world_id, "env_id": env, "estimated": response.estimated,
                           **dict(response.provenance), "revision": response.revision}
                          for env in selected)
        return result

    def is_estimated(self, key: str, world_ids: Any = None, env_ids: Any = None) -> list[bool]:
        return [row["estimated"] for row in self.provenance(key, world_ids, env_ids)]

    def _read_keys(self, keys: tuple[str, ...], *, world_ids: Any = None, env_ids: Any = None,
                   observation: Observation | None = None, target_device: Any = None) -> dict[str, Any]:
        selection = self._selection(world_ids, env_ids, observation._world_ids if observation is not None else None)
        target = self.target_device if target_device is None else torch.device(target_device)
        if target is None:
            # Gather multiple local Worlds on the first selected CUDA device.
            # Keep source storage for CPU-only and unbound observations.
            for world_id in selection.world_ids:
                device = getattr(self.get_world(world_id).world, "device_id", None)
                if device is not None and torch.device(device).type == "cuda":
                    target = torch.device(device)
                    break
            if target is None:
                for world_id in selection.world_ids:
                    target = getattr(self._endpoints.get(world_id), "default_device", None)
                    if target is not None:
                        break
        responses = self._dispatch_requests(keys, selection, target_device=target)
        result: dict[str, Any] = {}
        for key in keys:
            chunks: list[Any] = []
            rows: list[dict[str, Any]] = []
            for world_id, selected in selection:
                response = responses[(world_id, key)]
                value = response.value
                if target is not None and observation_device(value) != target:
                    cache = self._latest[world_id].setdefault("device_values", {})
                    token = (key, selected, str(target), response.revision)
                    if token not in cache:
                        cache[token] = move_observation(value, target, self.transfer)
                    value = cache[token]
                chunks.append(value)
                rows.extend({"world_id": world_id, "env_id": env, "estimated": response.estimated,
                             **dict(response.provenance), "revision": response.revision}
                            for env in selected)
            if not chunks:
                raise ObservationAccessError(key)
            result[key] = concat_observations(chunks)
            if observation is not None:
                observation._metadata["last_read_rows"] = rows
        return result

    def _dispatch_requests(self, keys: tuple[str, ...], selection: WorldSelection,
                           target_device: Any = None) -> dict[tuple[str, str], ObservationResponse]:
        """Dispatch local reads and remote endpoint batches behind one barrier."""
        responses: dict[tuple[str, str], ObservationResponse] = {}
        local_worlds = [(world_id, env_ids) for world_id, env_ids in selection
                        if world_id not in self._endpoints]
        errors: dict[str, BaseException] = {}
        if local_worlds:
            local_selection = WorldSelection(tuple(item[0] for item in local_worlds),
                                             tuple(item[1] for item in local_worlds))
            if len(local_worlds) == 1:
                world_id, env_ids = local_worlds[0]
                try:
                    values = self._read_world_batch(world_id, keys, env_ids)
                except BaseException as exc:
                    errors[world_id] = exc
                else:
                    for key, response in values.items():
                        responses[(world_id, key)] = response
            else:
                local_batch = self.dispatch_worlds(
                    lambda *, world_id, env_ids: self._read_world_batch(world_id, keys, env_ids),
                    selection=local_selection,
                )
                errors.update(local_batch.errors)
                for world_id, values in local_batch.values.items():
                    for key, response in values.items():
                        responses[(world_id, key)] = response

        grouped: dict[int, tuple[ObservationEndpoint, list[ObservationRequest], set[str]]] = {}
        for world_id, selected in selection:
            endpoint = self._endpoints.get(world_id)
            if endpoint is None:
                continue
            entry = grouped.get(id(endpoint))
            if entry is None:
                entry = (endpoint, [], set())
                grouped[id(endpoint)] = entry
            _, requests, worlds = entry
            worlds.add(world_id)
            for key in keys:
                cached = self._latest[world_id].setdefault("values", {}).get((key, selected))
                if cached is not None:
                    responses[(world_id, key)] = self._response_from_cached(world_id, key, selected, cached)
                else:
                    revision = self._latest[world_id].get("revision")
                    requests.append(ObservationRequest(world_id, key, selected,
                        revision if revision is not None and revision >= 0 else None,
                        self.transfer.configuration() if self.transfer.config.codec != "none"
                        and not endpoint.is_local else None))

        def fetch(endpoint: ObservationEndpoint, requests: list[ObservationRequest]):
            return tuple(endpoint.read_observations(tuple(requests)))

        if grouped:
            with ThreadPoolExecutor(max_workers=len(grouped), thread_name_prefix="observation-endpoint") as executor:
                futures = {endpoint_id: executor.submit(fetch, endpoint, requests)
                           for endpoint_id, (endpoint, requests, _) in grouped.items() if requests}
                for endpoint_id, future in futures.items():
                    endpoint, requests, worlds = grouped[endpoint_id]
                    try:
                        seen: set[tuple[str, str]] = set()
                        for response in future.result():
                            normalized = self._normalize_response(response)
                            if isinstance(normalized.value, CompressedTensor):
                                normalized = replace(normalized, value=self.transfer.decode(normalized.value, target_device))
                            request_key = (normalized.world_id, normalized.key)
                            expected = next((item for item in requests
                                             if (item.world_id, item.key) == request_key), None)
                            if expected is None or normalized.env_ids != expected.env_ids:
                                raise ValueError("Observation endpoint returned an unknown or misaligned request.")
                            if expected.revision is not None and normalized.revision not in (None, expected.revision):
                                raise RuntimeError(
                                    f"Observation revision changed for world {expected.world_id!r}: "
                                    f"expected {expected.revision}, got {normalized.revision}."
                                )
                            try:
                                validate_observation_batch(normalized.value, len(expected.env_ids))
                            except (TypeError, ValueError) as exc:
                                raise TypeError(f"Observation endpoint returned a misaligned value for {request_key!r}.") from exc
                            self._latest[normalized.world_id]["revision"] = (
                                normalized.revision if normalized.revision is not None
                                else self._latest[normalized.world_id].get("revision", -1)
                            )
                            cached = (normalized.value, normalized.estimated, dict(normalized.provenance))
                            self._latest[normalized.world_id].setdefault("values", {})[(normalized.key, normalized.env_ids)] = cached
                            responses[request_key] = normalized
                            seen.add(request_key)
                        expected_keys = {(request.world_id, request.key) for request in requests}
                        missing = expected_keys - seen
                        if missing:
                            raise RuntimeError(f"Observation endpoint omitted responses for {sorted(missing)!r}.")
                    except BaseException as exc:
                        errors.update({world_id: exc for world_id in worlds})
        if errors:
            details = ", ".join(f"{world_id}: {error!r}" for world_id, error in errors.items())
            raise RuntimeError(f"World batch failed: {details}") from next(iter(errors.values()))
        return responses

    @staticmethod
    def _normalize_response(response: ObservationResponse) -> ObservationResponse:
        if not isinstance(response, ObservationResponse):
            raise TypeError("Observation endpoint must return ObservationResponse values.")
        return response

    def _response_from_cached(self, world_id: str, key: str, env_ids: tuple[int, ...], cached: tuple[Any, ...]) -> ObservationResponse:
        value, estimated, provenance = cached
        revision = self._latest[world_id].get("revision")
        return ObservationResponse(
            world_id, key, env_ids, value, estimated, provenance,
            revision if revision is not None and revision >= 0 else None,
        )

    def _prepare_world_keys(self, world_id: str, keys: tuple[str, ...], env_ids) -> None:
        """Let owner-local sources coalesce explicitly requested observations."""
        self._refresh_revision(world_id)
        groups = {}
        for key in keys:
            found = self._find_source(world_id, key)
            if found is None:
                continue
            source, info = found
            prefix = info.get('prefix', '')
            local = key[len(prefix)+1:] if prefix and key.startswith(prefix+'/') else key
            groups.setdefault(id(source), (source, []))[1].append(local)
        for source, names in groups.values():
            prepare_rows = getattr(type(source), "prepare_observation_rows", None)
            if prepare_rows is not None:
                source.prepare_observation_rows(tuple(names), env_ids=env_ids)
            else:
                source.prepare_observations(tuple(names))

    def _read_world_batch(self, world_id: str, keys: tuple[str, ...], env_ids: tuple[int, ...]) -> dict[str, ObservationResponse]:
        self._prepare_world_keys(world_id, keys, env_ids)
        revision = self._transport_revision(world_id)
        result: dict[str, ObservationResponse] = {}
        for key in keys:
            value, estimated, provenance = self._read_world(world_id, key, env_ids)
            result[key] = ObservationResponse(
                world_id, key, env_ids, value, estimated, provenance,
                revision if revision is not None and revision >= 0 else None,
            )
        return result

    def read_world_batch(self, requests: Iterable[ObservationRequest]) -> tuple[ObservationResponse, ...]:
        """Serve owner-local requests for a Runtime transport endpoint."""
        requests = tuple(requests)
        by_world = {}
        for request in requests:
            self.get_world(request.world_id)
            self._refresh_revision(request.world_id)
            if request.revision is not None and self._transport_revision(request.world_id) != request.revision:
                raise RuntimeError(f"Observation revision changed for world {request.world_id!r}")
            by_world.setdefault((request.world_id, tuple(request.env_ids)), []).append(request.key)
        for (world_id, env_ids), keys in by_world.items():
            self._prepare_world_keys(world_id, tuple(keys), env_ids)
        responses: list[ObservationResponse] = []
        for request in requests:
            self.get_world(request.world_id)
            value, estimated, provenance = self._read_world(request.world_id, request.key, request.env_ids)
            revision = self._transport_revision(request.world_id)
            if request.revision is not None and revision != request.revision:
                raise RuntimeError(
                    f"Observation revision changed for world {request.world_id!r}: "
                    f"expected {request.revision}, got {revision}."
                )
            if request.transfer is not None:
                token = tuple(sorted(request.transfer.items()))
                if token not in self._wire_transfers:
                    self._wire_transfers[token] = TensorTransfer(request.transfer)
                if not is_packed_points(value):
                    value = self._wire_transfers[token].encode(value)
            responses.append(ObservationResponse(
                request.world_id, request.key, request.env_ids, value, estimated, provenance,
                revision if revision is not None and revision >= 0 else None,
            ))
        return tuple(responses)

    def _transport_revision(self, world_id: str) -> int | None:
        """Return the synchronized control-frame revision used on the wire."""
        state = self._state(world_id)
        if state is not None:
            return state.physics_step_count
        revision = self._latest[world_id]["revision"]
        return revision if revision >= 0 else None

    def _read_world(self, world_id: str, key: str, env_ids: tuple[int, ...]):
        self._refresh_revision(world_id)
        cache_key = (key, env_ids)
        cached = self._latest[world_id].setdefault("values", {}).get(cache_key)
        if cached is not None:
            return cached

        found = self._find_source(world_id, key)
        if found is not None:
            source, info = found
            prefix = info.get("prefix", "")
            local_key = key[len(prefix) + 1:] if prefix else key
            try:
                value = source.read_observation(local_key, env_ids=env_ids)
            except (KeyError, ObservationAccessError):
                pass
            else:
                result = (value, info["estimated"], {"source": info["source_name"]})
                self._latest[world_id]["values"][cache_key] = result
                return result

        route = self.perception_manager.route_for(key) if self.perception_manager is not None else None
        if route is not None:
            view = self.create_observation(world_ids=(world_id,), allowed_keys=route.input_keys, admin=False).view(route.input_keys)
            value = self.perception_manager.request(
                view,
                key,
                world_id=world_id,
                env_ids=env_ids,
                frame=self._latest[world_id].get("frame"),
            )
            result = (value, True, {"estimator": getattr(route.tool_ref, "__name__", repr(route.tool_ref))})
            self._latest[world_id]["values"][cache_key] = result
            return result
        raise ObservationAccessError(f"No source provides {key!r} for world {world_id!r}")

    def invalidate_fields(self, world_id: str, keys: Iterable[str]) -> None:
        """Invalidate owner-local display fields without changing physical/layout revision.

        Call on the world owner thread after a sensor-only pose update. Remote
        endpoint caches require their own transport revision and are not supported.
        """
        self.get_world(world_id)
        if world_id in self._endpoints:
            raise ValueError("Field invalidation requires an owner-local world")
        selected = frozenset(keys)
        latest = self._latest[world_id]
        for name in ('values', 'device_values'):
            cache = latest.get(name, {})
            for token in tuple(cache):
                if token[0] in selected:
                    del cache[token]

    def _refresh_revision(self, world_id: str) -> None:
        latest = self._latest[world_id]
        state = latest["state"]
        world = self.get_world(world_id).world
        revision = world.revision if world is not None else (state.physics_step_count if state is not None else None)
        if revision is not None and revision != latest["revision"]:
            # The wire revision and the world/ fields must describe the same frame.
            latest["state"] = getattr(world, "state", state)
            latest["revision"] = revision
            latest["values"] = {}
            latest.pop("device_values", None)

    def _find_source(self, world_id: str, key: str):
        for prefix in sorted(self._sources[world_id], key=len, reverse=True):
            if not prefix or key == prefix or key.startswith(prefix + "/"):
                info = self._sources[world_id][prefix]
                return info["source"], {**info, "prefix": prefix}
        frame = self._latest[world_id].get("frame")
        if frame is not None:
            return self._PayloadSource(self._payload(frame)), {"estimated": False, "source_name": "_PayloadSource"}
        return None

    @staticmethod
    def _payload(frame: WorldFrame | ObservationFrame | Mapping[str, Any] | None) -> Mapping[str, Any]:
        if frame is None:
            return {}
        if isinstance(frame, Mapping):
            return frame
        if isinstance(frame, ObservationFrame):
            return frame.data
        # BaseScene publishes WorldFrame, whose three payload slots are fixed.
        return {"actor": frame.actor, "robot": frame.robot, "sensor": frame.sensor}

    @staticmethod
    def _lookup(mapping: Mapping[str, Any], key: str) -> Any:
        if key in mapping:
            return mapping[key]
        value: Any = mapping
        for part in key.split("/"):
            if not isinstance(value, Mapping) or part not in value:
                raise KeyError(key)
            value = value[part]
        return value

    def update_world(self, *, world_id: str, state: WorldState | None,
                     frame: WorldFrame | ObservationFrame | Mapping[str, Any] | None = None) -> Observation:
        self.get_world(world_id)
        old = self._latest[world_id]
        if frame is None or isinstance(frame, (Mapping, ObservationFrame)):
            revision = state.physics_step_count if state is not None else -1
        else:
            revision = frame.revision
        self._latest[world_id] = {"state": state, "frame": frame,
                                  "revision": revision,
                                  "estimated": old.get("estimated", {}), "values": {},
                                  "available_keys": old.get("available_keys")}
        return self.create_observation(world_ids=(world_id,))

    def render_world(self, *, world_id: str, state: WorldState,
                     frame: WorldFrame | None = None) -> Observation:
        """Publish a frame rendered by BaseScene; sensor fields stay lazy."""
        return self.update_world(world_id=world_id, state=state, frame=frame)

    def revision(self, world_id: str) -> int:
        """Return the last published revision for one registered World."""
        self.get_world(world_id)
        return int(self._latest[world_id].get("revision", -1))

    def restricted_observation(self, *, world_id: str, consumer: Any, observation: Observation) -> Observation:
        # ``None`` means no task-specific allowlist has been configured yet.
        # Converting it to an empty tuple would make every Check field
        # inaccessible, including the normal default path.
        allowed = observation._allowed_keys
        state = self._state(world_id)
        return Observation(manager=self, allowed_keys=allowed, admin=False, world_ids=(world_id,),
                           metadata={**(state.metadata if state is not None else {}),
                                     **observation.metadata, "consumer": consumer,
                                     "layout": self.layout_metadata()})

    def snapshot_observation(self, observation: Observation, *, copy_values: bool = True) -> ObservationFrame:
        values = observation.read()
        if copy_values:
            values = {key: _copy(value) for key, value in values.items()}
        states = [self._state(item) for item in self._world_ids(observation._world_ids)]
        meta = dict(observation.metadata)
        meta["worlds"] = [self._state_meta(state) for state in states]
        return ObservationFrame(values, None, max((s.physics_step_count if s is not None else 0 for s in states), default=0),
                                max((float(s.simulation_time) if s is not None else 0.0 for s in states), default=0.0), metadata=meta)

    def record(self, name: str, frame: ObservationFrame | None = None, *, copy_values: bool = True) -> ObservationFrame:
        frame = frame or self.get(name).snapshot(copy_values=copy_values)
        self._history[name].append(frame)
        return frame

    def history(self, name: str | None = None, *, limit: int | None = None) -> Any:
        if name is None:
            return {key: list(value)[-limit:] if limit else list(value) for key, value in self._history.items()}
        values = list(self._history[name])
        return values[-limit:] if limit else values

    def query(self, name: str, *, start: int | float | None = None, end: int | float | None = None,
              physics_step_id: int | None = None, limit: int | None = None) -> list[ObservationFrame]:
        values = [frame for frame in self.history(name) if (physics_step_id is None or frame.physics_step_id == physics_step_id)
                  and (start is None or frame.physics_step_id >= start) and (end is None or frame.physics_step_id <= end)]
        return values[-limit:] if limit else values

    def clear_history(self, name: str | None = None) -> None:
        self._history.clear() if name is None else self._history.pop(name, None)

    def close(self) -> None:
        self.clear_history()

    def reset_world(self, *, world_id: str, env_ids: Any = None) -> None:
        self.get_world(world_id)
        self._latest[world_id]["reset_env_ids"] = env_ids

    def export_world(self, *, world_id: str, state: Any, revision: int) -> Any:
        del state, revision
        return self.create_observation(world_ids=(world_id,)).snapshot(copy_values=True)

    def layout_metadata(self) -> dict[str, Any]:
        offset, worlds = 0, []
        for world_id in self.world_ids:
            count = self.get_world(world_id).env_nums
            worlds.append({"world_id": world_id, "env_nums": count, "offset": offset})
            offset += count
        return {"schema_version": 1, "worlds": worlds, "batch_order": "world_registration_order_then_env_id"}

    def frame_metadata(self, *, world_ids: Any = None, env_ids: Any = None) -> dict[str, Any]:
        """Address every saved row explicitly, including subset/reordered selections."""
        selection = self.select(world_ids, env_ids)
        rows = []
        for world, envs in selection:
            state = self._state(world)
            episodes = state.metadata.get("episode_ids") if state is not None else None
            rows.extend({"world_id": world, "env_id": env,
                         "episode_id": 0 if episodes is None else episodes[env]} for env in envs)
        return {"rows": rows,
                "worlds": [{**self._state_meta(self._state(world)), "revision": self.revision(world)}
                           for world in selection.world_ids]}

    def _state(self, world_id: str) -> WorldState | None:
        state = self._latest[world_id].get("state")
        if state is not None:
            return state
        world = self.get_world(world_id).world
        return world.state if world is not None else None

    def _world_ids(self, value: Any) -> tuple[str, ...]:
        return self._selection(value).world_ids

    def _selection(self, world_ids: Any = None, env_ids: Any = None, fallback: Any = None) -> WorldSelection:
        target = fallback if world_ids is None else world_ids
        return self.select(target, env_ids)

    @staticmethod
    def _select(value: torch.Tensor, env_ids: tuple[int, ...]) -> torch.Tensor:
        return select_observation(value, env_ids)

    @staticmethod
    def _concat(values: list[Any]) -> Any:
        return concat_observations(values)

    @staticmethod
    def _state_meta(state: WorldState | None) -> dict[str, Any]:
        if state is None:
            return {"world_id": None, "physics_step_count": 0, "simulation_time": 0.0, "metadata": {}}
        return {"world_id": state.world_id, "physics_step_count": state.physics_step_count,
                "simulation_time": state.simulation_time, "metadata": deepcopy(state.metadata)}

    class _PayloadSource:
        def __init__(self, payload: Mapping[str, Any]):
            self.payload = payload

        def available_keys(self) -> tuple[str, ...]:
            return tuple(self.payload)

        def prepare_observations(self, keys: tuple[str, ...]) -> None:
            pass

        def read_observation(self, key: str, *, env_ids: tuple[int, ...] | None = None) -> torch.Tensor:
            value = ObservationManager._lookup(self.payload, key)
            return value if env_ids is None else ObservationManager._select(value, env_ids)


__all__ = ["ObservationManager"]
