"""Cross-world registry and batch dispatcher for :mod:`plugin.check`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from threading import RLock
from typing import Any

from roboevolve.runtime.runtime.runtime_manager import WorldBatchResult, WorldRegistry, WorldSelection
from roboevolve.plugin import BaseTool, ToolSpec
from plugin.check.check import Check, CheckNode, CheckResult


class CheckManager(WorldRegistry, BaseTool):
    """Manage shared check graphs while keeping state isolated per world/env."""

    def __init__(self) -> None:
        WorldRegistry.__init__(self)
        BaseTool.__init__(self, ToolSpec("check.step", "Advance checks once per observation revision."))
        self.perception_manager: Any = None
        self.checks: dict[str, Check] = {}
        self._checks = self.checks
        self._bindings: dict[str, set[str]] = {}
        self._definitions: dict[str, Check] = {}
        self._revisions: dict[tuple[str, str, int, bool], int] = {}
        self._lock = RLock()
        self._closed = False

    @classmethod
    def load(cls, plugins):
        """Load one owned backend through the normal plugin lifecycle."""
        plugins.load_modules("check")
        backend = plugins.get("check.step")
        if not isinstance(backend, cls):
            raise TypeError("check.step must be backed by CheckManager")
        return backend

    def bind(self, check: Check, *, world_id: str, env_nums: int) -> None:
        """Keep task graphs as definitions; own their live cursors here."""
        with self._lock:
            self._require_open()
            if not isinstance(check, Check):
                raise TypeError("check must be a Check definition")
            if check.name in self.checks and self._definitions.get(check.name) is not check:
                raise ValueError(f"A different Check definition is already registered: {check.name!r}")
            if world_id not in self.world_ids:
                self.register_world(world_id=world_id, env_nums=env_nums)
            elif self.get_world(world_id).env_nums != env_nums:
                raise ValueError("Check world environment count cannot change")
            if check.name not in self.checks:
                instance = copy(check)
                instance._process_nodes = dict(check.process_nodes)
                instance._world_states = {}
                instance._world_env_nums = {}
                instance._world_step_scores = {}
                instance._world_final_scores = {}
                instance._step_failures = {}
                instance._success_predecessors = {}
                self.register(check.name, instance)
                self._definitions[check.name] = check
            self._bindings.setdefault(world_id, set()).add(check.name)

    def _require_open(self):
        if self._closed:
            raise RuntimeError("CheckManager is closed")

    def __call__(self, observation, args):
        return self.invoke_method("step", observation, args)

    def invoke_method(self, method, observation, args):
        unknown = set(args) - {"world_id", "env_ids", "name"}
        if unknown:
            raise TypeError(f"Unknown check arguments: {unknown}")
        world_id = args.get("world_id", getattr(observation, "metadata", {}).get("world_id"))
        if not isinstance(world_id, str):
            raise ValueError("Check tools require a world_id")
        if method == "reset":
            if "name" in args:
                raise TypeError("check.reset resets all checks for the selected environments")
            return self.reset_world(world_id=world_id, env_ids=args.get("env_ids"))
        if method in ("step", "finish_step"):
            advance = self.step if method == "step" else self.finish_step
            return advance(observation, world_id=world_id, env_ids=args.get("env_ids"), name=args.get("name"))
        if method == "result":
            if "name" not in args:
                raise ValueError("check.result requires a check name")
            return self.result(args["name"], world_id=world_id, env_ids=args.get("env_ids"))
        if method == "states":
            with self._lock:
                self._require_open()
                name = args.get("name")
                names = self._bindings.get(world_id, self.checks)
                if name is not None and name not in names:
                    raise KeyError(name)
                states = self.states(name, world_ids=(world_id,),
                                     env_ids=args.get("env_ids")).raise_if_failed().values[world_id]
                return states if name is not None else {key: value for key, value in states.items() if key in names}
        raise ValueError(f"Unknown check operation: {method}")

    def step(self, observation, *, world_id: str, env_ids=None, name=None) -> dict[str, CheckResult]:
        """Advance the process graph and step component only."""
        return self._advance(observation, world_id, env_ids, name, final=False)

    def finish_step(self, observation, *, world_id: str, env_ids=None, name=None) -> dict[str, CheckResult]:
        """Evaluate final scores without executing routers or step checks."""
        return self._advance(observation, world_id, env_ids, name, final=True)

    def _advance(self, observation, world_id, env_ids, name, *, final):
        with self._lock:
            self._require_open()
            selected = self.select((world_id,), {world_id: env_ids}).for_world(world_id)
            metadata = observation.metadata
            if metadata.get("world_id") != world_id:
                raise ValueError("Check world differs from its observation")
            revision = metadata.get("revision")
            if type(revision) is not int or revision < 0:
                raise ValueError("check.step requires a nonnegative observation revision")
            names = (name,) if name is not None else tuple(
                key for key in self.checks if key in self._bindings.get(world_id, self.checks))
            for key in names:
                if key not in self.checks or key not in self._bindings.get(world_id, self.checks):
                    raise KeyError(key)
                if any(revision < self._revisions.get((world_id, key, env, phase), -1)
                       for env in selected for phase in (False, True)):
                    raise ValueError("Cannot advance checks from a stale observation")
            for key in names:
                pending = tuple(env for env in selected
                                if self._revisions.get((world_id, key, env, final)) != revision)
                if pending:
                    if final:
                        self.checks[key].finish_step(observation, world_id=world_id, env_ids=pending)
                    else:
                        self.checks[key]._evaluate_world(world_id, pending, observation)
                    for env in pending:
                        self._revisions[world_id, key, env, final] = revision
            return {key: self.result(key, world_id=world_id, env_ids=selected) for key in names}

    def result(self, name: str, *, world_id: str, env_ids=None) -> CheckResult:
        """Read owned state without executing any transition router."""
        with self._lock:
            self._require_open()
            selected = self.select((world_id,), {world_id: env_ids}).for_world(world_id)
            if name not in self.checks or name not in self._bindings.get(world_id, self.checks):
                raise KeyError(name)
            if any((world_id, name, env, False) not in self._revisions
                   and (world_id, name, env, True) not in self._revisions for env in selected):
                raise ValueError(f"Check {name!r} has not been stepped for all selected environments")
            return self.checks[name]._evaluate_world(world_id, selected)

    def names(self) -> tuple[str, ...]:
        return tuple(self.checks)

    def __contains__(self, name: str) -> bool:
        return name in self.checks

    def __getitem__(self, name: str) -> Check:
        return self.get(name)

    def register(self, name: str, check: Check) -> Check:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Check name must be a non-empty string.")
        if name in self.checks:
            raise ValueError(f"Check {name!r} is already registered.")
        if not isinstance(check, Check):
            raise TypeError("check must be a Check instance.")
        if any(existing is check for existing in self.checks.values()):
            raise ValueError("The same Check instance cannot be registered twice.")
        check.validate()
        bound: list[str] = []
        try:
            for world_id, registration in self._worlds.items():
                check.bind_world(world_id, registration.env_nums)
                bound.append(world_id)
        except BaseException:
            for world_id in bound:
                check.unbind_world(world_id)
            raise
        self.checks[name] = check
        return check

    def create(
        self,
        name: str,
        process_nodes: Mapping[str, CheckNode] | Sequence[CheckNode] | None = None,
        *,
        initial_state: str | None = None,
        batch_size: int = 1,
        **kwargs: Any,
    ) -> Check:
        check = Check(process_nodes, initial_state=initial_state, batch_size=batch_size, name=name, **kwargs)
        return self.register(name, check)

    def get(self, name: str) -> Check:
        return self.checks[name]

    def remove(self, name: str) -> Check:
        with self._lock:
            check = self.checks.pop(name)
            for world_id in self.world_ids:
                check.unbind_world(world_id)
            self._definitions.pop(name, None)
            for names in self._bindings.values():
                names.discard(name)
            self._revisions = {key: value for key, value in self._revisions.items() if key[1] != name}
            return check

    def _selected_checks(self, names: Sequence[str] | None) -> dict[str, Check]:
        if names is None:
            return dict(self.checks)
        selected: dict[str, Check] = {}
        for name in names:
            if name not in self.checks:
                raise KeyError(name)
            selected[name] = self.checks[name]
        return selected

    @staticmethod
    def _world_observation(observation: Any, world_id: str, multiple: bool) -> Any:
        if multiple and isinstance(observation, Mapping) and world_id in observation:
            return observation[world_id]
        return observation

    def evaluate(
        self,
        observation: Any = None,
        names: Sequence[str] | None = None,
        *,
        world_ids: str | Sequence[str] | WorldSelection | None = None,
        env_ids: Any = None,
        hyperparameters: Mapping[str, Any] | None = None,
    ) -> dict[str, CheckResult] | WorldBatchResult:
        selected = self._selected_checks(names)
        if not self.world_ids and world_ids is None:
            return {name: check.evaluate(observation, hyperparameters=hyperparameters) for name, check in selected.items()}
        selection = self.select(world_ids, env_ids)
        return self.dispatch_worlds(
            lambda *, world_id, env_ids: self._evaluate_one_world(
                world_id, self._world_observation(observation, world_id, len(selection.world_ids) > 1),
                env_ids, selected, hyperparameters,
            ),
            selection=selection,
        )

    def _evaluate_one_world(
        self,
        world_id: str,
        observation: Any,
        env_ids: tuple[int, ...],
        checks: Mapping[str, Check],
        hyperparameters: Mapping[str, Any] | None,
    ) -> dict[str, CheckResult]:
        return {
            name: check._evaluate_world(world_id, env_ids, observation, hyperparameters=hyperparameters)
            for name, check in checks.items()
        }

    def transition(
        self,
        observation: Any,
        names: Sequence[str] | None = None,
        *,
        world_ids: str | Sequence[str] | WorldSelection | None = None,
        env_ids: Any = None,
        hyperparameters: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | WorldBatchResult:
        selected = self._selected_checks(names)
        if not self.world_ids and world_ids is None:
            return {
                name: check.transition(observation, hyperparameters=hyperparameters)
                for name, check in selected.items()
            }
        selection = self.select(world_ids, env_ids)
        return self.dispatch_worlds(
            lambda *, world_id, env_ids: {
                name: check._transition_world(
                    world_id, env_ids,
                    self._world_observation(observation, world_id, len(selection.world_ids) > 1),
                    hyperparameters,
                )
                for name, check in selected.items()
            },
            selection=selection,
        )

    def states(
        self,
        name: str | None = None,
        *,
        world_ids: str | Sequence[str] | WorldSelection | None = None,
        env_ids: Any = None,
    ) -> Any:
        names = None if name is None else (name,)
        selected = self._selected_checks(names)
        if not self.world_ids and world_ids is None:
            if name is not None:
                return selected[name].states()
            return {key: check.states() for key, check in selected.items()}
        selection = self.select(world_ids, env_ids)
        if name is not None:
            check = selected[name]
            return self.dispatch_worlds(
                lambda *, world_id, env_ids: check.states(world_id=world_id, env_ids=env_ids),
                selection=selection,
            )
        return self.dispatch_worlds(
            lambda *, world_id, env_ids: {
                key: check.states(world_id=world_id, env_ids=env_ids)
                for key, check in selected.items()
            },
            selection=selection,
        )

    def reset(self, env_ids: Any = None, *, world_ids: str | Sequence[str] | WorldSelection | None = None) -> Any:
        if not self.world_ids and world_ids is None:
            for check in self.checks.values():
                check.reset(env_ids)
            return None
        selection = self.select(world_ids, env_ids)
        return self.dispatch_worlds(
            lambda *, world_id, env_ids: self.reset_world(world_id=world_id, env_ids=env_ids),
            selection=selection,
        )

    def set_perception_manager(self, perception_manager: Any) -> None:
        self.perception_manager = perception_manager

    def request_perception(
        self,
        observation_view: Any,
        output_key: str,
        *,
        world_id: str,
        env_ids: Any = None,
        frame: Any = None,
    ) -> Any:
        if self.perception_manager is None:
            raise RuntimeError("CheckManager has no PerceptionManager.")
        return self.perception_manager.request(
            observation_view, output_key, world_id=world_id, env_ids=env_ids, frame=frame
        )

    def register_world(self, *, world_id: str, world: Any = None, components: Any = None, env_nums: int):
        # The native handles are deliberately discarded at this cross-world boundary.
        del world, components
        # WorldRegistry.register_remote_world delegates through ``self``;
        # call its primitive registration method to avoid re-entering this
        # override.
        registration = super().register_world(
            world_id=world_id, world=None, components=None, env_nums=env_nums
        )
        bound: list[Check] = []
        try:
            for check in self.checks.values():
                check.bind_world(world_id, env_nums)
                bound.append(check)
        except BaseException:
            for check in bound:
                check.unbind_world(world_id)
            super().unregister_world(world_id)
            raise
        return registration

    def unregister_world(self, world_id: str):
        for check in self.checks.values():
            check.unbind_world(world_id)
        self._bindings.pop(world_id, None)
        self._revisions = {key: value for key, value in self._revisions.items() if key[0] != world_id}
        return super().unregister_world(world_id)

    def reset_world(self, *, world_id: str, env_ids: Any = None) -> None:
        with self._lock:
            self._require_open()
            selected = self.select((world_id,), {world_id: env_ids}).for_world(world_id)
            for name, check in self.checks.items():
                check.reset(selected, world_id=world_id)
                for env in selected:
                    for phase in (False, True):
                        self._revisions.pop((world_id, name, env, phase), None)

    def initialize_world(self, *, world_id: str, env_nums: int) -> None:
        super().initialize_world(world_id=world_id, env_nums=env_nums)

    def initialize(self, *, world_id: str, env_nums: int, sim: Any, scene: Any) -> None:
        del sim, scene
        self.initialize_world(world_id=world_id, env_nums=env_nums)

    def update_world(self, *, world_id: str, observation: Any, state: Any = None, env_ids: Any = None) -> dict[str, CheckResult]:
        del state
        selection = self.select((world_id,), {world_id: env_ids})
        selected = selection.for_world(world_id)
        return {
            name: check._evaluate_world(world_id, selected, observation)
            for name, check in self.checks.items()
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for world_id in tuple(self.world_ids):
                self.unregister_world(world_id)
            self.checks.clear()
            self._bindings.clear()
            self._definitions.clear()
            self._revisions.clear()
            self.perception_manager = None


__all__ = ["CheckManager"]
