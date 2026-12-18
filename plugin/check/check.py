"""Batched, observation-driven task state machines."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
import inspect
from numbers import Real
import re
from typing import Any, Callable
import warnings

import torch

from roboevolve.utils.indexing import select_env_ids

FINISH = "finish"
BREAK = "break"
_DEFAULT_WORLD = "__default__"


@dataclass(frozen=True)
class CheckResult:
    task_state: Any
    success: Any
    failure: Any
    terminated: Any
    progress: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)


class TransitionRouter:
    """A callable router, or ordered edge predicates."""

    def __init__(
        self,
        routes: Callable[..., Any] | Mapping[Any, Callable[..., Any]],
        output_enum: type[Enum] | None = None,
        outputs: type[Enum] | None = None,
        output_type: type[Enum] | None = None,
    ) -> None:
        if output_enum is not None and outputs is not None and output_enum is not outputs:
            raise TypeError("Pass output_enum or outputs, not both.")
        if not callable(routes) and not isinstance(routes, Mapping):
            raise TypeError("routes must be callable or a mapping of outputs to callables.")
        if isinstance(routes, Mapping) and any(not callable(fn) for fn in routes.values()):
            raise TypeError("Every transition route must be callable.")
        self.routes = routes
        if output_type is not None and (output_enum is not None or outputs is not None):
            raise TypeError("Pass output_enum/outputs or output_type, not both.")
        self.output_enum = output_enum or outputs or output_type
        self.outputs = self.output_enum

    def __call__(self, observation: Any, **hyperparameters: Any) -> Any:
        if callable(self.routes):
            return _invoke(self.routes, observation, hyperparameters)
        result: list[Any] | None = None
        pending: list[bool] | None = None
        for output, predicate in self.routes.items():
            value = _invoke(predicate, observation, hyperparameters)
            mask = _mask_values(value)
            if mask is None:
                if _truthy(value):
                    return output
                continue
            if result is None:
                result = [None] * len(mask)
                pending = [True] * len(mask)
            if len(mask) != len(result):
                raise ValueError("Edge predicates in one router returned different batch sizes.")
            for index, matches in enumerate(mask):
                if pending[index] and matches:
                    result[index] = output
                    pending[index] = False
        return result


@dataclass(frozen=True)
class CheckNode:
    """A node with score/description metadata and an outgoing router."""

    # These first fields retain the original stub's positional API.
    name: str
    targets: tuple[str, ...] = ()
    transition: Callable[[Any], Any] | None = None
    success: bool = False
    failure: bool = False
    progress: float = 0.0
    score: float | None = None
    description: str = ""
    router: Callable[..., Any] | TransitionRouter | None = None
    output_enum: type[Enum] | None = None
    output_type: type[Enum] | None = None
    transitions: Mapping[Any, Callable[..., Any]] = field(default_factory=dict)
    state_description: str | None = None
    output_targets: Mapping[Any, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A check node name must be a non-empty string.")
        if self.name != self.name.strip():
            raise ValueError("A check node name must not have surrounding whitespace.")
        targets = tuple(self.targets)
        if self.output_type is not None:
            if self.output_enum is not None and self.output_enum is not self.output_type:
                raise TypeError("output_enum and output_type disagree.")
            object.__setattr__(self, "output_enum", self.output_type)
        if any(not isinstance(target, str) or not target for target in targets):
            raise ValueError("Node targets must be non-empty strings.")
        if len(set(targets)) != len(targets):
            raise ValueError(f"Node {self.name!r} declares duplicate targets.")
        description = self.description
        if self.state_description is not None:
            if description and description != self.state_description:
                raise ValueError("description and state_description disagree.")
            description = self.state_description
        if not isinstance(description, str):
            raise TypeError("Node description must be a string.")
        if not self.targets:
            inferred: list[str] = []
            inferred.extend(self.output_targets.values())
            outputs = self.output_enum
            if inferred:
                pass
            elif outputs is not None and isinstance(outputs, type) and issubclass(outputs, Enum):
                inferred.extend(member.value if isinstance(member.value, str) else member.name for member in outputs)
            elif self.transitions:
                inferred.extend(key.value if isinstance(key, Enum) and isinstance(key.value, str) else (key.name if isinstance(key, Enum) else str(key)) for key in self.transitions)
            targets = tuple(dict.fromkeys(inferred))
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "transitions", dict(self.transitions))
        object.__setattr__(self, "output_targets", dict(self.output_targets))
        router = self.router if self.router is not None else self.transition
        if not targets and isinstance(router, TransitionRouter) and router.output_enum is not None:
            targets = tuple(
                member.value if isinstance(member.value, str) else member.name
                for member in router.output_enum
            )
            object.__setattr__(self, "targets", targets)
        elif not targets and isinstance(router, TransitionRouter) and isinstance(router.routes, Mapping):
            targets = tuple(
                key.value if isinstance(key, Enum) and isinstance(key.value, str)
                else key.name if isinstance(key, Enum) else str(key)
                for key in router.routes
            )
            object.__setattr__(self, "targets", tuple(dict.fromkeys(targets)))
        if self.transitions:
            if router is not None:
                raise ValueError("Use router/transition or transitions, not both.")
            router = TransitionRouter(self.transitions, output_enum=self.output_enum)
        object.__setattr__(self, "router", router)
        if self.transition is None and router is not None:
            object.__setattr__(self, "transition", router)

    @property
    def status_description(self) -> str:
        return self.description

    @property
    def terminal(self) -> bool:
        return self.success or self.failure


@dataclass(frozen=True)
class CheckValidation:
    valid: bool
    has_cycle: bool
    reachable_finish: bool
    reachable_break: bool
    reachable_nodes: frozenset[str]


@dataclass(frozen=True)
class StepCheckResult:
    """A failed pass condition persists until reset. award_now only gates this frame."""

    passed: Any = True
    award_now: Any = True
    points: Any = None


class Check:
    """A shared graph with independent cursors for every world/env."""

    def __init__(
        self,
        process_nodes: Mapping[str, CheckNode] | Sequence[CheckNode] | CheckNode | None = None,
        *,
        initial_state: str | None = None,
        batch_size: int = 1,
        name: str = "check",
        add_terminals: bool = True,
        process_check_score: float | None = None,
        final_check_score: float | None = None,
        step_check_score: float | None = None,
        step_check: Callable[[Any], Any] | None = None,
        final_check: Callable[[Any], Any] | None = None,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be an integer >= 1.")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Check name must be a non-empty string.")
        self.name = name
        self.batch_size = batch_size
        self._process_nodes: dict[str, CheckNode] = {}
        self._initial_state = initial_state
        self._world_states: dict[str, list[str]] = {}
        self._world_env_nums: dict[str, int] = {}
        for part, callback, score in (("step_check", step_check, step_check_score),
                                      ("final_check", final_check, final_check_score)):
            if (callback is None) != (score is None):
                raise ValueError(f"{part}_score and {part} must be supplied together")
            if callback is not None and not callable(callback):
                raise TypeError(f"{part} must be callable")
        for part, score in (("process", process_check_score), ("step", step_check_score),
                            ("final", final_check_score)):
            if score is not None and (isinstance(score, bool) or not isinstance(score, Real)
                                      or not 0 <= score <= 100):
                raise ValueError(f"{part}_check_score must be a number in [0, 100]")
        budgets = (process_check_score, step_check_score, final_check_score)
        if any(score is not None for score in budgets):
            total = sum(score for score in budgets if score is not None)
            if process_check_score is None or abs(total - 100) > 1e-9:
                raise ValueError("Supply process_check_score and allocate exactly 100 points across checks")
        self.process_check_score = process_check_score
        self.step_check = step_check
        self.step_check_score = step_check_score
        self.final_check = final_check
        self.final_check_score = final_check_score
        self._step_failures: dict[str, set[int]] = {}
        self._world_final_scores: dict[str, dict[int, float]] = {}
        self._world_step_scores: dict[str, dict[int, float]] = {}
        self._success_predecessors: dict[str, dict[int, str]] = {}
        self._last_validation: CheckValidation | None = None
        self._deferred = True
        if isinstance(process_nodes, CheckNode):
            process_nodes = (process_nodes,)
        if process_nodes is not None:
            values = process_nodes.items() if isinstance(process_nodes, Mapping) else ((None, node) for node in process_nodes)
            for key, node in values:
                if not isinstance(node, CheckNode):
                    raise TypeError("process_nodes must contain CheckNode instances.")
                if key is not None and key != node.name:
                    raise ValueError(f"Node mapping key {key!r} does not match node name {node.name!r}.")
                self.add_node(node, validate=False)
        if add_terminals:
            self._add_default_terminal(FINISH, success=True)
            self._add_default_terminal(BREAK, failure=True)
        if not self._process_nodes and self._initial_state is None:
            # Allow incremental construction through register_node().  A
            # usable cursor is created as soon as the first non-terminal node
            # is registered.
            self._deferred = True
            return
        if self._initial_state is None:
            candidates = [key for key, node in self._process_nodes.items() if not node.terminal]
            if not candidates:
                if set(self._process_nodes) <= {FINISH, BREAK}:
                    self._deferred = True
                    return
                raise ValueError("A check needs a non-terminal initial node.")
            self._initial_state = candidates[0]
        self.validate()
        self._world_states[_DEFAULT_WORLD] = [self._initial_state] * self.batch_size
        self._world_env_nums[_DEFAULT_WORLD] = self.batch_size
        self._deferred = False

    @property
    def process_nodes(self) -> Mapping[str, CheckNode]:
        return self._process_nodes

    @property
    def initial_state(self) -> str:
        return self._initial_state  # type: ignore[return-value]

    @property
    def finish(self) -> str:
        return FINISH

    @property
    def break_state(self) -> str:
        return BREAK

    @property
    def finish_node(self) -> CheckNode:
        return self._process_nodes[FINISH]

    @property
    def break_node(self) -> CheckNode:
        return self._process_nodes[BREAK]

    def _add_default_terminal(self, name: str, *, success: bool = False, failure: bool = False) -> None:
        if name not in self._process_nodes:
            score = None
            if self.process_check_score is not None:
                score = self.process_check_score if success else 0
            self._process_nodes[name] = CheckNode(
                name=name, success=success, failure=failure, score=score, progress=(score or 0) / 100,
            )

    def add_node(self, node: CheckNode, *, validate: bool = False) -> None:
        if not isinstance(node, CheckNode):
            raise TypeError("node must be a CheckNode.")
        if node.name in self._process_nodes:
            raise ValueError(f"Check node {node.name!r} is already registered.")
        if self.process_check_score is not None:
            budget = self.process_check_score
            if node.score is None:
                score = budget if node.success else round(node.progress * 100, 10)
                # __post_init__ rebuilds the router from transitions on replacement.
                route = {"router": None, "transition": None} if node.transitions else {}
                node = replace(node, score=score, progress=score / 100 if node.success else node.progress, **route)
            if node.success and node.score != budget:
                raise ValueError("A success node must award process_check_score")
            if not 0 <= node.score <= budget:
                raise ValueError(f"Node {node.name!r} score must be within the remaining budget [0, {budget}]")
        self._process_nodes[node.name] = node
        if self._initial_state is None and not node.terminal:
            self._initial_state = node.name
        if validate and self._initial_state is not None and not self._deferred:
            self.validate()

    def register_node(
        self,
        name: str,
        score: float | None = None,
        description: str = "",
        router: Callable[..., Any] | TransitionRouter | None = None,
        transition: Callable[..., Any] | None = None,
        targets: Iterable[str] = (),
        output_enum: type[Enum] | None = None,
        outputs: type[Enum] | None = None,
        output_type: type[Enum] | None = None,
        transitions: Mapping[Any, Callable[..., Any]] | None = None,
        success: bool = False,
        failure: bool = False,
        progress: float = 0.0,
        *,
        status_description: str | None = None,
        output_targets: Mapping[Any, str] | None = None,
        state_description: str | None = None,
    ) -> CheckNode:
        if status_description is not None:
            if description and description != status_description:
                raise ValueError("description and status_description disagree.")
            description = status_description
        node = CheckNode(
            name=name, targets=tuple(targets), transition=transition, router=router,
            output_enum=output_enum or outputs or output_type,
            transitions={} if transitions is None else transitions,
            score=score, description=description, success=success, failure=failure,
            progress=progress, state_description=state_description,
            output_targets={} if output_targets is None else output_targets,
        )
        self.add_node(node)
        if self._initial_state is not None and not self._deferred:
            self.validate()
        elif self._initial_state is not None and (not self._world_states or self._deferred):
            self.validate()
            self._world_states.setdefault(_DEFAULT_WORLD, [self.initial_state] * self.batch_size)
            self._world_env_nums.setdefault(_DEFAULT_WORLD, self.batch_size)
            for key, states in self._world_states.items():
                self._world_states[key] = [self.initial_state if state is None else state for state in states]
            self._deferred = False
        return self._process_nodes[name]

    register = register_node

    def add_edge(self, source: str, target: str, transition: Callable[..., Any] | None = None) -> None:
        if source not in self._process_nodes:
            raise KeyError(source)
        if target not in self._process_nodes:
            raise KeyError(target)
        node = self._process_nodes[source]
        targets = node.targets if target in node.targets else (*node.targets, target)
        transitions = dict(node.transitions)
        if transition is not None:
            transitions[target] = transition
        router = node.router
        if transitions:
            router = TransitionRouter(transitions, output_enum=node.output_enum)
        self._process_nodes[source] = replace(
            node,
            targets=targets,
            transitions=transitions,
            router=None if transitions else router,
            transition=None if transitions else router,
            output_enum=None if transitions else node.output_enum,
        )
        if self._initial_state is not None:
            self.validate()

    def validate(self, *, raise_on_error: bool = True) -> CheckValidation:
        errors: list[str] = []
        if not self._process_nodes:
            errors.append("A check must contain at least one node.")
        if self._initial_state not in self._process_nodes:
            errors.append(f"Initial state {self._initial_state!r} is not registered.")
        for node in self._process_nodes.values():
            unknown = set(node.targets) - self._process_nodes.keys()
            if unknown:
                errors.append(f"Node {node.name!r} has unknown targets: {sorted(unknown)!r}.")
            if node.terminal and node.targets:
                errors.append(f"Terminal node {node.name!r} cannot have outgoing targets.")
            if not node.terminal and not node.targets:
                errors.append(f"Non-terminal node {node.name!r} has no outgoing targets.")
            if node.targets and node.router is None:
                errors.append(f"Node {node.name!r} has targets but no transition router.")
            if node.router is not None and node.targets:
                try:
                    self._prepare_router(node)
                except (TypeError, ValueError) as exc:
                    errors.append(str(exc))
        reachable: set[str] = set()
        if self._initial_state in self._process_nodes:
            stack = [self._initial_state]
            while stack:
                current = stack.pop()
                if current in reachable:
                    continue
                if current not in self._process_nodes:
                    continue
                reachable.add(current)
                stack.extend(target for target in self._process_nodes[current].targets if target in self._process_nodes)
        has_cycle = False
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(current: str) -> None:
            nonlocal has_cycle
            if current in visiting:
                has_cycle = True
                return
            if current in visited:
                return
            visiting.add(current)
            for target in self._process_nodes.get(current, CheckNode(current)).targets:
                visit(target)
            visiting.remove(current)
            visited.add(current)

        for node_name in self._process_nodes:
            visit(node_name)
        if has_cycle:
            warnings.warn(f"Check {self.name!r} contains a cycle; cycles are accepted.", RuntimeWarning, stacklevel=2)
        can_finish, can_break = self._terminal_reachability()
        for node_name in reachable:
            node = self._process_nodes[node_name]
            if not node.terminal and node_name not in can_finish and node_name not in can_break:
                errors.append(f"Node {node_name!r} cannot reach finish or break.")
        reachable_finish = FINISH in reachable
        reachable_break = BREAK in reachable
        if self._initial_state in self._process_nodes and not (reachable_finish or reachable_break):
            errors.append("The initial state cannot reach finish or break.")
        if errors and raise_on_error:
            raise ValueError("Invalid check state machine: " + " ".join(errors))
        result = CheckValidation(not errors, has_cycle, reachable_finish, reachable_break, frozenset(reachable))
        self._last_validation = result
        return result

    def _terminal_reachability(self) -> tuple[set[str], set[str]]:
        reverse: dict[str, set[str]] = {name: set() for name in self._process_nodes}
        for source, node in self._process_nodes.items():
            for target in node.targets:
                if target in reverse:
                    reverse[target].add(source)

        def ancestors(terminal: str) -> set[str]:
            found: set[str] = set()
            stack = [terminal] if terminal in self._process_nodes else []
            while stack:
                current = stack.pop()
                if current in found:
                    continue
                found.add(current)
                stack.extend(reverse[current])
            return found
        return ancestors(FINISH), ancestors(BREAK)

    def _prepare_router(self, node: CheckNode) -> tuple[Callable[..., Any], type[Enum] | None, dict[Any, str]]:
        router = node.router
        if router is None:
            raise ValueError(f"Node {node.name!r} has no router.")
        output_enum = getattr(router, "output_enum", None) or node.output_enum
        mapping: dict[Any, str] = {}
        mapping.update(node.output_targets)
        if isinstance(router, TransitionRouter) and isinstance(router.routes, Mapping):
            for key in router.routes:
                mapping[key] = self._output_target(key, node.targets)
        if output_enum is not None:
            if not isinstance(output_enum, type) or not issubclass(output_enum, Enum):
                raise TypeError(f"Node {node.name!r} output_enum must be an Enum type.")
            for member in output_enum:
                mapping.setdefault(member, self._output_target(member, node.targets))
        elif node.targets:
            output_enum = _make_output_enum(node.name, node.targets)
            mapping.update({member: target for member, target in zip(output_enum, node.targets)})
            if node.output_enum is None:
                # ``CheckNode`` is frozen for callers, but this derived enum
                # is part of graph normalization and does not change the
                # user's transition contract.
                object.__setattr__(node, "output_enum", output_enum)
        if isinstance(router, TransitionRouter) and isinstance(router.routes, Mapping):
            for target in node.targets:
                if target not in mapping.values():
                    raise ValueError(f"Node {node.name!r} has no router output for target {target!r}.")
        return router, output_enum, mapping

    @staticmethod
    def _output_target(output: Any, targets: Sequence[str]) -> str:
        value = output.value if isinstance(output, Enum) else output
        if isinstance(value, str) and value in targets:
            return value
        name = output.name if isinstance(output, Enum) else str(output)
        if name in targets:
            return name
        raise ValueError(f"Router output {output!r} is not one of targets {tuple(targets)!r}.")

    def bind_world(self, world_id: str, env_nums: int) -> None:
        if not isinstance(world_id, str) or not world_id:
            raise ValueError("world_id must be a non-empty string.")
        if isinstance(env_nums, bool) or not isinstance(env_nums, int) or env_nums < 1:
            raise ValueError("env_nums must be an integer >= 1.")
        existing = self._world_env_nums.get(world_id)
        if existing is not None and existing != env_nums:
            raise ValueError(f"World {world_id!r} is already bound with {existing} envs.")
        if existing is None:
            self._world_env_nums[world_id] = env_nums
            self._world_states[world_id] = [self.initial_state] * env_nums

    register_world = bind_world

    def recheck_success(self, *, world_id: str) -> None:
        """Keep checking a successful result against subsequent observations in this world."""
        self._success_predecessors.setdefault(self._world_key(world_id), {})

    def unbind_world(self, world_id: str) -> None:
        if world_id != _DEFAULT_WORLD:
            self._world_env_nums.pop(world_id, None)
            self._world_states.pop(world_id, None)
            self._world_final_scores.pop(world_id, None)
            self._world_step_scores.pop(world_id, None)
            self._step_failures.pop(world_id, None)
            self._success_predecessors.pop(world_id, None)

    unregister_world = unbind_world

    def _world_key(self, world_id: str | None) -> str:
        key = _DEFAULT_WORLD if world_id is None else world_id
        if key not in self._world_states:
            raise KeyError(f"World {world_id!r} is not bound to check {self.name!r}.")
        return key

    def _normalize_env_ids(self, env_ids: Any, world_id: str | None) -> tuple[int, ...]:
        count = self._world_env_nums[self._world_key(world_id)]
        return select_env_ids(env_ids, count)

    def _states_world(self, world_id: str | None, env_ids: tuple[int, ...]) -> list[str]:
        states = self._world_states[self._world_key(world_id)]
        return [states[index] for index in env_ids]

    def states(self, world_id: str | None = None, env_ids: Any = None) -> list[str]:
        return self._states_world(world_id, self._normalize_env_ids(env_ids, world_id))

    def query(self, env_id: int, world_id: str | None = None) -> str:
        selected = self._normalize_env_ids((env_id,), world_id)
        return self._states_world(world_id, selected)[0]

    def reset(self, env_ids: Any = None, *, world_id: str | None = None) -> None:
        key = self._world_key(world_id)
        step_scores = self._world_step_scores.get(key, {})
        predecessors = self._success_predecessors.get(key, {})
        for env_id in self._normalize_env_ids(env_ids, world_id):
            self._world_states[key][env_id] = self.initial_state
            step_scores.pop(env_id, None)
            self._world_final_scores.get(key, {}).pop(env_id, None)
            if key in self._step_failures:
                self._step_failures[key].discard(env_id)
            predecessors.pop(env_id, None)

    def transition(
        self,
        observation: Any,
        *,
        world_id: str | None = None,
        env_ids: Any = None,
        hyperparameters: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        selected = self._normalize_env_ids(env_ids, world_id)
        params = dict(hyperparameters or {})
        params.update(kwargs)
        self._transition_world(world_id, selected, observation, params)
        return self._states_world(world_id, selected)

    def _transition_world(
        self,
        world_id: str | None,
        env_ids: tuple[int, ...],
        observation: Any,
        hyperparameters: Mapping[str, Any] | None = None,
    ) -> list[str]:
        key = self._world_key(world_id)
        states = self._world_states[key]
        predecessors = self._success_predecessors.get(key)
        grouped: dict[str, list[int]] = {}
        for env_id in env_ids:
            node_name = predecessors.get(env_id, states[env_id]) if predecessors is not None else states[env_id]
            if not self._process_nodes[node_name].terminal:
                grouped.setdefault(node_name, []).append(env_id)
        pending: dict[int, str] = {}
        params = dict(hyperparameters or {})
        for node_name, members in grouped.items():
            node = self._process_nodes[node_name]
            router, output_enum, mapping = self._prepare_router(node)
            member_envs = tuple(members)
            sub_observation = _select_observation(observation, member_envs, self._world_env_nums[key])
            result = _invoke(router, sub_observation, params)
            outputs = _normalize_outputs(result, len(members), member_envs)
            for env_id, output in zip(member_envs, outputs):
                pending[env_id] = node_name if output is None else _resolve_output(output, node.targets, output_enum, mapping)
        for env_id, target in pending.items():
            if target not in self._process_nodes:
                raise ValueError(f"Router produced unknown target {target!r}.")
        if pending and self.step_check is not None:
            active = tuple(env for env in env_ids if env in pending)
            self._check_step_points(key, active, observation)
        for env_id, target in pending.items():
            if predecessors is not None:
                if self._process_nodes[target].success:
                    predecessors.setdefault(env_id, states[env_id])
                else:
                    predecessors.pop(env_id, None)
            self._world_final_scores.get(key, {}).pop(env_id, None)
            states[env_id] = target
        return [states[index] for index in env_ids]

    def _check_step_points(self, key, active, observation):
        """Track persistent violations independently of the process node."""
        total = self._world_env_nums[key]
        result = self.step_check(_select_observation(observation, active, total))
        if not isinstance(result, StepCheckResult):
            result = StepCheckResult(passed=result)
        passed = _normalize_outputs(result.passed, len(active), active)
        awards = _normalize_outputs(result.award_now, len(active), active)
        if not all(isinstance(value, bool) for value in (*passed, *awards)):
            raise TypeError("step_check must return boolean flags for each environment")
        points = self.step_check_score if result.points is None else result.points
        values = _normalize_outputs(points, len(active), active)
        if any(not isinstance(x, Real) or isinstance(x, bool) or not 0 <= x <= self.step_check_score
               for x in values):
            raise ValueError("StepCheckResult.points must be within the reserved score budget")

        failed = self._step_failures.setdefault(key, set())
        violations = {env for env, ok in zip(active, passed, strict=True) if not ok}
        earned = {env: float(value) for env, value, award in zip(active, values, awards, strict=True)
                  if award and env not in failed and env not in violations}
        failed.update(violations)
        self._world_step_scores.setdefault(key, {}).update({env: earned.get(env, 0.) for env in active})

    def finish_step(self, observation, *, world_id=None, env_ids=None) -> CheckResult:
        """Resample only the final component for successful environments."""
        key = self._world_key(world_id)
        selected = self._normalize_env_ids(env_ids, world_id)
        states = self._world_states[key]
        finished = tuple(env for env in selected if self._process_nodes[states[env]].success)
        if self.final_check is not None and finished:
            obs = _select_observation(observation, finished, self._world_env_nums[key])
            values = _normalize_outputs(self.final_check(obs), len(finished), finished)
            points = {}
            for env, value in zip(finished, values, strict=True):
                if isinstance(value, bool):
                    value = self.final_check_score if value else 0
                if not isinstance(value, Real) or not 0 <= value <= self.final_check_score:
                    raise ValueError("final_check must return flags or points within final_check_score")
                points[env] = float(value)
            self._world_final_scores.setdefault(key, {}).update(points)
        return self.evaluate(world_id=world_id, env_ids=selected)

    def evaluate(
        self,
        observation: Any = None,
        *,
        world_id: str | None = None,
        env_ids: Any = None,
        hyperparameters: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> CheckResult:
        selected = self._normalize_env_ids(env_ids, world_id)
        if observation is not None:
            self._transition_world(world_id, selected, observation, {**dict(hyperparameters or {}), **kwargs})
        states = self._states_world(world_id, selected)
        process_nodes = [self._process_nodes[state] for state in states]
        key = self._world_key(world_id)
        process = [node.score for node in process_nodes]
        steps = [self._world_step_scores.get(key, {}).get(env, 0) for env in selected]
        finals = [self._world_final_scores.get(key, {}).get(env, 0) for env in selected]
        scores = [base + step + final if base is not None else None
                  for base, step, final in zip(process, steps, finals, strict=True)]
        return CheckResult(
            states, [node.success for node in process_nodes], [node.failure for node in process_nodes],
            [node.terminal for node in process_nodes],
            [score / 100 if self.process_check_score is not None else node.progress
             for node, score in zip(process_nodes, scores)],
            {"check": self.name, "world_id": world_id, "env_ids": tuple(selected),
             "scores": scores, "process_scores": process, "step_scores": steps, "final_scores": finals,
             "descriptions": [node.description for node in process_nodes]},
        )

    def _evaluate_world(self, world_id: str, env_ids: tuple[int, ...], observation: Any = None, **kwargs: Any) -> CheckResult:
        return self.evaluate(observation, world_id=world_id, env_ids=env_ids, **kwargs)


class State(IntEnum):
    INIT = 0
    RUNNING = 1
    SUCCESS = 2
    FAILURE = 3
    TIMEOUT = 4


class StateMachineCheck(Check):
    """Semantic alias retained for callers of the original stub."""


def _make_output_enum(node_name: str, targets: Sequence[str]) -> type[Enum]:
    members: dict[str, str] = {}
    for index, target in enumerate(targets):
        label = re.sub(r"\W+", "_", target).strip("_").upper() or f"TARGET_{index}"
        if label[0].isdigit():
            label = f"TARGET_{label}"
        base = label
        suffix = 2
        while label in members:
            label = f"{base}_{suffix}"
            suffix += 1
        members[label] = target
    return Enum(f"{node_name.title().replace(' ', '')}Transition", members)


def _invoke(function: Callable[..., Any], observation: Any, parameters: Mapping[str, Any]) -> Any:
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(observation, **parameters)
    accepts_kwargs = any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values())
    kwargs = dict(parameters) if accepts_kwargs else {key: value for key, value in parameters.items() if key in signature.parameters}
    positional = [parameter for parameter in signature.parameters.values()
                  if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if not positional:
        return function(**kwargs)
    if len(positional) >= 2 and positional[1].name in {"hyperparameters", "parameters", "params"} \
            and positional[1].name not in kwargs:
        return function(observation, dict(parameters), **kwargs)
    return function(observation, **kwargs)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, torch.Tensor):
        return bool(value.all().item()) if value.numel() else False
    return bool(value)


def _mask_values(value: Any) -> list[bool] | None:
    if isinstance(value, (bool, Enum, str)) or value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return None
        return [bool(item) for item in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, (list, tuple)):
        if not value or all(isinstance(item, bool) for item in value):
            return [bool(item) for item in value]
    return None


def _select_observation(observation: Any, env_ids: tuple[int, ...], total: int) -> Any:
    from roboevolve.observation.utils.values import is_packed_points, select_observation
    if is_packed_points(observation):
        return select_observation(observation, env_ids)
    if isinstance(observation, Mapping):
        return {key: _select_observation(value, env_ids, total) for key, value in observation.items()}
    if hasattr(observation, "read") and hasattr(observation, "get"):
        return _ObservationSubset(observation, env_ids)
    if isinstance(observation, torch.Tensor) and observation.ndim > 0 and observation.shape[0] == total:
        indices = torch.as_tensor(env_ids, device=observation.device, dtype=torch.long)
        return observation.index_select(0, indices)
    if isinstance(observation, (list, tuple)) and len(observation) == total:
        return type(observation)(observation[index] for index in env_ids)
    return observation


class _ObservationSubset:
    def __init__(self, source: Any, env_ids: tuple[int, ...]) -> None:
        self._source = source
        self.env_ids = env_ids

    @property
    def metadata(self) -> Mapping[str, Any]:
        """Static model descriptions stay available after selecting env rows."""
        return self._source.metadata

    def read(self, key: Any = None, **kwargs: Any) -> Any:
        kwargs["env_ids"] = list(self.env_ids)
        return self._source.read(key, **kwargs)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.read(key)
        except (KeyError, PermissionError):
            return default

    def __getitem__(self, key: Any) -> Any:
        return self.read(key)

    @property
    def data(self) -> Any:
        return self.read()


def _normalize_outputs(result: Any, count: int, env_ids: tuple[int, ...]) -> list[Any]:
    if result is None or isinstance(result, (Enum, str)):
        return [result] * count
    if isinstance(result, Mapping):
        return [result.get(env_id) for env_id in env_ids]
    if isinstance(result, torch.Tensor):
        if result.ndim == 0:
            return [result.item()] * count
        values = result.detach().cpu().reshape(-1).tolist()
    else:
        values = None
    if values is None:
        if isinstance(result, (list, tuple)):
            values = list(result)
        else:
            return [result] * count
    if len(values) == count:
        return values
    if len(values) > max(env_ids, default=-1):
        return [values[index] for index in env_ids]
    raise ValueError(f"Router returned {len(values)} outputs for {count} environments.")


def _resolve_output(output: Any, targets: Sequence[str], output_enum: type[Enum] | None, mapping: Mapping[Any, str]) -> str:
    if output in mapping:
        return mapping[output]
    if isinstance(output, Enum):
        if output.value in targets:
            return output.value
        if output.name in targets:
            return output.name
        if output_enum is not None and not isinstance(output, output_enum):
            raise TypeError(f"Router output {output!r} is not a member of {output_enum.__name__}.")
    elif output_enum is not None and not isinstance(output, str):
        raise TypeError(f"Router output {output!r} is not a member of {output_enum.__name__}.")
    if isinstance(output, str) and output in targets:
        return output
    raise ValueError(f"Router output {output!r} is not one of targets {tuple(targets)!r}.")


__all__ = ["BREAK", "FINISH", "Check", "CheckNode", "CheckResult", "CheckValidation", "State", "StateMachineCheck", "TransitionRouter"]
