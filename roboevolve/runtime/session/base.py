"""Session interpretation, calculation batching and per-environment coroutine scheduling."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from typing import Any, Mapping
from concurrent.futures import ThreadPoolExecutor
from roboevolve.plugin.plugin_manager import BatchAdapter, CalculationRequest, PackedBatch, calculation_dispatch
from contextvars import ContextVar, copy_context
from functools import cached_property
from inspect import isawaitable, iscoroutinefunction, isgenerator
from threading import get_ident
from greenlet import greenlet, getcurrent, GreenletExit
from roboevolve.interface import ActionCommand, Interaction, CommandBatch, Reset, Pause, DrawFrames, Wait, Sync, CreateScene, PlaceScene, CameraRequest
from roboevolve.interface.action import compose_actions, slice_action

@dataclass(frozen=True)
class PlanningFrame:
    """One failed request's env-local xyzw start/target poses (Tensor [1, 7])."""

    env_id: int
    robot_name: str
    ee_key: str
    start_pose: Any
    target_pose: Any


@dataclass(frozen=True)
class PlanningFailure:
    """An atomic planning request failed; no executable partial action exists."""

    failures: tuple[Mapping[str, Any], ...]
    success: bool = False
    frames: tuple[PlanningFrame, ...] = field(default=(), repr=False)


class PlanningError(RuntimeError):
    """A synchronous tool returned a planning failure without an executable action."""

    def __init__(self, tool, failure, *, generator=False):
        self.tool = tool
        self.failure = failure
        suffix = " without replay" if generator else ""
        super().__init__(f"{tool} failed{suffix}: {failure}")


class PlanningSuspended(Exception):
    """Transfer a failed calculation to the scheduler; never replay it on Continue."""
    def __init__(self, failure):
        self.failure = failure
        super().__init__(str(failure))


@dataclass
class EnvExecution:
    state: str = 'running'
    task: object = None
    failure: object = None
    error: object = None
    command: object = None
    reply: object = None
    operation: object = None
    tool: str | None = None
    stage: str = 'program'


@dataclass
class QueuedOperation:
    """Live results of one console submission; pending envs retain their stacks."""
    env_ids: tuple[int, ...]
    results: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)

    @property
    def pending(self):
        return tuple(env for env in self.env_ids if env not in self.results and env not in self.errors)


@dataclass(frozen=True)
class ResultRef:
    name: str

    def __bool__(self):
        raise TypeError("Session results are deferred; evaluate them in a registered tool")


@dataclass(frozen=True)
class SessionToolCall:
    env_id: int | tuple[int, ...]
    tool: str
    arguments: Mapping[str, Any]
    order: int
    save_as: str | None = None
    positional_arguments: tuple[Any, ...] = ()

    @property
    def env_ids(self):
        return (self.env_id,) if isinstance(self.env_id, int) else self.env_id


@dataclass
class Session:
    world_id: str
    env_ids: tuple[int, ...] = (0,)
    debug: bool = False
    observation_keys: tuple[str, ...] = ()
    arguments: Mapping[str, Any] = field(default_factory=dict)
    observation_patterns: tuple[str, ...] = ()
    scheduling: str = "sync"
    # Opt-in for independent envs whose tools compute on owned snapshots.
    consume_ready_actions: bool = False
    overlap_steps: int = field(default=0, init=False)
    _call_handler: Any = field(default=None, init=False, repr=False)
    _scheduler: Any = field(default=None, init=False, repr=False)
    _calls: list[SessionToolCall] = field(default_factory=list, repr=False)

    def register(self, env_id, tool, arguments=None, *, order=None, save_as=None,
                      positional_arguments=(), **kwargs):
        selected = (env_id,) if type(env_id) is int else env_id
        if (not isinstance(selected, tuple) or not selected or len(set(selected)) != len(selected)
                or any(type(env) is not int or env not in self.env_ids for env in selected)):
            raise ValueError("env IDs must be unique members of the Session selection")
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError("tool name must be nonempty")
        if arguments is not None and kwargs:
            raise TypeError("pass arguments or keyword arguments, not both")
        if order is None:
            order = self._calls[-1].order + 1 if self._calls else 0
        if type(order) is not int or order < 0:
            raise ValueError("order must be a nonnegative integer")
        call = SessionToolCall(env_id, tool, dict(arguments if arguments is not None else kwargs),
                               order, save_as, tuple(positional_arguments))
        self._calls.append(call)
        return call


    @property
    def registrations(self):
        return tuple(self._calls)

    def clear_registrations(self):
        self._calls.clear()

    def for_env(self, env_id):
        if env_id not in self.env_ids:
            raise ValueError("env_id outside Session selection")
        return EnvSession(self, env_id, self._next_order())

    def for_envs(self, env_ids):
        selected = tuple(env_ids)
        if (not selected or len(set(selected)) != len(selected)
                or any(type(env) is not int or env not in self.env_ids for env in selected)):
            raise ValueError("env IDs must be unique members of the Session selection")
        if len(selected) == 1:
            return self.for_env(selected[0])
        return BatchSession(self, selected, self._next_order())

    def _next_order(self):
        return max((call.order for call in self._calls), default=-1) + 1

    def tools(self, prefix="", **defaults):
        """Call tools for the complete Session selection in program order."""
        return self.for_envs(self.env_ids).tools(prefix, **defaults)

    def each(self, program):
        """Run each env to completion in selection order when an interpreter is active."""
        start, order = len(self._calls), self._next_order()
        try:
            for env in self.env_ids:
                program(EnvSession(self, env, order))
        except BaseException:
            if self._call_handler is None:
                del self._calls[start:]
            raise
        return self


class SessionScene:
    """Selection and synchronization for a Session; never owns a Runtime handle."""
    def __init__(self, session):
        from contextvars import ContextVar
        self.session = session
        self._selection = ContextVar(f'scene_selection_{id(self)}', default=None)

    @property
    def ready(self):
        scheduler = self.session._parent._scheduler
        return self.session.env_ids if scheduler is None else scheduler.ready_envs()

    def env(self, *env_ids):
        from contextlib import contextmanager
        if len(env_ids) == 1 and not isinstance(env_ids[0], int):
            env_ids = tuple(env_ids[0])
        self.session._parent.for_envs(env_ids)  # Validate before entering the scope.
        if not set(env_ids).issubset(self.session.env_ids):
            raise ValueError('Scene selection cannot escape its Session envs')
        @contextmanager
        def selection():
            token = self._selection.set(tuple(env_ids))
            try:
                yield self
            finally:
                self._selection.reset(token)
        return selection()

    def selected(self, *, ready_only=True):
        selected = self._selection.get()
        scheduler = self.session._parent._scheduler
        if selected is None:
            selected = (self.ready if ready_only and scheduler is not None and scheduler.manual_async
                        else self.session.env_ids)
        if not selected:
            raise RuntimeError('No env is waiting for input; use scene.sync() to finish pending operations')
        return self.session._parent.for_envs(selected)

    def tools(self, prefix='', **defaults):
        scene = self
        class Namespace:
            def __getattr__(self, name):
                if name.startswith('_'):
                    raise AttributeError(name)
                def call(*args, **kwargs):
                    return getattr(scene.selected().tools(prefix, **defaults), name)(*args, **kwargs)
                return call
        return Namespace()

    def reset(self, *, mask=None):
        return self.selected(ready_only=False).call('scene.reset', mask=mask)

    def update_reset_state(self):
        return self.selected(ready_only=False).call('scene.update_reset_state')

    def wait(self, *, steps=1):
        scheduler = self.session._parent._scheduler
        ready_only = scheduler is None or not scheduler.in_task()
        return self.selected(ready_only=ready_only).call('scene.wait', steps=steps)

    def sync(self):
        return self.session.call('scene.sync')

@dataclass
class EnvSession:
    _parent: Session
    _env_id: int
    _order: int = 0

    @property
    def world_id(self):
        return self._parent.world_id

    def for_envs(self, env_ids):
        selected = tuple(env_ids)
        if not set(selected).issubset(self.env_ids):
            raise ValueError('env IDs lie outside the current Session selection')
        return self._parent.for_envs(selected)

    def for_env(self, env_id):
        return self.for_envs((env_id,))

    @property
    def env_id(self):
        return self._env_id

    @property
    def env_ids(self):
        return (self._env_id,)

    @property
    def debug(self):
        return self._parent.debug

    @property
    def observation_keys(self):
        return self._parent.observation_keys

    def tools(self, prefix="", **defaults):
        """Call namespace.name(**args) inline, or record it outside interpreter execution."""
        return SessionTools(self, prefix, defaults)

    @cached_property
    def scene(self):
        return SessionScene(self)

    def call(self, name, /, *positional_arguments, **arguments):
        result = ResultRef(f"call_{len(self._parent._calls)}")
        call = self._parent.register(self._env_id, name, arguments,
                                          order=self._order, save_as=result.name,
                                          positional_arguments=positional_arguments)
        self._order += 1
        if self._parent._call_handler is not None:
            return self._parent._call_handler(call)
        return result

    def register(self, tool, arguments=None, **kwargs):
        kwargs.setdefault("order", self._order)
        call = self._parent.register(self._env_id, tool, arguments, **kwargs)
        self._order = max(self._order, call.order + 1)
        return call


@dataclass
class BatchSession(EnvSession):
    """One invocation for the selected env batch; never expand into individual calls."""
    _env_id: tuple[int, ...]

    @property
    def env_id(self):
        raise AttributeError("Batch sessions have env_ids, not a single env_id")

    @property
    def env_ids(self):
        return self._env_id


@dataclass(frozen=True)
class SessionTools:
    session: EnvSession
    prefix: str
    defaults: Mapping[str, Any]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        tool = f"{self.prefix}.{name}" if self.prefix else name

        def declare(*positional_arguments, **arguments):
            return self.session.call(tool, *positional_arguments, **{**self.defaults, **arguments})

        return declare


