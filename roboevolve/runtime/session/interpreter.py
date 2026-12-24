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

from .base import *
from .scheduler import *


class SessionInterpreter:
    def __init__(self, plugin_manager, *, placement_types=(), on_action=None, on_tool_end=None):
        self.plugin_manager = plugin_manager
        self.on_action = on_action
        self.on_tool_end = on_tool_end
        self.placement_types = tuple(placement_types)
        self.cursor = 0
        self.results = {}
        self.status = "ready"
        self.current_env_id = None
        self.current_tool = None
        self.session_result, self.scheduler = {}, None

    def compile(self, session):
        env_order = {env: index for index, env in enumerate(session.env_ids)}
        return tuple(sorted(session.registrations,
                            key=lambda call: (env_order[call.env_ids[0]], call.order)))

    def _arguments(self, value):
        if isinstance(value, ResultRef):
            return self.results[value.name]
        if isinstance(value, Mapping):
            return {k: self._arguments(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return tuple(self._arguments(v) for v in value)
        if isinstance(value, list):
            return [self._arguments(v) for v in value]
        return value

    @staticmethod
    def _failed(result):
        return isinstance(result, PlanningFailure)

    def _submit(self, submit, command, session, call):
        """The sole tool-to-Runtime submission boundary."""
        self._validate_command(command, session, call)
        self.observation = submit(command)
        return self.observation

    def _validate_command(self, command, session, call):
        if not isinstance(command, (ActionCommand, Interaction)):
            raise TypeError("Tools may yield only ActionCommand or Interaction")
        if isinstance(command, CommandBatch):
            if self.scheduler is not None or not all(isinstance(c, ActionCommand) for c in command.commands):
                raise ValueError("Explicit tool batches require actions in an unscheduled Session")
            for child in command.commands:
                self._validate_command(child, session, call)
        elif isinstance(command, ActionCommand):
            if command.world != session.world_id or command.envs != call.env_ids:
                raise ValueError("Session actions must target the complete selected world/env batch in order")
            if len(call.env_ids) > 1 and any(value.ndim != 3 or value.shape[1] != len(call.env_ids)
                                             for value in command.control_groups.values()):
                raise ValueError("Multi-env actions require explicit batch tensors [T,N,D]; broadcasting is forbidden")
            if len(call.env_ids) > 1 and any(mask.ndim != 3 or mask.shape[1] != len(call.env_ids)
                                            for mask in command.masks.values() if mask is not None):
                raise ValueError("Multi-env action masks require explicit batch tensors [T,N,D]")
        else:
            self._validate_batch_interaction(command, session, call.env_ids)
        # Keep each response even if a generator later raises. Interactive task
        # code may catch that error and read state or issue another instruction.

    def _validate_batch_interaction(self, command, session, env_ids):
        from roboevolve.interface import Pause, Wait, DrawFrames, CreateScene, ReplaceScene, PlaceScene, Sync
        if isinstance(command, Wait) and command.final and self.scheduler is not None:
            raise ValueError("Final waits require an unscheduled Session command")
        if isinstance(command, Wait) and command.physical and self.scheduler is not None:
            raise ValueError("Physical waits require an unscheduled Session command")
        if isinstance(command, (Pause, Wait, Sync)):
            return  # World-wide operations have no per-env signal to broadcast.
        if isinstance(command, CreateScene) and not isinstance(command, ReplaceScene):
            if env_ids != session.env_ids:
                raise ValueError("Scene operations require the complete world selection")
            return
        if isinstance(command, DrawFrames):
            if not set(command.frame_env_ids).issubset(env_ids):
                raise ValueError("Frame env IDs lie outside the selected batch")
            return
        if command.env_ids != env_ids:
            raise ValueError("Multi-env interactions must explicitly target the complete selected batch")
        if isinstance(command, PlaceScene):
            import torch
            from roboevolve.utils.pose import Pose
            for _, _, pose in command.placements:
                if isinstance(pose, (dict, *self.placement_types)):
                    continue  # Runtime samples these declarations independently for each env.
                values = pose[:] if isinstance(pose, Pose) else pose
                if not isinstance(values, torch.Tensor) or values.shape != (len(env_ids), 7):
                    raise ValueError("Scene placements require explicit batch poses [N,7] or an injected placement declaration")
        for field, width in (("pose", 7), ("velocity", 6), ("force", 3), ("torque", 3)):
            value = getattr(command, field, None)
            if value is not None:
                if field == "pose":
                    value = value[:]
                if value.shape != (len(env_ids), width):
                    raise ValueError(f"Multi-env {field} requires explicit batch shape [{len(env_ids)},{width}]")

    def _drive(self, execution, observation, submit, session, call):
        """Send each response back into the suspended tool, then collect its return."""
        try:
            try:
                command = next(execution)
                while True:
                    observation = self._submit(submit, command, session, call)
                    command = execution.send(observation)
            except StopIteration as finished:
                result = finished.value
            if isinstance(result, (ActionCommand, Interaction)):
                raise TypeError("Generator tools must yield commands, not return them")
            return observation, result
        finally:
            execution.close()

    def _call_arguments(self, call):
        args = self._arguments(call.arguments)
        spec = self.plugin_manager.get(call.tool).spec
        positional = self._arguments(call.positional_arguments)
        if positional:
            names = spec.positional_parameters
            if len(positional) > len(names):
                raise TypeError(f"{call.tool} accepts at most {len(names)} positional arguments")
            for name, value in zip(names, positional):
                if name in args:
                    raise TypeError(f"{call.tool} got multiple values for {name!r}")
                args[name] = value
        if "env_id" in args or "env_ids" in args:
            raise ValueError("Tool env selection belongs to its Session; do not pass env_id/env_ids")
        args["env_ids"] = call.env_ids
        return args

    def _execute_call(self, call, session, submit):
        self.current_env_id, self.current_tool = call.env_id, call.tool
        if session.debug:
            print(f"[session] env={call.env_id} tool={call.tool}", flush=True)
        args = self._call_arguments(call)
        while True:
            result = self.plugin_manager.invoke(call.tool, args, self.observation)
            if isgenerator(result):
                self.observation, result = self._drive(result, self.observation, submit, session, call)
                if self._failed(result):
                    raise PlanningError(call.tool, result, generator=True)
                break
            if not self._failed(result):
                if isinstance(result, (ActionCommand, Interaction)):
                    draw = (isinstance(result, ActionCommand) and session.debug
                            and "target_pose" in result.metadata)
                    if draw:
                        frames = self.plugin_manager.invoke("debug.draw_frames", {
                            "action": result, **self._env_arguments(call),
                            "size": args.get("frame_size", .12)}, self.observation)
                        self.observation = self._submit(submit, frames, session, call)
                    self.observation = self._submit(submit, result, session, call)
                    if draw:
                        frames = self.plugin_manager.invoke("debug.draw_frames", {
                            "action": result, **self._env_arguments(call),
                            "size": args.get("frame_size", .12)}, self.observation)
                        self.observation = self._submit(submit, frames, session, call)
                break
            if not session.debug:
                raise PlanningError(call.tool, result)
            self.status = "failed"
            if getattr(result, "frames", ()):
                frames = self.plugin_manager.invoke("debug.draw_frames", {
                    "failure": result, **self._env_arguments(call),
                    "size": args.get("frame_size", .12)}, self.observation)
                self.observation = self._submit(submit, frames, session, call)
            pause = Pause(f"{call.tool}: {result}; Continue retries this instruction")
            self.observation = self._submit(submit, pause, session, call)
            self.status = "running"
        if call.save_as is not None:
            self.results[call.save_as] = result
        self.cursor += 1
        return result

    @staticmethod
    def _env_arguments(call):
        return {"env_ids": call.env_ids}

    def execute(self, session, *, observation, submit, program=None, initialize=None, batch=False,
                scheduled=None, on_suspended=None, terminate_failed_envs=False, on_env_failed=None):
        """Run the task once per selected env; each tool call finishes inline.

        scheduled=True uses independent lightweight stacks and the Session's
        selected command barrier. batch=True supplies a single interactive controller.
        Explicit predeclared Session instructions can also be executed by
        omitting program. The collection runner supplies the task lifecycle methods and submission function.
        """
        if session._call_handler is not None:
            raise RuntimeError("Session is already executing")
        self.results, self.cursor, self.status = {}, 0, "running"
        self.current_env_id, self.current_tool = None, None
        self.session_result, self.scheduler = {}, None
        self.observation = observation
        try:
            if program is None:
                for call in self.compile(session):
                    self._execute_call(call, session, submit)
            else:
                session.clear_registrations()
                session._call_handler = lambda call: self._execute_call(call, session, submit)
                if initialize is not None:
                    initialized = initialize(session)
                    if initialized is not None and initialized is not session:
                        raise ValueError("reset_session must use the submitted Session")
                if scheduled is True or iscoroutinefunction(program) or (scheduled is None and session.scheduling == 'async'):
                    import asyncio
                    scheduler = self.scheduler = SessionScheduler(
                        self, session, submit, terminate_failed_envs=terminate_failed_envs, on_env_failed=on_env_failed)
                    return asyncio.run(scheduler.run(
                        program=None if batch else program,
                        controller=program if batch else None,
                        on_suspended=on_suspended))
                if batch:
                    program(session.for_envs(session.env_ids), **session.arguments)
                else:
                    session.each(lambda env: program(env, **session.arguments))
            self.status = "completed"
            self.session_result = {"steps": self.cursor, "observation": self.observation, "results": self.results}
            return self.session_result
        except BaseException:
            self.status = "failed"
            raise
        finally:
            session._call_handler = None


# Preserve the spellings used in the architecture specification.
SessionInterpretor = SessionInterpreter
SessionSchedular = SessionScheduler
