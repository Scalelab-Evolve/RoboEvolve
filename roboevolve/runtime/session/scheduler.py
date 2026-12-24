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
from roboevolve.interface import ActionCommand, Interaction, CommandBatch, Reset, UpdateResetState, SetBackground, Pause, DrawFrames, Wait, Sync, CreateScene, PlaceScene, CameraRequest
from roboevolve.interface.action import compose_actions, slice_action

from .base import *

class CalculationQueue:
    def __init__(self, manager):
        self.manager = manager
        self.pending = []
        self.worker = None
        self._closed = False
        # Tool workers may all be waiting for these computations. Sharing their
        # executor would deadlock once the number of envs exceeds its capacity.
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="calculation-batch")

    @property
    def idle(self):
        return not self.pending and (self.worker is None or self.worker.done())

    async def request(self, name, args, observation):
        if self._closed:
            raise RuntimeError("CalculationQueue is closed")
        tool = self.manager.get(name)
        adapter = self.manager.batch_adapter(name)
        if adapter is None:
            raise ValueError(f"Tool has no batch adapter: {name}")
        future = asyncio.get_running_loop().create_future()
        request = CalculationRequest(observation, {} if args is None else args)
        self.pending.append((tool, adapter, request, future))
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._drain())
        return await future

    async def _drain(self):
        while self.pending:
            # Never wait for all envs: some may already be at a command barrier.
            await asyncio.sleep(.001)
            pending, self.pending = self.pending, []
            groups = {}
            for entry in pending:
                tool, adapter, request, future = entry
                if future.cancelled():
                    continue
                try:
                    key = adapter.compatibility_key(request)
                    # Separate providers/adapters and Observation boundaries even
                    # if a domain key happens to collide. None means singleton.
                    key = (id(tool), id(adapter), id(request.observation),
                           key if key is not None else object())
                    groups.setdefault(key, []).append(entry)
                except Exception as exc:
                    future.set_exception(exc)
            await asyncio.gather(*(self._execute(entries) for entries in groups.values()))

    async def _execute(self, entries):
        tool, adapter, _, _ = entries[0]
        try:
            batch = adapter.pack(tuple(entry[2] for entry in entries))
            if not isinstance(batch, PackedBatch):
                raise TypeError("BatchAdapter.pack must return PackedBatch")
            # Invoke the captured tool directly: going through manager.invoke
            # would re-enter dispatch. run_in_executor does not propagate the
            # tool worker's dispatch ContextVar into this service executor.
            job = asyncio.get_running_loop().run_in_executor(
                self.executor, tool.invoke, batch.observation, batch.arguments)
            try:
                result = await asyncio.shield(job)
            except asyncio.CancelledError:
                await asyncio.gather(job, return_exceptions=True)
                raise
            outputs = tuple(adapter.unpack(result, batch))
            if len(outputs) != len(entries):
                raise ValueError("BatchAdapter.unpack must return one result per request")
            for entry, output in zip(entries, outputs):
                if not entry[3].done():
                    entry[3].set_result(output)
        except Exception as exc:
            for *_, future in entries:
                if not future.done():
                    future.set_exception(exc)

    async def drain(self):
        if self.worker is not None:
            await self.worker

    async def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            # Retain inputs until all in-flight service work has finished.
            await self.drain()
        finally:
            for *_, future in self.pending:
                future.cancel()
            self.pending.clear()
            self.executor.shutdown(wait=True)


_owner = ContextVar('session_coroutine_owner', default='console')


@dataclass(eq=False)
class SessionScheduler:
    """Only this scheduler submits commands; worker tools have no Runtime handle.

    Task closures use greenlet stacks driven by asyncio tasks. Existing synchronous tool calculations
    use a bounded executor; no worker is held while an Action is executing.
    """
    def __init__(self, interpreter, session, submit, *, terminate_failed_envs=False, on_env_failed=None):
        self.interpreter, self.session, self.submit = interpreter, session, submit
        self.manager = interpreter.plugin_manager
        self.terminate_failed_envs, self.on_env_failed = terminate_failed_envs, on_env_failed
        self.executions = {}
        self.console = EnvExecution(state='idle')
        self.calculations = CalculationQueue(self.manager)
        self.changed = asyncio.Event()
        self.published = asyncio.Event()
        self.published.set()
        self.program = None
        self.events = []
        self.background = None
        self.error = None
        self.closed = False
        self.fibers = set()
        if session.scheduling not in ('sync', 'async'):
            raise ValueError('scheduling must be sync or async')
        self.asynchronous = session.scheduling == 'async'
        self.manual_async = False
        self.console_waiter = None
        self.draining = False

    def ready_envs(self):
        return tuple(env for env in self.session.env_ids
                     if (record := self.executions.get(env)) is None or record.state in ('waiting_input', 'completed'))

    async def enqueue(self, call):
        from roboevolve.plugin.plugin_manager import split_arguments
        if not set(call.env_ids).issubset(self.ready_envs()):
            raise RuntimeError('Selected env is busy or suspended; wait for it or reset it before appending an operation')
        args = self.interpreter._call_arguments(call)
        args.pop('env_ids')
        spec = self.manager.get(call.tool).spec
        rows = split_arguments(args, spec.batch_parameters, len(call.env_ids), spec.batch_items)
        operation = QueuedOperation(call.env_ids)
        for env, arguments in zip(call.env_ids, rows):
            record = EnvExecution(operation=operation)
            self.executions[env] = record
            local_call = replace(call, env_id=env, arguments=arguments, positional_arguments=(), save_as=None)
            async def execute(env=env, record=record, local_call=local_call):
                token = _owner.set(env)
                try:
                    operation.results[env] = await self.call(local_call)
                    record.state = 'waiting_input'
                except asyncio.CancelledError:
                    operation.errors[env] = asyncio.CancelledError('Operation cancelled by reset or session shutdown')
                    raise
                except Exception as exc:
                    operation.errors[env] = exc
                    record.state = 'waiting_input'
                finally:
                    _owner.reset(token)
                    self.changed.set()
            record.task = asyncio.create_task(execute(), name=f'env-{env}-console-operation')
        self.changed.set()
        if not self.ready_envs():
            self.console_waiter = self.loop.create_future()
            try:
                await self.console_waiter
            finally:
                self.console_waiter = None
        if call.save_as is not None:
            self.interpreter.results[call.save_as] = operation
        if operation.errors:
            raise next(iter(operation.errors.values()))
        return operation

    async def drain(self, call):
        if self.console_waiter is not None:
            raise RuntimeError('A console synchronization is already pending')
        self.draining = True
        self.console_waiter = self.loop.create_future()
        self.changed.set()
        try:
            await self.console_waiter
            return await self.call(call)
        finally:
            self.draining = False
            self.console_waiter = None

    def states(self):
        return {env: record.state for env, record in tuple(self.executions.items())}

    def snapshot(self, *, interrupted=False):
        """Capture execution context before cancellation unwinds task stacks."""
        records = tuple(self.executions.items())
        states = {env: record.state for env, record in records}
        errors = {env: {'type': type(record.error).__name__, 'message': str(record.error)}
                  for env, record in records if record.error is not None}
        return {
            'steps': self.interpreter.cursor, 'observation': self.interpreter.observation,
            'results': dict(self.interpreter.results),
            'status': 'failed' if interrupted else self.interpreter.status,
            'env_states': {env: state if not interrupted or state in ('completed', 'suspended', 'failed')
                           else 'interrupted' for env, state in states.items()},
            'env_states_before_error': states if interrupted else {},
            'env_context': {env: {'tool': record.tool, 'stage': record.stage}
                            for env, record in records},
            'env_errors': errors, 'error_env_ids': tuple(errors),
            'failures': {env: record.failure for env, record in records if record.failure is not None},
        }

    def in_task(self):
        return _owner.get() != 'console'

    def dispatch(self, call):
        console = _owner.get() == 'console'
        execution = self.manager.get(call.tool).spec.execution
        if console and execution.access == 'sync':
            request = self.drain(call)
        elif console and self.manual_async and execution.console_dispatch == 'per_env':
            request = self.enqueue(call)
        else:
            request = self.call(call)
        if get_ident() == self.thread:
            current = getcurrent()
            if current in self.fibers:
                # Suspend the ordinary Python task stack. The enclosing asyncio
                # task awaits the tool, then returns its value into this call.
                return current.parent.switch(self.loop.create_task(request, context=copy_context()))
            return request
        return asyncio.run_coroutine_threadsafe(request, self.loop).result()

    def _calculate_batch(self, name, args, observation):
        return asyncio.run_coroutine_threadsafe(
            self.calculations.request(name, args, observation), self.loop).result()

    async def calculate(self, function, *args):
        token = calculation_dispatch.set(self._calculate_batch)
        try:
            job = asyncio.create_task(asyncio.to_thread(function, *args))
            try:
                return await asyncio.shield(job)
            except asyncio.CancelledError:
                # A synchronous generator must finish its current calculation
                # before close(), and calculation inputs must outlive service work.
                # A failed calculation during cancellation must not replace
                # CancelledError and send the old closure into suspend().
                await asyncio.gather(job, return_exceptions=True)
                raise
        finally:
            calculation_dispatch.reset(token)

    def _record(self):
        owner = _owner.get()
        return self.console if owner == 'console' else self.executions[owner]

    async def command(self, command, call):
        self.interpreter._validate_command(command, self.session, call)
        # Record the original plan before the scheduler slices it or pads it to match peers.
        if isinstance(command, ActionCommand) and self.interpreter.on_action is not None:
            self.interpreter.on_action(command)
        if _owner.get() == 'console' and isinstance(command, Reset):
            await self._cancel_envs(command.selected_env_ids)
        record = self._record()
        record.state, record.command, record.stage = 'waiting_step', command, 'executing'
        record.reply = self.loop.create_future()
        self.changed.set()
        try:
            return await record.reply
        finally:
            record.reply, record.command = None, None

    async def _cancel_envs(self, envs):
        """Cancel selected closures before the step barrier; never restart them.

        In-flight synchronous calculations finish before their generators close.
        Cancel all selected tasks together so one slow planner cannot allow the
        other selected envs to begin another stage while reset waits.
        """
        records = {env: self.executions[env] for env in envs if env in self.executions}
        tasks = [record.task for record in records.values() if record.task is not None]
        calculating = tuple(env for env, record in records.items() if record.state == 'running')
        if calculating:
            print(f'[reset] cancelling envs={calculating}; waiting for active calculations to finish', flush=True)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for env, record in records.items():
            if record.operation is not None and env in record.operation.pending:
                record.operation.errors[env] = asyncio.CancelledError('Operation cancelled by reset')
            self.executions.pop(env)
        self.changed.set()

    async def suspend(self, failure, call):
        record = self._record()
        record.failure = failure
        record.state = 'failed' if self.terminate_failed_envs else 'suspended'
        record.stage = 'planning_failed'
        if self.terminate_failed_envs:
            logging.getLogger(__name__).warning('envs=%s tool=%s; episode failed: %s',
                                                call.env_ids, call.tool, failure.failures)
            if self.on_env_failed is not None:
                self.on_env_failed(_owner.get(), self.snapshot())
            raise asyncio.CancelledError('Planning failed in batch collection')
        if record.operation is not None:
            record.operation.errors[_owner.get()] = PlanningSuspended(failure)
        logging.getLogger(__name__).warning('[suspend] envs=%s tool=%s; manual reset required',
                                            call.env_ids, call.tool)
        self.changed.set()
        if _owner.get() == 'console':
            # An interactive batch has no independent per-env closure to resume.
            for env in call.env_ids:
                self.executions.setdefault(env, EnvExecution(state='suspended')).state = 'suspended'
            raise PlanningSuspended(failure)
        await self.loop.create_future()  # Only reset/cancellation can release this closure.

    async def call(self, call):
        await self.published.wait()
        record = self._record()
        console_call = _owner.get() == 'console'
        interpreter = self.interpreter
        args = interpreter._call_arguments(call)
        policy = self.manager.get(call.tool).spec.execution
        if console_call and policy.access == 'exclusive':
            states = [self.executions[env].state for env in call.env_ids if env in self.executions]
            if 'suspended' in states:
                raise RuntimeError('Selected env is suspended; reset it before submitting more commands')
            if any(state in ('running', 'waiting_step') for state in states):
                raise RuntimeError('Selected env is busy with a running task; reset it or call scene.sync() before issuing console actions')
        record.state, record.tool, record.stage = 'running', call.tool, 'calculating'
        execution = None
        try:
            result = await self.calculate(self.manager.invoke, call.tool, args, interpreter.observation)
            if isawaitable(result):
                result = await result
            if isgenerator(result):
                execution = result
                def advance(observation, first=False):
                    try:
                        return False, next(execution) if first else execution.send(observation)
                    except StopIteration as finished:
                        return True, finished.value
                done, result = await self.calculate(advance, interpreter.observation, True)
                while not done:
                    observation = await self.command(result, call)
                    record.stage = 'calculating'
                    done, result = await self.calculate(advance, observation)
                if isinstance(result, (ActionCommand, Interaction)):
                    raise TypeError('Generator tools must yield commands, not return them')
            elif isinstance(result, (ActionCommand, Interaction)):
                if isinstance(result, ActionCommand) and self.session.debug and 'target_pose' in result.metadata:
                    frames = await self.calculate(self.manager.invoke, 'debug.draw_frames',
                        {'action': result, 'env_ids': call.env_ids}, interpreter.observation)
                    self.events.append(frames)
                await self.command(result, call)
            if isinstance(result, PlanningFailure):
                return await self.suspend(result, call)
            if call.save_as is not None:
                interpreter.results[call.save_as] = result
            interpreter.cursor += 1
            return result
        except PlanningSuspended as exc:
            if console_call and record.state == 'suspended':
                raise
            return await self.suspend(exc.failure, call)
        finally:
            if execution is not None:
                execution.close()
            if interpreter.on_tool_end is not None:
                interpreter.on_tool_end(call.env_ids)
            if console_call:
                record.state = 'idle'
            self.changed.set()

    def _spawn(self, env):
        record = EnvExecution()
        program = self.program
        self.executions[env] = record
        async def execute():
            token = _owner.set(env)
            try:
                await self._run_program(self.session.for_env(env), program)
                record.state = 'completed'
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                record.state, record.error = 'failed', exc
                if self.terminate_failed_envs:
                    try:
                        if self.on_env_failed is not None:
                            self.on_env_failed(env, self.snapshot())
                    except BaseException as callback_error:
                        self.error = callback_error
                elif self.error is None:
                    self.error = exc
            finally:
                _owner.reset(token)
                self.changed.set()
        record.task = asyncio.create_task(execute(), name=f'env-{env}-session')

    async def _run_program(self, session, program):
        if iscoroutinefunction(program):
            return await program(session, **self.session.arguments)
        def run_stack(_initial=None):
            try:
                return program(session, **self.session.arguments)
            except GreenletExit:
                # Stack closure is normal reset/shutdown cleanup. Handle it at
                # the Python entry point instead of escaping into greenlet's C root.
                return None
        fiber = greenlet(run_stack)
        fiber.gr_context = copy_context()
        self.fibers.add(fiber)
        value, error = None, None
        try:
            while not fiber.dead:
                pending = fiber.throw(error) if error is not None else fiber.switch(value)
                if fiber.dead:
                    return pending
                if not isawaitable(pending):
                    raise TypeError('Task stack may suspend only through a Session tool call')
                try:
                    value, error = await pending, None
                except asyncio.CancelledError:
                    # Cancellation belongs to the scheduler, not the synchronous
                    # task's tool exception handlers. The finally below closes
                    # its stack while still running the task's cleanup blocks.
                    raise
                except BaseException as exc:
                    value, error = None, exc
        finally:
            self.fibers.discard(fiber)
            if not fiber.dead:
                fiber.throw(GreenletExit)

    async def start(self, program, env_ids=None):
        if not callable(program):
            raise TypeError('Task program must be callable')
        selected = self.session.env_ids if env_ids is None else self.session.for_envs(env_ids).env_ids
        records = [self.executions[env] for env in selected if env in self.executions]
        if any(record.state not in ('completed', 'waiting_input', 'suspended') for record in records):
            raise RuntimeError('A task program is still running')
        if any(record.state == 'suspended' for record in records):
            raise RuntimeError('Reset suspended environments before starting a new program')
        self.program = program
        self.manual_async = False
        for env in selected:
            self._spawn(env)
        self.changed.set()

    def start_from_console(self, program, env_ids=None):
        return asyncio.run_coroutine_threadsafe(self.start(program, env_ids), self.loop).result()

    def _ready_actions(self):
        """Only independent env-local trajectories can cross a calculation.

        A batch waiting for an interaction still needs the global barrier. Never
        start an empty physics tick to fill a planning gap.
        """
        if not self.asynchronous or not getattr(self.session, 'consume_ready_actions', False):
            return []
        if self.events or self.manual_async or self.console.state != 'idle':
            return []
        from roboevolve.observation import Observation
        obs = self.interpreter.observation
        # Remote/lazy observations resolve fields by revision and cannot outlive a step.
        if type(obs) is not Observation or obs._manager is not None or obs._providers:
            return []
        waiting = []
        for env, record in self.executions.items():
            if record.state == 'waiting_step':
                cmd = record.command
                if isinstance(cmd, ActionCommand):
                    if cmd.envs != (env,) or cmd.set_state:
                        return []
                elif not isinstance(cmd, Wait):
                    return []
                waiting.append(record)
        return waiting if any(isinstance(r.command, ActionCommand) for r in waiting) else []

    async def _round(self, waiting, *, one_step=False):
        commands = self.events
        self.events = []
        commands += [record.command for record in waiting]
        completed = list(waiting)
        if self.asynchronous:
            def duration(command):
                if isinstance(command, ActionCommand):
                    return command.duration
                if isinstance(command, Wait):
                    return command.steps
                return 0 if isinstance(command, (Pause, Reset, UpdateResetState, SetBackground, DrawFrames, CreateScene, PlaceScene, Sync, CameraRequest)) else 1
            durations = [duration(command) for command in commands]
            steps = (max(durations, default=0) if any(isinstance(c, Sync) for c in commands)
                     else min(durations, default=0))
            if one_step:
                steps = min(steps, 1)
            emitted, completed = [], []
            record_by_command = {id(record.command): record for record in waiting}
            for command in commands:
                record = record_by_command.get(id(command))
                length = duration(command)
                if length > steps:
                    if steps:
                        emitted.append(slice_action(command, 0, steps) if isinstance(command, ActionCommand)
                                       else Wait(steps))
                    if record is not None:
                        record.command = (slice_action(command, steps, length) if isinstance(command, ActionCommand)
                                          and steps else Wait(length - steps) if isinstance(command, Wait) else command)
                else:
                    emitted.append(command)
                    if record is not None:
                        completed.append(record)
            commands = emitted
        # Merge frame events so one draw does not erase another env's frames.
        frames = [c for c in commands if isinstance(c, DrawFrames)]
        if frames:
            import torch
            commands = [c for c in commands if not isinstance(c, DrawFrames)]
            commands.insert(0, DrawFrames(torch.cat([c.poses for c in frames]),
                tuple(f'{label}_{i}' for i, c in enumerate(frames) for label in c.labels),
                frames[0].size, frame_env_ids=tuple(env for c in frames for env in c.frame_env_ids)))
        pauses = [c for c in commands if isinstance(c, Pause)]
        if pauses:
            commands = [c for c in commands if not isinstance(c, Pause)]
            commands.insert(1 if frames else 0, Pause('; '.join(dict.fromkeys(c.metadata['reason'] for c in pauses))))
        actions = {}
        interactions = []
        for command in commands:
            if isinstance(command, ActionCommand):
                actions.setdefault((command.world, command.robot_name), []).append(command)
            else:
                interactions.append(command)
        commands = interactions + [compose_actions(group) for group in actions.values()]
        if commands:
            self.published.clear()
            try:
                self.interpreter.observation = await asyncio.to_thread(self.submit, CommandBatch(commands))
            finally:
                self.published.set()
        for record in completed:
            record.state = 'running'
            if record.reply is not None and not record.reply.done():
                observation = self.interpreter.observation
                results = observation.metadata.get('command_results', ())
                if results:
                    index = next((i for i, command in enumerate(commands) if command is record.command), None)
                    if index is not None and results[index]:
                        # Share all Tensor data/permissions, customize only the
                        # result metadata of this interaction in the round.
                        observation = observation.with_metadata(results[index])
                record.reply.set_result(observation)

    async def run(self, *, program=None, controller=None, on_suspended=None):
        self.loop, self.thread = asyncio.get_running_loop(), get_ident()
        self.session._call_handler = self.dispatch
        self.session._scheduler = self
        control = None
        try:
            if program is not None:
                await self.start(program)
            if controller is not None:
                self.manual_async = self.asynchronous
                control = asyncio.create_task(asyncio.to_thread(controller,
                    self.session.for_envs(self.session.env_ids), **self.session.arguments))
                control.add_done_callback(lambda _: self.changed.set())
            recovery_started = False
            while True:
                self.changed.clear()
                if self.error is not None:
                    raise self.error
                if control is not None and control.done():
                    control.result()
                    break
                records = list(self.executions.values()) + [self.console]
                if any(r.state == 'running' for r in records):
                    ready = self._ready_actions() if control is None else []
                    if ready:
                        await self._round(ready, one_step=True)
                        self.session.overlap_steps += 1
                        continue
                    await self.changed.wait()
                    continue
                busy = any(r.state == 'waiting_step' for r in self.executions.values())
                if control is not None and self.asynchronous and not busy:
                    self.manual_async = True
                if self.draining and not busy and self.console_waiter is not None and not self.console_waiter.done():
                    self.console_waiter.set_result(None)
                    self.draining = False
                if self.manual_async:
                    ready = self.ready_envs()
                    if self.console_waiter is not None and not self.console_waiter.done():
                        suspended = any(r.state == 'suspended' for r in self.executions.values())
                        if (not self.draining and (ready or suspended)) or (self.draining and not busy):
                            self.console_waiter.set_result(None)
                            self.draining = False
                    # An unfilled env waits for another console operation. Pure
                    # Python/inspection cannot accidentally advance the remainder.
                    if ready and not self.draining and self.console.state != 'waiting_step' and not self.events:
                        await self.changed.wait()
                        continue
                # All task calculations have reached their next command or a
                # terminal state. Drain any remaining calculations at this barrier.
                if not self.calculations.idle:
                    await self.calculations.drain()
                waiting = [r for r in records if r.state == 'waiting_step']
                if waiting or self.events:
                    await self._round(waiting)
                    continue
                if control is None:
                    suspended = any(r.state == 'suspended' for r in records)
                    if suspended and on_suspended is not None and not recovery_started:
                        recovery_started = True
                        control = asyncio.create_task(asyncio.to_thread(on_suspended,
                            self.session.for_envs(self.session.env_ids), **self.session.arguments))
                        control.add_done_callback(lambda _: self.changed.set())
                    else:
                        break
                await self.changed.wait()
            if any(r.state == 'suspended' for r in self.executions.values()):
                self.interpreter.status = 'suspended'
            else:
                # A collection may contain failed envs alongside completed
                # envs; the batch itself reached its terminal barrier. The
                # per-env state/error fields carry the failure classification.
                self.interpreter.status = 'completed'
            self.interpreter.session_result = self.snapshot()
            return self.interpreter.session_result
        except BaseException as exc:
            self.interpreter.session_result = self.snapshot(interrupted=True)
            exc.session_result = self.interpreter.session_result
            raise
        finally:
            tasks = [r.task for r in self.executions.values() if r.task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.calculations.close()
            if control is not None and not control.done():
                control.cancel()
                await asyncio.gather(control, return_exceptions=True)
            self.session._scheduler = None
            self.session._call_handler = None
            self.closed = True


