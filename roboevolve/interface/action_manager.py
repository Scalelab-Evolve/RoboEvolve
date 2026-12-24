"""World addressed action and interaction dispatch."""
from __future__ import annotations

from dataclasses import dataclass


from collections import deque
from collections.abc import Iterable, Mapping
from threading import RLock
from typing import Any, Callable

from roboevolve.utils.indexing import select_env_ids

from roboevolve.interface.action import ActionCommand


@dataclass
class ActionManagerCfg:
    """Command router configuration; World bindings are runtime dependencies."""


class ActionManager:
    """Route addressed commands to the process-local World managers.

    A command is queued at the public boundary and consumed only at a physics
    step boundary.  The manager owns the duration cursor, so a command's first
    tensor dimension is the only timing contract.
    """

    def __init__(self, cfg: ActionManagerCfg | None = None, *, world: Any | None = None) -> None:
        self.cfg = cfg if cfg is not None else ActionManagerCfg()
        # ActionManager is a Runtime-scoped router.  It may be constructed
        # before any World exists and then receive World registrations during
        # the World lifecycle.
        self._worlds: dict[str, Any] = {}
        self._remote_env_nums: dict[str, int] = {}
        self._remote_submitters: dict[str, Callable[[ActionCommand], Any]] = {}
        self._remote_interaction_submitters: dict[str, Callable[[Any], Any]] = {}
        self._pending: dict[str, tuple[ActionCommand, ...]] = {}
        self._active: dict[str, tuple[tuple[ActionCommand, ...], int]] = {}
        self._interactions: dict[str, deque[Any]] = {}
        self._lock = RLock()
        if world is not None:
            self.register_world(world)

    @property
    def world_ids(self) -> tuple[str, ...]:
        with self._lock:
            remote_ids = tuple(
                world_id for world_id in self._remote_submitters
                if world_id not in self._worlds
            )
            return tuple((*self._worlds, *remote_ids))

    def register_world(self, world: Any) -> None:
        world_id = world.world_id
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("ActionManager requires a World with a non-empty world_id")
        with self._lock:
            if world_id in self._worlds and self._worlds[world_id] is not world:
                raise ValueError(f"World {world_id!r} is already registered")
            self._worlds[world_id] = world

    def register_remote_world(
        self,
        *,
        world_id: str,
        env_nums: int,
        submitter: Callable[[ActionCommand], Any],
        interaction_submitter: Callable[[Any], Any] | None = None,
    ) -> None:
        """Register a transport-backed World without native handles."""
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("world_id must be a non-empty string")
        if isinstance(env_nums, bool) or not isinstance(env_nums, int) or env_nums < 1:
            raise ValueError("env_nums must be an integer >= 1")
        if not callable(submitter):
            raise TypeError("submitter must be callable")
        with self._lock:
            if world_id in self._worlds or world_id in self._remote_submitters:
                raise ValueError(f"World {world_id!r} is already registered")
            self._remote_env_nums[world_id] = env_nums
            self._remote_submitters[world_id] = submitter
            if interaction_submitter is not None:
                if not callable(interaction_submitter):
                    raise TypeError("interaction_submitter must be callable")
                self._remote_interaction_submitters[world_id] = interaction_submitter

    def get_world(self, world_id: str) -> Any:
        with self._lock:
            try:
                return self._worlds[world_id]
            except KeyError as exc:
                raise KeyError(f"Unknown World {world_id!r}") from exc

    def _env_nums(self, world_id: str) -> int:
        world = self._worlds.get(world_id)
        if world is not None:
            return int(world.cfg.scene.num_envs)
        try:
            return self._remote_env_nums[world_id]
        except KeyError as exc:
            raise KeyError(f"Unknown World {world_id!r}") from exc

    def _validate_command(self, command: ActionCommand) -> None:
        if not isinstance(command, ActionCommand):
            raise TypeError("ActionManager.submit expects an ActionCommand")
        select_env_ids(command.envs, self._env_nums(command.world))

    def submit(self, command: ActionCommand) -> ActionCommand:
        with self._lock:
            self._validate_command(command)
            submitter = self._remote_submitters.get(command.world)
            if submitter is None:
                self._pending[command.world] = (command,)
            else:
                # Transport-backed worlds own their native queue.  The
                # callback only enqueues there; it never advances physics.
                submitter(command)
        return command

    def submit_many(
        self,
        commands: Mapping[str, ActionCommand] | Iterable[ActionCommand],
    ) -> tuple[ActionCommand, ...]:
        """Atomically queue addressed commands for multiple Worlds.

        Validation completes for every command before any pending signal is
        changed. Native managers are not called here; each registered World
        consumes its bucket at its own safe step boundary. This is an atomic
        enqueue, not a physics synchronization barrier.
        """
        if isinstance(commands, Mapping):
            values = tuple(commands.values())
            keys = tuple(commands)
            if any(not isinstance(command, ActionCommand) for command in values):
                raise TypeError("submit_many expects ActionCommand values")
            if any(key != command.world for key, command in zip(keys, values)):
                raise ValueError("submit_many mapping keys must match command.world")
        else:
            values = tuple(commands)
        if not values:
            return ()
        if any(not isinstance(command, ActionCommand) for command in values):
            raise TypeError("submit_many expects ActionCommand values")
        batches = {}
        with self._lock:
            for command in values:
                self._validate_command(command)
                batch = batches.setdefault(command.world, {})
                if command.robot_name in batch:
                    raise ValueError("Batch actions must be composed per robot")
                if batch and command.world in self._remote_submitters:
                    raise ValueError("Remote multi-robot commands require a Runtime CommandBatch")
                batch[command.robot_name] = command
            for world, batch in batches.items():
                submitter = self._remote_submitters.get(world)
                if submitter is None:
                    self._pending[world] = tuple(batch.values())
                else:
                    submitter(next(iter(batch.values())))
        return values

    def begin_step(self, world_id: str) -> None:
        if world_id in self._remote_submitters:
            return
        self.get_world(world_id)
        with self._lock:
            pending = self._pending.pop(world_id, None)
            if pending is not None:
                self._active[world_id] = (pending, 0)

    def apply(self, *, world_id: str, substep: int = 0) -> None:
        if world_id in self._remote_submitters:
            return
        world = self.get_world(world_id)
        with self._lock:
            active = self._active.get(world_id)
        if active is None:
            return
        commands, cursor = active
        index = cursor + substep
        robot_manager = world.robot_manager
        if robot_manager is None:
            raise RuntimeError(f"World {world_id!r} has no RobotManager")
        for command in commands:
            if index < command.duration:
                robot_manager.apply_action(command, substep=index)

    def finish_step(self, world_id: str, count: int) -> None:
        if world_id in self._remote_submitters:
            return
        self.get_world(world_id)
        with self._lock:
            active = self._active.get(world_id)
            if active is None:
                return
            commands, cursor = active
            cursor += count
            if all(cursor >= command.duration for command in commands):
                self._active.pop(world_id, None)
            else:
                self._active[world_id] = (commands, cursor)

    def submit_interaction(self, world_id: str, interaction: Any) -> Any:
        remote_submitter = self._remote_interaction_submitters.get(world_id)
        if remote_submitter is not None:
            remote_submitter(interaction)
            return interaction
        self.get_world(world_id)
        with self._lock:
            self._interactions.setdefault(world_id, deque()).append(interaction)
        return interaction

    def drain_interactions(self, world_id: str) -> tuple[Any, ...]:
        self.get_world(world_id)
        with self._lock:
            queue = self._interactions.setdefault(world_id, deque())
            values = tuple(queue)
            queue.clear()
        return values

    def apply_interaction(self, *, world_id: str, interaction: Any) -> bool:
        """Apply one interaction to managers owned by the selected World.

        The ``world_id`` exists only at this cross-World routing boundary;
        local Actor/Robot/Sensor managers receive the interaction alone.
        """
        world = self.get_world(world_id)
        handled = False
        for manager in (
            world.actor_manager,
            world.robot_manager,
            world.sensor_manager,
        ):
            if manager is None:
                continue
            if manager.apply_interaction(interaction):
                handled = True
        return handled

    def reset_world(self, world_id: str) -> None:
        self.get_world(world_id)
        with self._lock:
            self._pending.pop(world_id, None)
            self._active.pop(world_id, None)
            self._interactions.setdefault(world_id, deque()).clear()

    def unregister_world(self, world_id: str):
        if world_id in self._remote_submitters:
            with self._lock:
                self._remote_submitters.pop(world_id, None)
                self._remote_interaction_submitters.pop(world_id, None)
                self._remote_env_nums.pop(world_id, None)
            return None
        self.get_world(world_id)
        with self._lock:
            self._pending.pop(world_id, None)
            self._active.pop(world_id, None)
            self._interactions.pop(world_id, None)
            return self._worlds.pop(world_id)

    def close(self) -> None:
        """Release all registrations owned by this Runtime-level router."""
        with self._lock:
            self._pending.clear()
            self._active.clear()
            self._interactions.clear()
            self._remote_submitters.clear()
            self._remote_interaction_submitters.clear()
            self._remote_env_nums.clear()
            self._worlds.clear()


__all__ = ["ActionManager"]
