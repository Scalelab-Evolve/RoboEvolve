"""Opt-in camera cadence for fixed-length action chunks."""

from concurrent.futures import Future
from math import isfinite
from time import perf_counter


class ChunkCameraSchedule:
    """Schedule the last few control steps per fixed environment group.

    The owner must use the same zero-based step and offsets for action dispatch.
    This helper never advances physics, modifies actions or suppresses task checks.
    """

    def __init__(self, num_envs, batch_size, horizon, tail, *, stagger=False):
        if any(type(k) is not int or k < 1 for k in (num_envs, batch_size, horizon, tail)) or tail > horizon:
            raise ValueError("Expected positive sizes and tail <= horizon")
        self.horizon = horizon
        self.tail = tail
        groups = [tuple(range(i, min(i + batch_size, num_envs))) for i in range(0, num_envs, batch_size)]
        self.groups = tuple((rows, i * horizon // len(groups) if stagger else 0)
                            for i, rows in enumerate(groups))

    def due(self, step):
        """Return complete batches in rotating order to share the latency budget."""
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative control step")
        active = [rows for rows, offset in self.groups
                  if (step + offset) % self.horizon >= self.horizon - self.tail]
        if not active:
            return ()
        first = step % len(active)
        return tuple(active[first:] + active[:first])

    def submit(self, sensors, names, step, *, deadline_ms=250.0):
        """Map row tuples to futures of (elapsed_ms, CPU images or None).

        All batches due at this step share one wall-clock start. Backpressure
        counts toward the deadline. Late images never reach the caller.
        """
        if not isfinite(deadline_ms) or deadline_ms <= 0:
            raise ValueError("deadline_ms must be positive and finite")
        names = tuple(names)
        requests = {}
        start = perf_counter()
        for rows in self.due(step):
            ready = Future()
            requests[rows] = ready
            elapsed = (perf_counter() - start) * 1000
            if elapsed >= deadline_ms:
                ready.set_result((elapsed, None))
                continue

            def finish(future, ready=ready):
                if not ready.set_running_or_notify_cancel():
                    return
                try:
                    images = future.result()
                    elapsed = (perf_counter() - start) * 1000
                    ready.set_result((elapsed, images if elapsed <= deadline_ms else None))
                except BaseException as error:
                    ready.set_exception(error)

            frame = sensors.submit_rgb(names, env_ids=rows)
            if frame is None:
                raise RuntimeError("Chunk cameras require pipeline-enabled OVRTX RGB sensors")
            frame.add_done_callback(finish)
        return requests
