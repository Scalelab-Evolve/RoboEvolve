"""Bound the number of in-flight render requests for unpaced state replay."""

from collections import deque
from concurrent.futures import Future
from math import isfinite
from time import perf_counter


class ReplayWindow:
    """Single producer with bounded render submissions and optional read-ahead.

    Learn the cost of a frame with one request first. Overlap engines only
    when measured latency leaves room for another frame on the same device.
    Backpressure counts toward replay wall time. Returned latency includes
    the entire submit call, engine acquisition, rendering and output copy.
    """

    def __init__(self, engines: int, deadline_ms: float = 250.0):
        if engines < 1 or not isfinite(deadline_ms) or deadline_ms <= 0:
            raise ValueError("Expected at least one engine and a positive deadline")
        self.engines = engines
        self.deadline_ms = deadline_ms
        self.limit = 1
        self.pending = deque()

    def _collect(self):
        elapsed, result = self.pending.popleft().result()
        if elapsed >= 0.85 * self.deadline_ms:
            self.limit = max(1, self.limit - 1)
        elif elapsed * (self.limit + 1) < 0.85 * self.deadline_ms:
            self.limit = min(self.engines, self.limit + 1)
        return elapsed, result

    def run(self, states, submit, *, read_ahead=False):
        """Yield ordered (ms, output) pairs. Expired outputs are discarded.

        Pass a lazy iterable of frames and a submit(frame) returning a Future
        whose result owns the pixels. Enable read_ahead for independent saved
        frames to overlap one file read with the previous GPU request.
        """
        states = iter(states)
        sentinel = object()
        try:
            while True:
                if read_ahead:
                    frame = next(states, sentinel)
                while self.pending and (len(self.pending) >= self.limit or self.pending[0].done()):
                    yield self._collect()
                if not read_ahead:
                    frame = next(states, sentinel)
                if frame is sentinel:
                    break
                ready = Future()
                start = perf_counter()

                def complete(future, ready=ready, start=start):
                    try:
                        value = future.result()
                        elapsed = (perf_counter() - start) * 1000
                        ready.set_result((elapsed, value if elapsed <= self.deadline_ms else None))
                    except BaseException as exc:
                        ready.set_exception(exc)

                submit(frame).add_done_callback(complete)
                self.pending.append(ready)
            while self.pending:
                yield self._collect()
        finally:
            while self.pending:
                self.pending.popleft().exception()
