"""Timeouts for LLM requests, learned from how long the server normally takes."""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .errors import LLMUnavailable

log = logging.getLogger(__name__)

# Progress-based timeouts. A request is only abandoned when the server goes quiet
# for much longer than it ever has before: STALL_FACTOR times the longest silence
# seen so far for that kind of wait, and never less than MIN_STALL seconds. Until a
# request of that kind has succeeded there is no stall limit at all, only the
# deadline (if any). Each time the limit cuts a request off it doubles, so a server
# that is merely slower than before is waited for properly on a later attempt.
STALL_FACTOR = 4
MIN_STALL = 60.0


def stall_limit(slowest: float) -> float:
    """Seconds without data after which a wait is abandoned, given the longest silence seen."""
    return max(MIN_STALL, STALL_FACTOR * slowest)


@dataclass
class WaitLimit:
    """Seconds to wait for the next data (None: no limit), and whether that is the
    stall limit rather than the deadline."""
    seconds: float | None
    by_stall: bool


class WaitLimits:
    """How long to wait for a server, learned from the longest silence of each kind of wait."""

    def __init__(self, deadline: Callable[[], float] | None = None):
        """`deadline`, if given, returns the epoch time by which every request must finish."""
        self.deadline = deadline
        self._lock = threading.Lock()
        self._slowest: dict[str, float] = {}  # longest silence seen, per kind of wait

    def limit(self, kind: str) -> WaitLimit:
        """How long the next wait of this kind may take. Raises LLMUnavailable after the deadline."""
        with self._lock:
            slowest = self._slowest.get(kind)
        stall = None if slowest is None else stall_limit(slowest)
        left = None
        if self.deadline is not None:
            left = self.deadline() - time.time()
            if left <= 0:
                raise LLMUnavailable("no time left before the next digest")
        if stall is not None and (left is None or stall < left):
            return WaitLimit(stall, True)
        return WaitLimit(left, False)

    def slowest(self) -> dict[str, float]:
        """The longest silence seen so far for each kind of wait, in seconds (a copy)."""
        with self._lock:
            return dict(self._slowest)

    def observe(self, kind: str, seconds: float) -> None:
        """Learn from a wait that ended with data."""
        with self._lock:
            if seconds > self._slowest.get(kind, 0.0):
                self._slowest[kind] = seconds

    def stalled(self, kind: str, limit: WaitLimit) -> LLMUnavailable:
        """The error to raise when `limit` cut a wait off; a stall limit is doubled for next time."""
        if not limit.by_stall:
            return LLMUnavailable("LLM request stopped: the next digest is due")
        waited = limit.seconds or 0
        with self._lock:  # next time, wait twice as long as the limit that just fired
            self._slowest[kind] = max(self._slowest.get(kind, 0.0), 2 * waited / STALL_FACTOR)
        log.warning("LLM sent nothing for %.1fs (%s); next time waiting up to %.1fs",
                    waited, kind, 2 * waited)
        return LLMUnavailable(f"LLM stopped responding ({kind}, {waited:.0f}s without data)")
