"""Per-provider throttle: bounded concurrency plus a minimum spacing between request starts.

Retries with backoff on 429/5xx are handled by the OpenAI SDK (max_retries); this only keeps
us under the free-tier requests-per-minute so we hit 429s less often.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class RateLimiter:
    def __init__(
        self,
        rpm: int,
        max_concurrency: int = 1,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm <= 0 or max_concurrency <= 0:
            raise ValueError("rpm and max_concurrency must be positive")
        self.interval = 60.0 / rpm
        self._sem = threading.BoundedSemaphore(max_concurrency)
        self._lock = threading.Lock()
        self._next_start = 0.0
        self._clock = clock
        self._sleep = sleep

    def _reserve(self) -> float:
        """Claim the next start slot; return how long to wait for it."""
        with self._lock:
            now = self._clock()
            start = max(now, self._next_start)
            self._next_start = start + self.interval
            return start - now

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._sem:
            wait = self._reserve()
            if wait > 0:
                self._sleep(wait)
            yield
