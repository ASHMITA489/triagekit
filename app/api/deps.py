"""Shared FastAPI dependencies: the triage service, worker, DB session and paste rate limit."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.core.processing import TriageService, Worker
from app.workspace import WorkspaceConfig


def get_service(request: Request) -> TriageService:
    return request.app.state.service


def get_worker(request: Request) -> Worker:
    return request.app.state.worker


def get_session(service: TriageService = Depends(get_service)) -> Iterator[Session]:
    with service.sessions() as s:
        yield s


def resolve_workspace(service: TriageService, name: str) -> WorkspaceConfig:
    try:
        return service.workspace(name)
    except FileNotFoundError:
        raise HTTPException(404, f"unknown workspace '{name}'") from None


class SlidingWindowLimiter:
    """In-memory per-client limit for the public paste box (demo protection, not security)."""

    def __init__(self, max_calls: int, window_s: float = 60.0) -> None:
        self.max_calls = max_calls
        self.window_s = window_s
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            calls = self._calls[key]
            while calls and now - calls[0] > self.window_s:
                calls.popleft()
            if len(calls) >= self.max_calls:
                retry = int(self.window_s - (now - calls[0])) + 1
                raise HTTPException(
                    429, "too many pasted tickets, try again shortly",
                    headers={"Retry-After": str(retry)},
                )
            calls.append(now)


def default_paste_limiter() -> SlidingWindowLimiter:
    return SlidingWindowLimiter(int(os.getenv("PASTE_RATE_PER_MIN", "10")))


def limit_paste(request: Request) -> None:
    limiter: SlidingWindowLimiter = request.app.state.paste_limiter  # one per app
    limiter.check(request.client.host if request.client else "unknown")
