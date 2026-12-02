"""In-memory sliding-window rate limiter. Per process: run one worker or use Redis to scale."""

import threading
import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    def __init__(self, limit_per_minute: int, window_seconds: float = 60.0):
        self._limit = limit_per_minute
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_id: str) -> tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        if self._limit == 0:
            return True, 0.0
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client_id]
            while hits and now - hits[0] >= self._window:
                hits.popleft()
            if len(hits) >= self._limit:
                return False, max(0.0, self._window - (now - hits[0]))
            hits.append(now)
            return True, 0.0
