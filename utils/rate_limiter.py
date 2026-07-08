"""
Async token-bucket rate limiter.
One limiter per domain so we respect per-domain politeness.
"""

import asyncio
import time
from collections import defaultdict

from utils.logger import get_logger

logger = get_logger(__name__)


class AsyncTokenBucket:
    """Token-bucket: allows `rate` tokens per second with a burst cap of `capacity`."""

    def __init__(self, rate: float, capacity: float | None = None) -> None:
        self._rate = rate
        self._capacity = capacity or rate * 2
        self._tokens = self._capacity
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
                self._last_refill = now

                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return

                wait = (tokens - self._tokens) / self._rate
                await asyncio.sleep(wait)


class DomainRateLimiter:
    """
    Keeps one AsyncTokenBucket per domain so multiple agents sharing this
    instance all respect the same per-domain rate.
    """

    def __init__(self, default_rate: float = 2.0) -> None:
        self._default_rate = default_rate
        self._buckets: dict[str, AsyncTokenBucket] = defaultdict(
            lambda: AsyncTokenBucket(rate=self._default_rate)
        )

    def set_rate(self, domain: str, rate: float) -> None:
        self._buckets[domain] = AsyncTokenBucket(rate=rate)

    async def acquire(self, domain: str) -> None:
        await self._buckets[domain].acquire()

    @staticmethod
    def domain_from_url(url: str) -> str:
        from urllib.parse import urlparse
        return urlparse(url).netloc or url
