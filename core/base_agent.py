"""
Abstract base class for all pipeline agents.

Subclasses must implement `run(state)` — every other concern
(logging, timing, error isolation, stats) is handled here.
"""

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)


class BaseAgent(ABC):
    """
    Contract:
      - __init__ receives agent-specific deps (settings, clients, etc.)
      - `run(state)` is the public entry-point called by the pipeline
      - `execute(state)` is the internal logic that subclasses implement
    """

    #: Override in subclasses to give each agent a human-readable name.
    agent_name: str = "unnamed_agent"

    def __init__(self, rate_limiter: DomainRateLimiter | None = None) -> None:
        self._rate_limiter = rate_limiter or DomainRateLimiter()
        self._logger = get_logger(self.__class__.__name__)

    # ── Public entry-point ────────────────────────────────────────────────────

    async def run(self, state: dict[str, Any]) -> dict[str, Any]:
        """
        Wraps `execute` with timing, logging, and error isolation.
        Returns the (possibly updated) state dict.
        """
        self._logger.info(f"[{self.agent_name}] Starting")
        t0 = time.monotonic()

        try:
            updated_state = await self.execute(state)
        except Exception as exc:
            self._logger.exception(f"[{self.agent_name}] Fatal error: {exc}")
            state.setdefault("errors", []).append(
                f"{self.agent_name}: {type(exc).__name__}: {exc}"
            )
            return state

        elapsed = time.monotonic() - t0
        self._logger.info(f"[{self.agent_name}] Done in {elapsed:.2f}s")
        return updated_state

    # ── Subclass interface ────────────────────────────────────────────────────

    @abstractmethod
    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        """Core logic. Must return the updated state dict."""
        ...

    # ── Shared helpers ────────────────────────────────────────────────────────

    async def _rate_limited_get(
        self,
        client,
        url: str,
        *,
        timeout: int = 30,
        headers: dict | None = None,
    ):
        """Acquire a rate-limit token for the domain, then fire the request."""
        from utils.helpers import normalize_url
        from urllib.parse import urlparse

        domain = urlparse(url).netloc
        await self._rate_limiter.acquire(domain)
        return await client.get(url, timeout=timeout, headers=headers or {})

    async def _gather_with_semaphore(
        self,
        coros: list,
        max_concurrent: int = 10,
    ) -> list[Any]:
        """Run coroutines with bounded concurrency."""
        semaphore = asyncio.Semaphore(max_concurrent)

        async def _bounded(coro):
            async with semaphore:
                return await coro

        return await asyncio.gather(*[_bounded(c) for c in coros], return_exceptions=True)
