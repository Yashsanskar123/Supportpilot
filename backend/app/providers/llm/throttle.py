"""Client-side pacing + 429 recovery for an LLM provider.

Used by evaluation, which fires 3-4 calls per question back to back and would otherwise hit the provider's
per-minute limits. Two layers:

  * Proactive: a sliding 60 s window over requests and (estimated, then actual) tokens. A call that would
    exceed either budget sleeps until enough of the window has expired.
  * Reactive: on a 429 the call waits for the provider's retry-after (or exponential backoff + jitter) and
    retries. A per-DAY quota is not retried: waiting a minute cannot fix it, so it is raised immediately.

Time spent waiting is tracked in ``waited_s`` so callers can exclude it from latency measurements.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from collections.abc import Callable

from app.core.exceptions import RateLimitError
from app.providers.llm.base import LLMMessage, LLMProvider, LLMResponse

logger = logging.getLogger(__name__)
WINDOW_S = 60.0


def estimate_tokens(messages: list[LLMMessage], max_tokens: int) -> int:
    """Deliberately rough (~3.5 chars/token) and slightly pessimistic; real usage replaces it after the call."""
    prompt = sum(len(m.content) for m in messages) / 3.5 + 8 * len(messages)
    return int(prompt + max_tokens * 0.5)


class ThrottledLLM(LLMProvider):
    def __init__(
        self,
        inner: LLMProvider,
        *,
        rpm: int = 0,
        tpm: int = 0,
        max_retries: int = 6,
        base_backoff_s: float = 2.0,
        max_single_wait_s: float = 180.0,
        on_wait: Callable[[float, str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.inner = inner
        self.name = inner.name
        self.model = inner.model
        self.rpm, self.tpm = rpm, tpm
        self.max_retries, self.base_backoff_s, self.max_single_wait_s = max_retries, base_backoff_s, max_single_wait_s
        self.on_wait = on_wait
        self._clock, self._sleep = clock, sleep
        self._events: deque[list[float]] = deque()  # [timestamp, tokens]
        self._lock = threading.Lock()
        self.waited_s = 0.0
        self.rate_limit_retries = 0
        self.unrecovered: RateLimitError | None = None  # last 429 that was NOT recovered (see runner)

    # ------------------------------------------------------------------ pacing
    def _wait_needed(self, now: float, est: int) -> float:
        while self._events and now - self._events[0][0] >= WINDOW_S:
            self._events.popleft()
        if not self._events:
            return 0.0  # an empty window always admits a call, even one larger than the TPM budget
        n, used = len(self._events), sum(e[1] for e in self._events)
        fits_rpm = self.rpm <= 0 or n < self.rpm
        fits_tpm = self.tpm <= 0 or used + est <= self.tpm
        if fits_rpm and fits_tpm:
            return 0.0
        # Find how long until enough old events expire for the call to fit.
        for dropped, ev in enumerate(self._events, start=1):
            n_after, used_after = n - dropped, used - sum(e[1] for e in list(self._events)[:dropped])
            if (self.rpm <= 0 or n_after < self.rpm) and (self.tpm <= 0 or used_after + est <= self.tpm):
                return max(ev[0] + WINDOW_S - now, 0.0) + 0.05
        return max(self._events[-1][0] + WINDOW_S - now, 0.0) + 0.05

    def _pause(self, seconds: float, reason: str) -> None:
        if seconds <= 0:
            return
        logger.info("LLM throttle: waiting %.1fs (%s)", seconds, reason)
        if self.on_wait:
            self.on_wait(seconds, reason)
        self._sleep(seconds)
        self.waited_s += seconds

    def _acquire(self, est: int) -> list[float]:
        while True:
            with self._lock:
                wait = self._wait_needed(self._clock(), est)
                if wait <= 0:
                    entry = [self._clock(), float(est)]
                    self._events.append(entry)
                    return entry
            self._pause(wait, "staying under the provider's per-minute limits")

    # ------------------------------------------------------------------ provider interface
    def _complete(self, messages, *, json_mode, max_tokens, temperature) -> LLMResponse:
        est = estimate_tokens(messages, max_tokens)
        attempt = 0
        while True:
            entry = self._acquire(est)
            try:
                response = self.inner._complete(
                    messages, json_mode=json_mode, max_tokens=max_tokens, temperature=temperature
                )
            except RateLimitError as exc:
                wait = exc.retry_after if exc.retry_after else self.base_backoff_s * (2**attempt)
                wait += random.uniform(0.0, 1.0)
                if exc.daily_limit or attempt >= self.max_retries or wait > self.max_single_wait_s:
                    self.unrecovered = exc
                    raise
                attempt += 1
                self.rate_limit_retries += 1
                self._pause(wait, f"provider returned 429 (retry {attempt}/{self.max_retries})")
                continue
            if response.usage:
                entry[1] = float(response.usage.total)  # replace the estimate with what was really used
            return response
