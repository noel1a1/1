"""Calling another company's service: time limits, retries with growing waits, and a fuse.

The fuse (a circuit breaker) stops calls for a while after several failures in a row, so that a
broken service is not hammered and customers are not kept waiting for it.
"""

import random
import threading
import time
from collections.abc import Callable

import httpx

from adrian.integrations.base import IntegrationError

RETRY = {408, 429, 500, 502, 503, 504}


class Unavailable(IntegrationError):
    """The request was never sent, because the service has been failing."""


class Fuse:
    def __init__(self, failures: int = 5, rest: float = 30, clock=time.monotonic):
        self._most, self._rest, self._clock = failures, rest, clock
        self._failed, self._open_until, self._lock = 0, 0.0, threading.Lock()

    def check(self) -> None:
        with self._lock:
            if self._clock() < self._open_until:
                raise Unavailable("the service has been failing, so it was not called")

    def note(self, worked: bool) -> None:
        with self._lock:
            self._failed = 0 if worked else self._failed + 1
            if self._failed >= self._most:
                # After the rest one more failure opens it again at once.
                self._open_until, self._failed = self._clock() + self._rest, self._most - 1


class Caller:
    def __init__(
        self,
        client: httpx.Client,
        attempts: int = 4,
        fuse: Fuse | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._client, self._attempts = client, attempts
        self._fuse, self._sleep = fuse or Fuse(), sleep

    def post(self, url: str, **kwargs) -> httpx.Response:
        """Only for requests that are safe to repeat: reads, or writes with an idempotency key."""
        problem = ""
        for attempt in range(self._attempts):
            self._fuse.check()
            wait = min(8.0, 0.5 * 2**attempt) * random.uniform(0.5, 1.5)  # noqa: S311
            try:
                answer = self._client.post(url, **kwargs)
            except httpx.TransportError as error:
                problem = type(error).__name__
            else:
                if answer.status_code not in RETRY:
                    self._fuse.note(True)
                    return answer
                problem = f"status {answer.status_code}"
                asked = answer.headers.get("retry-after", "")
                if asked.replace(".", "", 1).isdigit():
                    wait = max(wait, min(float(asked), 20.0))
            self._fuse.note(False)
            if attempt + 1 < self._attempts:
                self._sleep(wait)
        raise IntegrationError(f"no answer after {self._attempts} tries: {problem}")
