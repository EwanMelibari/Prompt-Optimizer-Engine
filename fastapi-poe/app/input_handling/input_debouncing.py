"""Trailing-edge debouncer built on loop.call_later (event-driven, no polling)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable


class Debouncer:

    """Calls `callback(text)` once, `delay_s` after the last `submit`.

    Must be created and used inside the event loop's thread. If the producer
    lives in another thread, hand updates over with
    `loop.call_soon_threadsafe(debouncer.submit, text)`.
    """

    def __init__(
        self,
        delay_s: float,
        callback: Callable[[str], None],
        loop: asyncio.AbstractEventLoop | None = None,

    ) -> None:
        
        if delay_s <= 0:
            raise ValueError("delay_s must be positive")
        
        self._delay = delay_s
        self._callback = callback
        self._loop = loop or asyncio.get_running_loop()
        self._text: str | None = None
        self._handle: asyncio.TimerHandle | None = None

    def submit(self, text: str) -> None:

        """O(1) and non-blocking: safe to call on every keystroke."""

        self._text = text

        if self._handle is not None:
            self._handle.cancel()

        self._handle = self._loop.call_later(self._delay, self._fire)

    def flush(self) -> None:

        """Fire now (explicit user trigger) if there is pending text."""

        if self._text is not None:
            self._fire()

    def close(self) -> None:

        if self._handle is not None:
            self._handle.cancel()

        self._handle = None
        self._text = None  # NFR-03: purge the buffer

    def _fire(self) -> None:

        if self._handle is not None:
            self._handle.cancel()  # no-op if the timer is what called us
            self._handle = None

        text, self._text = self._text, None

        if text is not None:
            self._callback(text)