"""Latest-wins scheduler: one worker, one pending slot, never interrupts a running job."""
from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from .snapshot import InputSnapshot

R = TypeVar("R")


class LatestWinsScheduler(Generic[R]):
    """Processes snapshots to completion, one at a time.

    * A running job is NEVER cancelled -> no cancellation states to manage.
    * While a job runs, newer snapshots overwrite a single pending slot, so the
      intermediate ones are coalesced away -> at most 1 running + 1 pending
      (R7: one active inference).
    * When a job finishes, its result is delivered only if its snapshot is
      still the latest (`is_current`); otherwise it is dropped (FR-11, R3).

    `process` must not block the event loop. If it runs in-process CPU/GPU
    inference (not an HTTP call), wrap it with `asyncio.to_thread`, otherwise
    the debounce timers stall while the model runs.
    """

    def __init__(
        self,
        process: Callable[[InputSnapshot], Awaitable[R]],
        is_current: Callable[[int], bool],
        on_result: Callable[[InputSnapshot, R], None],
        on_error: Callable[[InputSnapshot, Exception], None] | None = None,
        on_stale: Callable[[InputSnapshot, R], None] | None = None,
    ) -> None:
        self._process = process
        self._is_current = is_current
        self._on_result = on_result
        self._on_error = on_error
        self._on_stale = on_stale  # hook to count wasted work (in-memory metrics)
        self._pending: InputSnapshot | None = None
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    def submit(self, snapshot: InputSnapshot) -> None:
        self._pending = snapshot  # overwrites an older pending snapshot
        self._wake.set()

    async def aclose(self) -> None:
        self._pending = None  # NFR-03: purge
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run(self) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            snapshot, self._pending = self._pending, None
            if snapshot is None:
                continue
            try:
                result = await self._process(snapshot)
            except Exception as exc:  # keep the worker alive whatever happens
                if self._on_error is not None and self._is_current(snapshot.id):
                    self._on_error(snapshot, exc)
                continue
            if self._is_current(snapshot.id):
                self._on_result(snapshot, result)
            elif self._on_stale is not None:
                self._on_stale(snapshot, result)