"""Text updates -> debounce -> dedupe -> version -> validate -> snapshot -> scheduler."""
from __future__ import annotations

import itertools
import time
from collections.abc import Callable

from .input_debouncing import Debouncer
from .input_validation import MAX_CHARS, MIN_WORDS, ValidationResult, normalize, validate
from .snapshot import InputSnapshot


class InputPipeline:

    def __init__(
            
        self,
        submit_snapshot: Callable[[InputSnapshot], None],
        *,
        debounce_s: float,
        on_invalid: Callable[[int, ValidationResult], None] | None = None,
        min_words: int = MIN_WORDS,
        max_chars: int = MAX_CHARS,

    ) -> None:
        self._submit_snapshot = submit_snapshot
        self._on_invalid = on_invalid
        self._min_words = min_words
        self._max_chars = max_chars
        self._ids = itertools.count(1)
        self._latest_id = 0
        self._last_key: str | None = None
        self._debouncer = Debouncer(debounce_s, self._on_settled)

    @property
    def latest_id(self) -> int:
        return self._latest_id

    def is_current(self, snapshot_id: int) -> bool:
        return snapshot_id == self._latest_id

    def submit_text(self, text: str) -> None:
        """Call on every text change; cheap and non-blocking."""
        self._debouncer.submit(text)

    def flush(self) -> None:
        self._debouncer.flush()

    def close(self) -> None:
        self._debouncer.close()
        self._last_key = None

    def _on_settled(self, text: str) -> None:
        key = normalize(text)

        if key == self._last_key:
            return  # nothing changed: results already shown stay valid
        
        self._last_key = key

        # Every settled change gets a new id, valid or not. If it were assigned
        # only to valid input, deleting text down to 3 words would leave the
        # old suggestions "current" for text that no longer exists.
        snapshot_id = next(self._ids)
        self._latest_id = snapshot_id

        result = validate(text, min_words=self._min_words, max_chars=self._max_chars)

        if not result.valid:
            if self._on_invalid is not None:
                self._on_invalid(snapshot_id, result)
            return
        
        self._submit_snapshot(InputSnapshot(snapshot_id, text, time.monotonic()))