"""The immutable unit of work that travels through the engine."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class InputSnapshot:
    """A debounced, validated prompt text frozen at one point in time.

    `id` is a per-session monotonic integer. It is the only thing the result
    selection step needs: a result is displayable iff its snapshot id is still
    the latest one. Frozen, so no stage can mutate what another stage reads.
    """

    id: int
    text: str
    created_at: float  # time.monotonic() when the snapshot was cut