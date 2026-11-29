from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

MIN_WORDS = 5       # FR-12: nothing is triggered below this
MAX_CHARS = 4_000   # placeholder: tune after EXP-01 (R1: bound the context size)


class InvalidReason(StrEnum):
    EMPTY = "empty"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    
    valid: bool
    word_count: int
    reason: InvalidReason | None = None


def normalize(text: str) -> str:
    """Collapse whitespace runs.

    Used ONLY for word counting and change detection. The text that travels
    downstream is never rewritten, so user wording is preserved verbatim (R8).
    """
    return " ".join(text.split())


def validate(
    text: str, *, min_words: int = MIN_WORDS, max_chars: int = MAX_CHARS
) -> ValidationResult:
    normalized = normalize(text)

    if not normalized:
        return ValidationResult(False, 0, InvalidReason.EMPTY)
    
    words = len(normalized.split(" "))

    if len(text) > max_chars:
        return ValidationResult(False, words, InvalidReason.TOO_LONG)
    
    if words < min_words:
        return ValidationResult(False, words, InvalidReason.TOO_SHORT)
    
    return ValidationResult(True, words)