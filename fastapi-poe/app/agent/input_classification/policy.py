"""Model-independent decision logic: validation, calibration, truncation, blurry-or-not.

Nothing in an error message here contains a probability value or any text from the
prompt: messages are fixed strings (see contract rule 3).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from .intent_interface import Intent

# Laya rounds probabilities to 4 decimals (4 options -> sum error <= 2e-4), so the
# sum may legitimately be 0.9999 or 1.0001. Anything further off is a broken answer.
SUM_TOLERANCE = 1e-3


class ClassifierConfig(BaseModel):
    """Every number is a PLACEHOLDER until EXP-02 fits it on the dev split."""

    model_config = ConfigDict(frozen=True)

    accept_threshold: float = Field(0.60, ge=0.0, le=1.0, allow_inf_nan=False)  # min calibrated top-1
    min_margin: float = Field(0.15, ge=0.0, le=1.0, allow_inf_nan=False)        # min top-1 minus top-2
    temperature: float = Field(1.0, gt=0.0, allow_inf_nan=False)                # 1.0 = no recalibration
    max_state_chars: int = Field(1200, gt=100)  # Laya reads ~512 tokens incl. options


class Decision(NamedTuple):
    best: Intent
    confidence: float
    margin: float
    resolved: bool


def validate_distribution(
    probabilities: Mapping[Intent, float], tolerance: float = SUM_TOLERANCE
) -> None:
    """The contract every extractor's output must satisfy; raises ValueError otherwise.

    Exactly the four intents, each finite and within [0, 1], summing to 1 within
    `tolerance`. Invalid data is rejected, never repaired.
    """
    if set(probabilities) != set(Intent):
        raise ValueError("probabilities must cover every intent exactly once")
    values = list(probabilities.values())
    if any(not math.isfinite(p) for p in values):
        raise ValueError("probabilities must be finite")
    if any(p < 0.0 or p > 1.0 for p in values):
        raise ValueError("each probability must be within [0, 1]")
    if not math.isclose(sum(values), 1.0, abs_tol=tolerance):
        raise ValueError("probabilities must sum to 1 within tolerance")


def recalibrate(probabilities: Sequence[float], temperature: float) -> list[float]:
    """p_i ** (1/T), renormalised == softmax(logits / T) when p = softmax(logits).

    T > 1 flattens an over-confident model, T < 1 sharpens it, T = 1 changes
    nothing. Computed in log space so a very small T cannot underflow to zero.
    Rejects (does not repair) NaN, inf, negative values and an all-zero input.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    values = list(probabilities)
    if not values:
        raise ValueError("probabilities must not be empty")
    if any(not math.isfinite(p) for p in values):
        raise ValueError("probabilities must be finite")
    if any(p < 0.0 for p in values):
        raise ValueError("probabilities must be non-negative")
    if max(values) <= 0.0:
        raise ValueError("probabilities must not all be zero")
    logs = [math.log(p) / temperature if p > 0.0 else -math.inf for p in values]
    top = max(logs)  # finite: at least one p > 0
    exps = [math.exp(x - top) for x in logs]  # exp(-inf) == 0.0
    total = sum(exps)
    return [e / total for e in exps]


def truncate_head_tail(text: str, max_chars: int, head_ratio: float = 0.6) -> tuple[str, bool]:
    """Shorten text for the classifier only; returns (view, was_truncated).

    Keeps head AND tail: a pasted document is often followed by the real
    instruction ("... summarise this"). The caller's original text is untouched.
    """
    sep = " … "
    if max_chars <= len(sep) + 2:
        raise ValueError("max_chars too small")
    if len(text) <= max_chars:
        return text, False
    budget = max_chars - len(sep)
    head = int(budget * head_ratio)
    return text[:head].rstrip() + sep + text[-(budget - head):].lstrip(), True


def decide(probabilities: Mapping[Intent, float], config: ClassifierConfig) -> Decision:
    validate_distribution(probabilities)
    order = list(Intent)
    calibrated = recalibrate([probabilities[i] for i in order], config.temperature)
    ranked = sorted(zip(order, calibrated), key=lambda ip: (-ip[1], order.index(ip[0])))
    (best, top), (_, second) = ranked[0], ranked[1]
    margin = top - second
    return Decision(best, top, margin, top >= config.accept_threshold and margin >= config.min_margin)