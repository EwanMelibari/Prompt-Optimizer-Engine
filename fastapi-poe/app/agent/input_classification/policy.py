"""Model-independent decision logic: calibration, truncation, blurry-or-not."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from .intent_interface import Intent


class ClassifierConfig(BaseModel):
    """Every number is a PLACEHOLDER until EXP-02 fits it on the dev split."""

    model_config = ConfigDict(frozen=True)

    accept_threshold: float = Field(0.60, ge=0.0, le=1.0)  # min calibrated top-1 probability
    min_margin: float = Field(0.15, ge=0.0, le=1.0)        # min gap between top-1 and top-2
    temperature: float = Field(1.0, gt=0.0)                # 1.0 = no recalibration
    max_state_chars: int = Field(1200, gt=100)             # Laya reads ~512 tokens incl. options


class Decision(NamedTuple):
    best: Intent
    confidence: float
    margin: float
    resolved: bool


def recalibrate(probabilities: Sequence[float], temperature: float) -> list[float]:
    """p_i ** (1/T), renormalised == dividing the logits by T. T>1 flattens an
    over-confident model; T=1 changes nothing."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [max(p, 1e-12) ** (1.0 / temperature) for p in probabilities]
    total = sum(scaled)
    return [s / total for s in scaled]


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
    if set(probabilities) != set(Intent):
        raise ValueError("probabilities must cover every intent exactly once")
    order = list(Intent)
    calibrated = recalibrate([probabilities[i] for i in order], config.temperature)
    ranked = sorted(zip(order, calibrated), key=lambda ip: (-ip[1], order.index(ip[0])))
    (best, top), (_, second) = ranked[0], ranked[1]
    margin = top - second
    return Decision(best, top, margin, top >= config.accept_threshold and margin >= config.min_margin)