"""Laya adapter. The ONLY file that knows Laya's API."""
from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from .intent_interface import Intent, IntentClassificationResult
from .policy import ClassifierConfig, decide, truncate_head_tail

DEFAULT_CHECKPOINT = "convaiinnovations/laya"  # English, ModernBERT-large, 512-token budget

# Sent to the model as option text: wording affects accuracy and eats token budget.
# Treat as a versioned artifact; evaluate wording changes on the dev split.
INTENT_CRITERIA: dict[Intent, str] = {
    Intent.SOFTWARE_DEVELOPMENT: "writing, debugging, reviewing, explaining or designing code and software systems",
    Intent.SUMMARIZATION: "condensing a given text, article or document into a shorter version",
    Intent.LEARNING_CONCEPT: "understanding or learning a concept, topic or how something works",
    Intent.GENERAL: "anything else that is not one of the above",
}
QUESTION_KEY = "intent"


def build_laya_question() -> dict[str, dict]:
    """Typed question in the format documented on Laya's model card: one `choice`."""
    return {
        QUESTION_KEY: {
            "type": "choice",
            "instructions": "What does the user want an AI assistant to help with?",
            "criteria": {i.value: text for i, text in INTENT_CRITERIA.items()},
        }
    }


def extract_probabilities(raw: Any) -> Mapping[Intent, float]:
    """Laya's raw answer -> {Intent: probability}.

    NOT WRITTEN YET on purpose: the model card says a `choice` answer holds the
    selected option, a probability per option and a confidence, but not the key
    names. Run `python -m agent.input_classification.probe_laya`, then implement
    this against the real output. Until then classify() returns an ERROR result.
    """
    raise NotImplementedError("extract_probabilities: fill in after running probe_laya")


def _default_loader(checkpoint: str) -> Any:
    # Model-card workaround: transformers probing for TensorFlow can deadlock
    # model construction. Must be set before transformers is imported.
    os.environ.setdefault("USE_TF", "0")
    import laya

    return laya.load(checkpoint)


class LayaIntentClassifier:
    def __init__(
        self,
        config: ClassifierConfig | None = None,
        *,
        checkpoint: str = DEFAULT_CHECKPOINT,
        extract: Callable[[Any], Mapping[Intent, float]] = extract_probabilities,
        loader: Callable[[str], Any] = _default_loader,
    ) -> None:
        self._config = config or ClassifierConfig()
        self._checkpoint = checkpoint
        self._extract = extract
        self._loader = loader
        self._agent: Any = None

    async def warmup(self) -> None:
        # A cold build costs seconds and is blocking: keep it off the event loop.
        self._agent = await asyncio.to_thread(self._loader, self._checkpoint)

    async def aclose(self) -> None:
        self._agent = None

    async def classify(self, prompt: str) -> IntentClassificationResult:
        started = time.perf_counter()

        def elapsed_ms() -> float:
            return (time.perf_counter() - started) * 1000

        try:
            if self._agent is None:
                raise RuntimeError("classifier not warmed up")
            view, truncated = truncate_head_tail(prompt, self._config.max_state_chars)
            # predict() is synchronous: run it in a thread so debounce timers keep firing.
            raw = await asyncio.to_thread(self._agent.predict, {"body": view}, build_laya_question())
            decision = decide(self._extract(raw), self._config)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # contract rule 1: never raise
            return IntentClassificationResult.failed(
                f"{type(exc).__name__}: {exc}", model=self._checkpoint, latency_ms=elapsed_ms()
            )

        common = dict(
            confidence=decision.confidence,
            model=self._checkpoint,
            latency_ms=elapsed_ms(),
            truncated=truncated,
        )
        if decision.resolved:
            return IntentClassificationResult.resolved(decision.best, **common)
        return IntentClassificationResult.low_confidence(decision.best, **common)