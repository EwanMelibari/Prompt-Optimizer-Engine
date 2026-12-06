"""Laya adapter. The ONLY file that knows Laya's API."""
from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from .intent_interface import Intent, IntentClassificationResult
from .policy import ClassifierConfig, Decision, decide, truncate_head_tail

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = "convaiinnovations/laya"  # English, ModernBERT-large, ~512-token budget
# Measured on the probe run: the question + options cost ~82 tokens, so roughly
# 430 tokens (~1400 chars at ~3.3 chars/token) remain for the prompt itself.
# ClassifierConfig.max_state_chars=1200 stays under that.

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

    Written against a real probe run (laya-rl-agent):

        raw["answers"]["intent"]["probabilities"] == {"software_development": 0.9441, ...}

    Output contract (enforced by policy.validate_distribution inside decide(), so
    any other extractor is held to it too): exactly the four intents, each finite
    and within [0, 1], summing to 1 within SUM_TOLERANCE. This function only
    handles the SHAPE; it does not repair values.

    Deliberately ignored: `choice` (just the argmax) and Laya's own `confidence`
    (it is not the top probability; `answer_confidence` is). We calibrate the
    probabilities ourselves. Whether Laya's `confidence` separates right from
    wrong better is an EXP-02 question.
    """
    try:
        probabilities = raw["answers"][QUESTION_KEY]["probabilities"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unexpected Laya answer shape: missing {exc}") from exc
    # Intent(name) raises ValueError for an option name we did not send.
    return {Intent(name): float(p) for name, p in probabilities.items()}


def _default_loader(checkpoint: str) -> Any:
    # Model-card workaround: transformers probing for TensorFlow can deadlock
    # model construction. Must be set before transformers is imported.
    os.environ.setdefault("USE_TF", "0")
    import laya

    return laya.load(checkpoint)


class _NotReady(RuntimeError):
    pass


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
        truncated = False
        stage = "prepare"
        try:
            if self._agent is None:
                raise _NotReady
            view, truncated = truncate_head_tail(prompt, self._config.max_state_chars)
            stage = "model_call"
            # predict() is synchronous: run it in a thread so debounce timers keep firing.
            raw = await asyncio.to_thread(self._agent.predict, {"body": view}, build_laya_question())
            stage = "extract"
            probabilities = self._extract(raw)
            stage = "decide"
            decision = decide(probabilities, self._config)
            stage = "result"
            # Building the result is inside the try on purpose: contract rule 1
            # (never raise) must hold even if a model returns nonsense.
            return self._to_result(decision, truncated, started)
        except asyncio.CancelledError:
            raise
        except _NotReady:
            return self._failure("not_ready: classifier not warmed up", truncated, started)
        except Exception as exc:
            # The exception TEXT never goes into the result: libraries often echo
            # their input, which would put prompt fragments in a result that may be
            # logged or shown. Only our own stage name and the exception TYPE do.
            # Full detail is available at DEBUG level; that output may contain
            # prompt fragments, so it is off by default and falls under the
            # explicit --debug exception of NFR-03.
            logger.debug("laya classification failed at stage %s", stage, exc_info=True)
            return self._failure(f"{stage}: {type(exc).__name__}", truncated, started)

    def _to_result(
        self, decision: Decision, truncated: bool, started: float
    ) -> IntentClassificationResult:
        common = dict(
            confidence=decision.confidence,
            model=self._checkpoint,
            latency_ms=(time.perf_counter() - started) * 1000,
            truncated=truncated,
        )
        if decision.resolved:
            return IntentClassificationResult.resolved(decision.best, **common)
        return IntentClassificationResult.low_confidence(decision.best, **common)

    def _failure(self, message: str, truncated: bool, started: float) -> IntentClassificationResult:
        return IntentClassificationResult.failed(
            message,
            model=self._checkpoint,
            latency_ms=(time.perf_counter() - started) * 1000,
            truncated=truncated,  # keep what we know about the attempt
        )