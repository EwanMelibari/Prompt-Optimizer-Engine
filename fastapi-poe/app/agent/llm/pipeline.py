"""Stage orchestration + progress events (step 5).

    InputSnapshot -> intent -> analysis -> 3x generation -> validation -> result

The pipeline (not LatestWinsScheduler) emits progress events, carries the
snapshot id on every event, and drops stale events before forwarding them to
the consumer. `alternative_ready` is emitted when a completed alternative
has passed validation, before slower siblings finish. Final results are
re-checked with collection validation (exactly one valid result per
strategy) before the status is computed. A consumer that raises cannot
invalidate generation work. The pipeline is UI-agnostic: `run()` matches
the scheduler's `process` signature, `is_current(snapshot_id)` is the
scheduler/input-pipeline seam.

Statuses: COMPLETE (3 valid alternatives), PARTIAL (1-2), FAILED (0, or
analysis failed), STALE (input superseded before generation started; the
result is discarded by the scheduler anyway, this just makes it explicit).
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from agent.input_classification import IntentClassificationResult
from input_handling import InputSnapshot

from .analysis import RequirementAnalysisResult
from .client import LLMRequest
from .errors import FailureStage, FailureType, GenerationError
from .generation import GeneratedAlternative, PromptGenerator
from .strategies import STRATEGIES, Strategy
from .validation import OutputValidator


class PipelineStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"
    STALE = "stale"


class PipelineEventType(StrEnum):
    INTENT_READY = "intent_ready"
    ANALYSIS_READY = "analysis_ready"
    ALTERNATIVE_READY = "alternative_ready"
    PIPELINE_COMPLETED = "pipeline_completed"


@dataclass(frozen=True, slots=True)
class PipelineEvent:
    event_type: PipelineEventType
    snapshot_id: int
    strategy: Strategy | None = None
    status: PipelineStatus | None = None  # pipeline_completed only


@dataclass(frozen=True, slots=True)
class PipelineResult:
    snapshot_id: int
    status: PipelineStatus
    classification: IntentClassificationResult | None = None
    analysis: RequirementAnalysisResult | None = None
    alternatives: tuple[GeneratedAlternative, ...] = ()
    errors: tuple[GenerationError, ...] = ()


_EXPECTED = tuple(s.id for s in STRATEGIES)
_ORDER = {s: i for i, s in enumerate(_EXPECTED)}
_WARMUP_REQUEST = LLMRequest(system="Reply with a short greeting.", user="hi",
                             temperature=0.0, max_tokens=8)


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    deadline_s: float = 300.0  # overall budget from run() start (local model: generous)

    def __post_init__(self) -> None:
        if self.deadline_s <= 0:
            raise ValueError("deadline_s must be positive")


class PromptPipeline:
    def __init__(
        self,
        *,
        classifier,
        analyzer,
        generator: PromptGenerator,
        validator: OutputValidator | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self._classifier = classifier  # IntentClassifier protocol
        self._analyzer = analyzer      # RequirementAnalyzer (duck-typed .analyze)
        self._generator = generator
        self._validator = validator or OutputValidator()
        self._config = config or PipelineConfig()

    def _clients(self):
        """Distinct LLM clients held by analyzer/generator (shared in the
        standard wiring; deduped so warmup/close happen once per client)."""
        seen, clients = set(), []
        for stage in (self._analyzer, self._generator):
            client = getattr(stage, "_client", None)
            if client is not None and id(client) not in seen:
                seen.add(id(client))
                clients.append(client)
        return clients

    async def warmup(self) -> None:
        """Load the classifier and the local model once, before serving.

        A cold Ollama load takes ~33 s — longer than the analyzer's 20 s
        stage timeout — so the first real request must not be the one that
        pays it. The throwaway completion's result is discarded; no prompt
        or response text is logged. Failures propagate (startup failure).
        """
        await self._classifier.warmup()
        for client in self._clients():
            await client.complete(_WARMUP_REQUEST)

    async def aclose(self) -> None:
        """Close classifier and LLM clients (once each)."""
        await self._classifier.aclose()
        for client in self._clients():
            await client.aclose()

    async def run(
        self,
        snapshot: InputSnapshot,
        *,
        is_current: Callable[[int], bool],
        on_event: Callable[[PipelineEvent], None] | None = None,
    ) -> PipelineResult:
        """Never raises except asyncio.CancelledError (consumer errors are
        swallowed; stage failures are PipelineResult/GenerationError values)."""
        started = time.monotonic()
        sid = snapshot.id

        def emit(event: PipelineEvent) -> None:
            if on_event is None or not is_current(sid):
                return  # stale events are rejected here, never forwarded
            try:
                on_event(event)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # a broken consumer must not invalidate generation

        if not is_current(sid):
            return PipelineResult(sid, PipelineStatus.STALE)

        classification = await self._classifier.classify(snapshot.text)
        if not is_current(sid):
            # Superseded during classification: never spend the expensive
            # analyzer call (or emit progress) for obsolete input.
            return PipelineResult(sid, PipelineStatus.STALE, classification)
        emit(PipelineEvent(PipelineEventType.INTENT_READY, sid))

        analysis = await self._analyzer.analyze(snapshot.text, classification)
        if isinstance(analysis, GenerationError):
            emit(PipelineEvent(PipelineEventType.PIPELINE_COMPLETED, sid, status=PipelineStatus.FAILED))
            return PipelineResult(sid, PipelineStatus.FAILED, classification, None, (), (analysis,))
        emit(PipelineEvent(PipelineEventType.ANALYSIS_READY, sid))

        if not is_current(sid):
            return PipelineResult(sid, PipelineStatus.STALE, classification, analysis)

        announced: set[Strategy] = set()

        def on_generated(result: GeneratedAlternative | GenerationError) -> None:
            # Validate BEFORE announcing: alternative_ready means "accepted".
            # Duplicates/invalid identities are never published.
            if not isinstance(result, GeneratedAlternative) or result.strategy in announced:
                return
            if result.strategy not in _ORDER:
                return
            outcome = self._validator.validate(
                result.strategy, result.prompt,
                original_prompt=snapshot.text, analysis=analysis)
            if outcome.valid:
                announced.add(result.strategy)
                emit(PipelineEvent(PipelineEventType.ALTERNATIVE_READY, sid, result.strategy))

        generated = await self._generator.generate(
            snapshot.text,
            classification,
            analysis,
            deadline=started + self._config.deadline_s,
            is_current=lambda: is_current(sid),
            on_result=on_generated,
        )

        # Collection validation at the pipeline boundary: do not trust the
        # generator alone for the exactly-one-per-strategy invariant.
        errors: list[GenerationError] = [r for r in generated if isinstance(r, GenerationError)]
        candidates = [r for r in generated if isinstance(r, GeneratedAlternative)]
        collection = self._validator.validate_collection(
            candidates, original_prompt=snapshot.text, analysis=analysis, expected=_EXPECTED)
        counts: dict[Strategy, int] = {}
        for cand in candidates:
            try:
                counts[Strategy(cand.strategy)] = counts.get(Strategy(cand.strategy), 0) + 1
            except ValueError:
                pass
        alternatives: list[GeneratedAlternative] = []
        for cand, outcome in zip(candidates, collection.per_alternative):
            if outcome.valid and counts.get(cand.strategy, 0) == 1:
                alternatives.append(cand)
            elif outcome.valid:
                pass  # duplicate: excluded below, one structural error per strategy
            else:
                err = outcome.to_error()
                if err is not None:
                    errors.append(err)
        for strategy_id, count in counts.items():
            if count > 1:
                errors.append(GenerationError(
                    FailureStage.STRUCTURAL_VALIDATION, FailureType.MALFORMED_RESPONSE, strategy_id))
        errored = {e.strategy for e in errors}
        for expected_id in _EXPECTED:
            if expected_id not in counts and expected_id not in errored:
                errors.append(GenerationError(
                    FailureStage.STRUCTURAL_VALIDATION, FailureType.MALFORMED_RESPONSE, expected_id))
        alternatives.sort(key=lambda a: _ORDER.get(a.strategy, len(_ORDER)))

        if collection.valid:
            status = PipelineStatus.COMPLETE
        elif alternatives:
            status = PipelineStatus.PARTIAL
        else:
            status = PipelineStatus.FAILED

        # STALE is reported only when superseded before generation (above);
        # a result finished while current keeps its COMPLETE/PARTIAL/FAILED
        # status and the scheduler makes the final display decision.
        emit(PipelineEvent(PipelineEventType.PIPELINE_COMPLETED, sid, status=status))
        return PipelineResult(sid, status, classification, analysis, tuple(alternatives), tuple(errors))
