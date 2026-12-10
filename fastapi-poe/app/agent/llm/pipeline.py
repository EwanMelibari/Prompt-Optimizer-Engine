"""Stage orchestration + progress events (step 5).

    InputSnapshot -> intent -> analysis -> 3x generation -> validation -> result

The pipeline (not LatestWinsScheduler) emits progress events, carries the
snapshot id on every event, and drops stale events before forwarding them to
the consumer. A consumer that raises cannot invalidate generation work.
The pipeline is UI-agnostic: `run()` matches the scheduler's `process`
signature, `is_current(snapshot_id)` is the scheduler/input-pipeline seam.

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
from .errors import GenerationError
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
        emit(PipelineEvent(PipelineEventType.INTENT_READY, sid))

        analysis = await self._analyzer.analyze(snapshot.text, classification)
        if isinstance(analysis, GenerationError):
            emit(PipelineEvent(PipelineEventType.PIPELINE_COMPLETED, sid, status=PipelineStatus.FAILED))
            return PipelineResult(sid, PipelineStatus.FAILED, classification, None, (), (analysis,))
        emit(PipelineEvent(PipelineEventType.ANALYSIS_READY, sid))

        if not is_current(sid):
            return PipelineResult(sid, PipelineStatus.STALE, classification, analysis)

        def on_generated(result: GeneratedAlternative | GenerationError) -> None:
            if isinstance(result, GeneratedAlternative):
                emit(PipelineEvent(PipelineEventType.ALTERNATIVE_READY, sid, result.strategy))

        generated = await self._generator.generate(
            snapshot.text,
            classification,
            analysis,
            deadline=started + self._config.deadline_s,
            is_current=lambda: is_current(sid),
            on_result=on_generated,
        )

        alternatives: list[GeneratedAlternative] = []
        errors: list[GenerationError] = []
        for result in generated:  # generator already returns STRATEGIES order
            if isinstance(result, GenerationError):
                errors.append(result)
                continue
            outcome = self._validator.validate(
                result.strategy, result.prompt,
                original_prompt=snapshot.text, analysis=analysis,
            )
            if outcome.valid:
                alternatives.append(result)
            else:
                err = outcome.to_error()
                if err is not None:
                    errors.append(err)

        if len(alternatives) == len(STRATEGIES):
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
