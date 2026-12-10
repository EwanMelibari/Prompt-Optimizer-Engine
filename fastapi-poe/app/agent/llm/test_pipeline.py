"""PromptPipeline tests (step 5): ordering, events, staleness, statuses.

Fakes for classifier/analyzer/LLM throughout; no server, no Laya model.

Run: PYTHONPATH=app .venv/bin/python -m pytest app/agent/llm/test_pipeline.py -q
"""
import asyncio
import json

from agent.input_classification import Intent, IntentClassificationResult
from input_handling import InputSnapshot

from agent.llm import (
    Constraint,
    ConstraintKind,
    FailureStage,
    FailureType,
    GenerationError,
    LLMProviderError,
    OutputValidator,
    PipelineEventType,
    PipelineStatus,
    PromptGenerator,
    PromptPipeline,
    RequirementAnalysisResult,
    Strategy,
)

ORIGINAL = ("Write a python script that parses nginx logs and outputs a CSV "
            "summary in under 200 words, without using Java.")
ANALYSIS = RequirementAnalysisResult(
    constraints=(
        Constraint(text="outputs a CSV summary in under 200 words", kind=ConstraintKind.OUTPUT_FORMAT,
                   evidence="outputs a CSV summary in under 200 words"),
        Constraint(text="without using Java", kind=ConstraintKind.EXCLUSION, evidence="without using Java"),
    ),
)
GOOD = ("Write a python script that parses nginx logs. Output a CSV summary in under 200 words. "
        "Do not use Java. Explain each step briefly.")
SNAPSHOT = InputSnapshot(id=7, text=ORIGINAL, created_at=0.0)


class StubClassifier:
    def __init__(self, gate=None):
        self.calls = []
        self.gate = gate  # optional async hook run inside classify()

    async def warmup(self):
        pass

    async def classify(self, prompt):
        self.calls.append(prompt)
        if self.gate is not None:
            await self.gate()
        return IntentClassificationResult.resolved(Intent.SOFTWARE_DEVELOPMENT)

    async def aclose(self):
        pass


class StubAnalyzer:
    def __init__(self, result=None, gate=None):
        self.calls = []
        self.result = ANALYSIS if result is None else result
        self.gate = gate

    async def analyze(self, prompt, classification):
        self.calls.append((prompt, classification.intent))
        if self.gate is not None:
            await self.gate()
        return self.result


def strategy_of(request):
    for line in request.system.splitlines():
        if line.startswith("Strategy: "):
            return Strategy(line.split(":", 1)[1].strip())
    raise AssertionError("no strategy line")


class FakeLLM:
    def __init__(self, failures=None):
        self.failures = failures or {}
        self.requests = []

    async def complete(self, request):
        self.requests.append(request)
        failure = self.failures.get(strategy_of(request))
        if failure is not None:
            raise failure
        return json.dumps({"prompt": GOOD})

    async def aclose(self):
        pass


def make_pipeline(classifier=None, analyzer=None, llm=None):
    return PromptPipeline(
        classifier=classifier or StubClassifier(),
        analyzer=analyzer or StubAnalyzer(),
        generator=PromptGenerator(llm or FakeLLM(), OutputValidator()),
        validator=OutputValidator(),
    )


def run_pipeline(pipeline, *, is_current=lambda sid: True, on_event=None, snapshot=SNAPSHOT):
    return asyncio.run(pipeline.run(snapshot, is_current=is_current, on_event=on_event))


def test_complete_flow_stage_ordering_and_events():
    events = []
    result = run_pipeline(make_pipeline(), on_event=events.append)
    assert result.status is PipelineStatus.COMPLETE
    assert result.snapshot_id == 7
    assert [r.strategy for r in result.alternatives] == list(Strategy)
    assert result.errors == ()
    assert [e.event_type for e in events] == [
        PipelineEventType.INTENT_READY,
        PipelineEventType.ANALYSIS_READY,
        PipelineEventType.ALTERNATIVE_READY,
        PipelineEventType.ALTERNATIVE_READY,
        PipelineEventType.ALTERNATIVE_READY,
        PipelineEventType.PIPELINE_COMPLETED,
    ]
    assert all(e.snapshot_id == 7 for e in events)  # every event carries its snapshot
    assert {e.strategy for e in events if e.strategy} == set(Strategy)
    assert events[-1].status is PipelineStatus.COMPLETE
    assert result.classification.intent is Intent.SOFTWARE_DEVELOPMENT
    assert result.analysis is ANALYSIS


def test_partial_when_one_strategy_fails_others_are_preserved():
    llm = FakeLLM(failures={Strategy.CONTEXT_INJECTION: LLMProviderError("down")})
    events = []
    result = run_pipeline(make_pipeline(llm=llm), on_event=events.append)
    assert result.status is PipelineStatus.PARTIAL
    assert [r.strategy for r in result.alternatives] == [Strategy.DECOMPOSITION, Strategy.STRUCTURED_REASONING]
    assert len(result.errors) == 1 and result.errors[0].strategy is Strategy.CONTEXT_INJECTION
    assert result.errors[0].error_type is FailureType.PROVIDER_ERROR
    assert events[-1].status is PipelineStatus.PARTIAL
    # partial progress: the two successful alternatives were announced as they finished
    assert [e.strategy for e in events if e.event_type is PipelineEventType.ALTERNATIVE_READY] == [
        s for s in Strategy if s is not Strategy.CONTEXT_INJECTION]


def test_failed_when_all_generation_fails():
    llm = FakeLLM(failures={s: LLMProviderError("down") for s in Strategy})
    result = run_pipeline(make_pipeline(llm=llm))
    assert result.status is PipelineStatus.FAILED and result.alternatives == ()
    assert len(result.errors) == 3


def test_analysis_failure_is_failed_with_no_generation():
    error = GenerationError(FailureStage.ANALYSIS, FailureType.PROVIDER_ERROR)
    analyzer = StubAnalyzer(result=error)
    llm = FakeLLM()
    events = []
    result = run_pipeline(make_pipeline(analyzer=analyzer, llm=llm), on_event=events.append)
    assert result.status is PipelineStatus.FAILED
    assert result.errors == (error,) and result.analysis is None
    assert llm.requests == []  # generation never starts without an analysis
    assert [e.event_type for e in events] == [PipelineEventType.INTENT_READY, PipelineEventType.PIPELINE_COMPLETED]
    assert events[-1].status is PipelineStatus.FAILED


def test_stale_events_are_filtered_before_forwarding():
    state = {"current": True}

    async def flip():
        state["current"] = False

    analyzer = StubAnalyzer(gate=flip)  # input goes stale during analysis
    events = []
    result = run_pipeline(
        make_pipeline(analyzer=analyzer), is_current=lambda sid: state["current"], on_event=events.append)
    assert result.status is PipelineStatus.STALE
    # intent_ready was forwarded while current; nothing after staleness was
    assert [e.event_type for e in events] == [PipelineEventType.INTENT_READY]


def test_stale_at_start_makes_no_stage_calls():
    classifier, analyzer, llm = StubClassifier(), StubAnalyzer(), FakeLLM()
    result = run_pipeline(
        make_pipeline(classifier, analyzer, llm), is_current=lambda sid: False, on_event=lambda e: None)
    assert result.status is PipelineStatus.STALE
    assert classifier.calls == [] and analyzer.calls == [] and llm.requests == []


def test_broken_event_consumer_does_not_invalidate_generation():
    def exploding(event):
        raise RuntimeError("ui exploded")

    result = run_pipeline(make_pipeline(), on_event=exploding)
    assert result.status is PipelineStatus.COMPLETE
    assert len(result.alternatives) == 3


def test_cancellation_propagates():
    async def slow():
        await asyncio.sleep(5)

    async def go():
        pipeline = make_pipeline(analyzer=StubAnalyzer(gate=slow))
        task = asyncio.create_task(pipeline.run(SNAPSHOT, is_current=lambda sid: True))
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
            return "not-cancelled"
        except asyncio.CancelledError:
            return "cancelled"

    assert asyncio.run(go()) == "cancelled"


def test_pipeline_result_is_usable_as_scheduler_process():
    """Wiring contract: LatestWinsScheduler(process=pipeline.run-bound) shape."""
    import inspect
    sig = inspect.signature(PromptPipeline.run)
    params = list(sig.parameters)
    assert params[1] == "snapshot"  # first arg after self is the snapshot, like scheduler process
