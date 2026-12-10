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


def test_stale_during_classification_skips_analysis_and_generation():
    state = {"current": True}

    async def flip():
        state["current"] = False

    analyzer, llm = StubAnalyzer(), FakeLLM()
    events = []
    result = run_pipeline(
        make_pipeline(classifier=StubClassifier(gate=flip), analyzer=analyzer, llm=llm),
        is_current=lambda sid: state["current"], on_event=events.append)
    assert result.status is PipelineStatus.STALE
    assert analyzer.calls == []  # the expensive analyzer call never happens
    assert llm.requests == []
    assert events == []          # no stale progress events forwarded


class StubGenerator:
    """Returns a fixed tuple and reports each entry via on_result (like the real one)."""

    def __init__(self, results):
        self.results = tuple(results)

    async def generate(self, prompt, classification, analysis, *, deadline=None,
                       is_current=None, on_result=None):
        if on_result is not None:
            for r in self.results:
                on_result(r)
        return self.results


def alt(strategy, text=GOOD):
    from agent.llm import GeneratedAlternative
    return GeneratedAlternative(strategy, text)


def test_duplicate_strategies_cannot_produce_complete():
    dup = [alt(Strategy.DECOMPOSITION), alt(Strategy.DECOMPOSITION),
           alt(Strategy.STRUCTURED_REASONING)]
    pipe = PromptPipeline(classifier=StubClassifier(), analyzer=StubAnalyzer(),
                          generator=StubGenerator(dup), validator=OutputValidator())
    result = run_pipeline(pipe)
    assert result.status is not PipelineStatus.COMPLETE
    assert [a.strategy for a in result.alternatives] == [Strategy.STRUCTURED_REASONING]
    assert any(e.stage.value == "structural_validation" for e in result.errors)


def test_missing_strategy_is_partial_with_structural_error():
    missing = [alt(Strategy.DECOMPOSITION), alt(Strategy.CONTEXT_INJECTION)]
    pipe = PromptPipeline(classifier=StubClassifier(), analyzer=StubAnalyzer(),
                          generator=StubGenerator(missing), validator=OutputValidator())
    result = run_pipeline(pipe)
    assert result.status is PipelineStatus.PARTIAL
    assert [a.strategy for a in result.alternatives] == [
        Strategy.DECOMPOSITION, Strategy.CONTEXT_INJECTION]
    assert any(e.stage.value == "structural_validation"
               and e.strategy is Strategy.STRUCTURED_REASONING for e in result.errors)


def test_rejected_alternative_never_emits_alternative_ready():
    bad = GOOD.replace("python ", "")  # drops explicit python: pipeline validation rejects
    results = [alt(Strategy.DECOMPOSITION, bad), alt(Strategy.CONTEXT_INJECTION),
               alt(Strategy.STRUCTURED_REASONING)]
    pipe = PromptPipeline(classifier=StubClassifier(), analyzer=StubAnalyzer(),
                          generator=StubGenerator(results), validator=OutputValidator())
    events = []
    result = run_pipeline(pipe, on_event=events.append)
    assert result.status is PipelineStatus.PARTIAL
    ready = [e.strategy for e in events if e.event_type is PipelineEventType.ALTERNATIVE_READY]
    assert ready == [Strategy.CONTEXT_INJECTION, Strategy.STRUCTURED_REASONING]


def test_pipeline_warmup_loads_classifier_then_model_once():
    import asyncio as _aio

    order = []

    class RecordingClassifier(StubClassifier):
        async def warmup(self):
            order.append("classifier")

    seen_requests = []

    class RecordingLLM(FakeLLM):
        async def complete(self, request):
            order.append("llm")
            seen_requests.append(request)
            if "Strategy: " not in request.system:  # warmup request
                return "hello"
            return await super().complete(request)

    async def go():
        llm = RecordingLLM()
        pipe = PromptPipeline(
            classifier=RecordingClassifier(),
            analyzer=StubAnalyzer(),
            generator=PromptGenerator(llm, OutputValidator()),
            validator=OutputValidator(),
        )
        await pipe.warmup()
        return order, seen_requests

    seen, requests = _aio.run(go())
    assert seen == ["classifier", "llm"]  # classifier first, then one model-load completion
    assert len(requests) == 1 and requests[0].user == "hi"  # throwaway, no user prompt


def test_pipeline_aclose_closes_classifier_and_client_once():
    import asyncio as _aio

    closed = []

    class RecordingClassifier(StubClassifier):
        async def aclose(self):
            closed.append("classifier")

    class RecordingLLM(FakeLLM):
        async def aclose(self):
            closed.append("llm")

    async def go():
        llm = RecordingLLM()
        pipe = PromptPipeline(
            classifier=RecordingClassifier(),
            analyzer=StubAnalyzer(),
            generator=PromptGenerator(llm, OutputValidator()),
            validator=OutputValidator(),
        )
        # Analyzer stub has no _client; generator's client is the shared one here
        # via a real RequirementAnalyzer would dedupe to a single llm close.
        await pipe.aclose()

    _aio.run(go())
    assert closed == ["classifier", "llm"]


def test_build_pipeline_keeps_analyzer_and_provider_timeouts_separate():
    import asyncio as _aio

    from agent.llm import AnalyzerConfig, ProviderSettings, build_pipeline

    settings = ProviderSettings.from_env({})
    assert settings.request_timeout_s == 120.0
    pipe = build_pipeline(settings, classifier=StubClassifier())
    try:
        # Not silently derived from the 120s HTTP timeout: stage default stays 20s.
        assert pipe._analyzer._config.timeout_s == AnalyzerConfig().timeout_s == 20.0
    finally:
        _aio.run(pipe.aclose())
    pipe2 = build_pipeline(settings, classifier=StubClassifier(),
                           analyzer_config=AnalyzerConfig(timeout_s=7.0))
    try:
        assert pipe2._analyzer._config.timeout_s == 7.0  # explicit wiring wins
    finally:
        _aio.run(pipe2.aclose())


def test_pipeline_result_is_usable_as_scheduler_process():
    """Wiring contract: LatestWinsScheduler(process=pipeline.run-bound) shape."""
    import inspect
    sig = inspect.signature(PromptPipeline.run)
    params = list(sig.parameters)
    assert params[1] == "snapshot"  # first arg after self is the snapshot, like scheduler process
