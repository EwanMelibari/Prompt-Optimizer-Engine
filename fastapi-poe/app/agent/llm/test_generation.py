"""PromptGenerator tests (step 3). Scripted fake LLMClient, no server.

Run: PYTHONPATH=app .venv/bin/python -m pytest app/agent/llm/test_generation.py -q
"""
import asyncio
import json
import time

from agent.input_classification import Intent, IntentClassificationResult

from agent.llm import (
    Constraint,
    ConstraintKind,
    FailureStage,
    FailureType,
    GeneratedAlternative,
    GenerationError,
    GeneratorConfig,
    LLMConfigurationError,
    LLMProviderError,
    OutputValidator,
    PromptGenerator,
    RequirementAnalysisResult,
    Strategy,
)

ORIGINAL = ("Write a python script that parses nginx logs and outputs a CSV "
            "summary in under 200 words, without using Java.")
CLASSIFICATION = IntentClassificationResult.resolved(Intent.SOFTWARE_DEVELOPMENT)
ANALYSIS = RequirementAnalysisResult(
    constraints=(
        Constraint(text="outputs a CSV summary in under 200 words", kind=ConstraintKind.OUTPUT_FORMAT,
                   evidence="outputs a CSV summary in under 200 words"),
        Constraint(text="without using Java", kind=ConstraintKind.EXCLUSION, evidence="without using Java"),
    ),
)
GOOD = ("Write a python script that parses nginx logs. Output a CSV summary in under 200 words. "
        "Do not use Java. Explain each step briefly.")
MISSING_PYTHON = "Write a script that parses nginx logs. Output a CSV summary in under 200 words. Do not use Java."


def good_json(marker=""):
    return json.dumps({"prompt": GOOD + (f" {marker}" if marker else "")})


def strategy_of(request):
    for line in request.system.splitlines():
        if line.startswith("Strategy: "):
            return Strategy(line.split(":", 1)[1].strip())
    raise AssertionError("request system has no strategy line")


class ScriptedClient:
    """Per-strategy scripted responses; items: str | exception | ('sleep', secs, str)."""

    def __init__(self, script=None, delay=0.0):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.delay = delay
        self.requests = []
        self.active = 0
        self.max_active = 0
        self.on_first_call = None  # optional hook(strategy, call_number)

    async def complete(self, request):
        strategy = strategy_of(request)
        self.requests.append(request)
        calls = sum(1 for r in self.requests if strategy_of(r) is strategy)
        if self.on_first_call is not None:
            self.on_first_call(strategy, calls)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            queue = self.script.get(strategy) or [good_json()]
            item = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(item, tuple):  # ('sleep', seconds, text)
                await asyncio.sleep(item[1])
                return item[2]
            if isinstance(item, BaseException):
                raise item
            return item
        finally:
            self.active -= 1

    async def aclose(self):
        pass

    def calls_for(self, strategy):
        return sum(1 for r in self.requests if strategy_of(r) is strategy)


def run_generate(client, config=None, **kwargs):
    generator = PromptGenerator(client, OutputValidator(), config)
    return asyncio.run(generator.generate(ORIGINAL, CLASSIFICATION, ANALYSIS, **kwargs))


def test_all_three_strategies_invoked_with_shared_inputs_and_own_strategy():
    client = ScriptedClient()
    results = run_generate(client)
    assert [type(r) for r in results] == [GeneratedAlternative] * 3
    assert [r.strategy for r in results] == list(Strategy)
    assert len(client.requests) == 3
    for request in client.requests:
        own = strategy_of(request)
        assert f"<original_prompt>\n{ORIGINAL}\n</original_prompt>" == request.user
        assert "outputs a CSV summary in under 200 words" in request.system  # shared analysis
        assert "software_development" in request.system                      # shared classification
        assert request.json_schema["required"] == ["prompt"]
        # exactly one strategy definition per request
        for other in Strategy:
            if other is not own:
                assert f"Strategy: {other.value}" not in request.system


def test_requests_do_not_depend_on_each_others_output():
    markers = {s: f"unique-marker-{s.value}" for s in Strategy}
    client = ScriptedClient({s: [good_json(markers[s])] for s in Strategy})
    results = run_generate(client)
    assert all(isinstance(r, GeneratedAlternative) for r in results)
    for request in client.requests:
        own = strategy_of(request)
        assert markers[own] not in request.system
        for other, marker in markers.items():
            if other is not own:
                assert marker not in request.system


def test_requests_are_concurrently_scheduled():
    client = ScriptedClient(delay=0.08)
    results = run_generate(client)
    assert all(isinstance(r, GeneratedAlternative) for r in results)
    assert client.max_active == 3


def test_one_failure_does_not_erase_sibling_successes():
    client = ScriptedClient({Strategy.DECOMPOSITION: [LLMProviderError("down")]})
    results = run_generate(client)
    assert isinstance(results[0], GenerationError)
    assert results[0].stage is FailureStage.PROMPT_GENERATION
    assert results[0].error_type is FailureType.PROVIDER_ERROR
    assert results[0].strategy is Strategy.DECOMPOSITION
    assert [r.strategy for r in results[1:]] == [Strategy.CONTEXT_INJECTION, Strategy.STRUCTURED_REASONING]


def test_per_request_timeout_is_an_error_not_a_retry():
    client = ScriptedClient({Strategy.DECOMPOSITION: [("sleep", 2.0, good_json())]})
    results = run_generate(client, GeneratorConfig(per_request_timeout_s=0.05))
    assert results[0].error_type is FailureType.TIMEOUT
    assert client.calls_for(Strategy.DECOMPOSITION) == 1  # timeouts are never retried
    assert isinstance(results[1], GeneratedAlternative)


def test_cancellation_propagates():
    async def go():
        client = ScriptedClient(delay=5.0)
        generator = PromptGenerator(client, OutputValidator())
        task = asyncio.create_task(generator.generate(ORIGINAL, CLASSIFICATION, ANALYSIS))
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
            return "not-cancelled"
        except asyncio.CancelledError:
            return "cancelled"

    assert asyncio.run(go()) == "cancelled"


def test_malformed_json_is_retried_once_then_succeeds():
    client = ScriptedClient({Strategy.CONTEXT_INJECTION: ["not json at all", good_json()]})
    results = run_generate(client)
    assert isinstance(results[1], GeneratedAlternative)
    assert client.calls_for(Strategy.CONTEXT_INJECTION) == 2
    retry = [r for r in client.requests if strategy_of(r) is Strategy.CONTEXT_INJECTION][1]
    assert "previous attempt failed validation" in retry.system
    assert ORIGINAL in retry.user  # same original inputs on retry


def test_malformed_json_twice_gives_up_after_one_retry():
    client = ScriptedClient({Strategy.DECOMPOSITION: ["{broken", "still broken"]})
    results = run_generate(client)
    assert results[0].error_type is FailureType.MALFORMED_RESPONSE
    assert client.calls_for(Strategy.DECOMPOSITION) == 2  # initial + at most one retry


def test_empty_prompt_output_is_retried():
    client = ScriptedClient({Strategy.STRUCTURED_REASONING: [json.dumps({"prompt": "  "}), good_json()]})
    results = run_generate(client)
    assert isinstance(results[2], GeneratedAlternative)
    assert client.calls_for(Strategy.STRUCTURED_REASONING) == 2


def test_provider_and_configuration_errors_are_never_retried():
    client = ScriptedClient({
        Strategy.DECOMPOSITION: [LLMProviderError("down"), good_json()],
        Strategy.CONTEXT_INJECTION: [LLMConfigurationError("bad setup"), good_json()],
    })
    results = run_generate(client)
    assert results[0].error_type is FailureType.PROVIDER_ERROR
    assert results[1].error_type is FailureType.PROVIDER_ERROR
    assert client.calls_for(Strategy.DECOMPOSITION) == 1
    assert client.calls_for(Strategy.CONTEXT_INJECTION) == 1


def test_validation_violation_is_retried_with_the_violation_description():
    client = ScriptedClient({Strategy.DECOMPOSITION: [json.dumps({"prompt": MISSING_PYTHON}), good_json()]})
    results = run_generate(client)
    assert isinstance(results[0], GeneratedAlternative)
    assert client.calls_for(Strategy.DECOMPOSITION) == 2
    retry = [r for r in client.requests if strategy_of(r) is Strategy.DECOMPOSITION][1]
    assert "explicit technology" in retry.system  # content-free violation description


def test_persistent_validation_violation_returns_validation_stage_error():
    client = ScriptedClient({Strategy.DECOMPOSITION: [json.dumps({"prompt": MISSING_PYTHON})]})
    results = run_generate(client)
    assert isinstance(results[0], GenerationError)
    assert results[0].stage is FailureStage.CONSTRAINT_VALIDATION
    assert client.calls_for(Strategy.DECOMPOSITION) == 2


def test_stale_input_does_not_trigger_a_retry():
    state = {"current": True}
    client = ScriptedClient({Strategy.DECOMPOSITION: ["not json", good_json()]})

    def flip(strategy, calls):
        if strategy is Strategy.DECOMPOSITION and calls == 1:
            state["current"] = False

    client.on_first_call = flip
    results = run_generate(client, is_current=lambda: state["current"])
    assert client.calls_for(Strategy.DECOMPOSITION) == 1  # no retry on obsolete input
    assert results[0].error_type is FailureType.MALFORMED_RESPONSE


def test_stale_before_start_makes_no_llm_calls():
    client = ScriptedClient()
    results = run_generate(client, is_current=lambda: False)
    assert client.requests == []
    assert all(isinstance(r, GenerationError) for r in results)


def test_deadline_already_passed_makes_no_calls_and_never_grants_a_fresh_budget():
    client = ScriptedClient()
    results = run_generate(client, deadline=time.monotonic() - 1)
    assert client.requests == []
    assert all(r.error_type is FailureType.TIMEOUT for r in results)


def test_retry_respects_the_remaining_deadline():
    client = ScriptedClient({Strategy.DECOMPOSITION: [("sleep", 0.08, "not json"), ("sleep", 2.0, good_json())]})
    started = time.monotonic()
    results = run_generate(
        client, GeneratorConfig(per_request_timeout_s=30.0), deadline=started + 0.12)
    elapsed = time.monotonic() - started
    assert results[0].error_type is FailureType.TIMEOUT
    assert client.calls_for(Strategy.DECOMPOSITION) == 2
    assert elapsed < 1.0  # the retry did not get a fresh 30s budget


def test_on_result_callback_fires_per_strategy_and_its_errors_are_swallowed():
    seen = []

    def broken_consumer(result):
        seen.append(result)
        raise RuntimeError("consumer exploded")

    client = ScriptedClient()
    results = run_generate(client, on_result=broken_consumer)
    assert len(seen) == 3
    assert all(isinstance(r, GeneratedAlternative) for r in results)


def test_on_result_fires_as_each_strategy_finishes_not_after_all():
    async def go():
        seen = []
        started = time.monotonic()

        class SlowStructured:
            async def complete(self, request):
                if strategy_of(request) is Strategy.STRUCTURED_REASONING:
                    await asyncio.sleep(0.6)
                else:
                    await asyncio.sleep(0.05)
                return good_json()

            async def aclose(self):
                pass

        gen = PromptGenerator(SlowStructured(), OutputValidator())
        task = asyncio.create_task(gen.generate(
            ORIGINAL, CLASSIFICATION, ANALYSIS,
            on_result=lambda r: seen.append((time.monotonic() - started, getattr(r, "strategy", None)))))
        results = await task
        return seen, results, time.monotonic() - started

    seen, results, elapsed = asyncio.run(go())
    assert seen and seen[0][0] < 0.3  # first callback long before the 0.6s sibling
    assert [s for _, s in seen][:1] == [Strategy.DECOMPOSITION]
    # Final ordering remains deterministic STRATEGIES order regardless of finish order.
    assert [r.strategy for r in results] == list(Strategy)


def test_on_result_fires_for_failed_strategy_without_blocking_siblings():
    async def go():
        seen = []
        client = ScriptedClient({Strategy.DECOMPOSITION: [LLMProviderError("down")]})
        gen = PromptGenerator(client, OutputValidator())
        results = await gen.generate(ORIGINAL, CLASSIFICATION, ANALYSIS,
                                      on_result=lambda r: seen.append(getattr(r, "strategy", None)))
        return seen, results

    seen, results = asyncio.run(go())
    assert set(seen) == set(Strategy)  # callbacks for failures and successes alike
    assert isinstance(results[0], GenerationError)
    assert all(isinstance(r, GeneratedAlternative) for r in results[1:])


def test_config_rejects_more_than_one_retry():
    import pytest
    with pytest.raises(ValueError):
        GeneratorConfig(max_retries=2)
    with pytest.raises(ValueError):
        GeneratorConfig(per_request_timeout_s=0)
