# `agent/llm` — client, Ollama adapter, generation, validation, pipeline

Steps 2–5 of the engine plus the local-LLM runtime integration. Input
handling and intent classification are documented in
`Input_handling_Doc.md` / `Input_Classification_Doc.md`; this document covers
everything downstream of a classified, settled prompt.

```
snapshot.text
  → RequirementAnalyzer.analyze(prompt, classification)   # 1 LLM call + grounding
  → PromptGenerator.generate(...)                          # 3 independent requests
  → OutputValidator.validate / validate_collection         # deterministic, no LLM
  → PromptPipeline.run(snapshot, is_current, on_event)     # events + COMPLETE/PARTIAL/FAILED
```

## Audit findings at the starting point (2026-12-10)

- Step 2 existed (`analysis.py`, `grounding.py`, `strategies.py`, `errors.py`)
  but was **unimportable**: `client.py` was missing while `analysis.py` and
  `errors.py` imported `LLMClient`, `LLMRequest`, `LLMProviderError` from the
  package. There were no tests for it (44 existing tests, not 88).
- No `requirements.txt`, no `.env.example`, FastAPI not installed in the venv.
- No generation, validation, or pipeline modules existed.

Fix applied: created `client.py`, pointed the two imports at `.client`
(removing the circular import), exported the client contract first in
`__init__.py`. No other step-2 behaviour was redesigned.

## `client.py` — the contract

`LLMRequest(system, user, json_schema=None, temperature=0.0, max_tokens=None)`
and `LLMClient.complete(request) -> str` (raw text) + `aclose()`. This is the
repository's established shape (the analyzer was already written against it),
adapted from the generic `system/user/schema/timeout` sketch: timeouts are
applied by callers via `asyncio.timeout`, parsing/validation stay in the core.

Errors are fixed-message exceptions, never carrying provider text or prompt
fragments: `LLMProviderError` → `LLMUnavailableError`,
`LLMModelNotFoundError`, `LLMTimeoutError`, `LLMMalformedResponseError`,
`LLMConfigurationError` (all subclasses; `error_type_from_exception` checks
timeout before provider).

## `ollama.py` — adapter

Native `/api/chat`, verified on Ollama 0.40.21 with `qwen3.5:4b` (the exact
tag from `ollama list`):

- `options.temperature`, `options.num_predict` from the request.
- `format` = the request's JSON Schema when one is given (real structured
  output, not JSON mode — no stronger claim is made). The analyzer's
  `$defs/$ref` Pydantic schema was accepted by the real model in the
  end-to-end test; Pydantic validation still happens in the core.
- `think: false` sent by default (`OllamaConfig.disable_thinking`): without
  it this model spends the whole `num_predict` budget thinking and returns
  empty `content` (probed live).
- Concurrency cap via `asyncio.Semaphore(max_concurrent_requests)` at this
  boundary only; the generator's three requests stay independent/concurrent.
- Status mapping: 404 → model-not-found, 400 → configuration, 5xx/other →
  unavailable; connect errors → unavailable; timeouts → `LLMTimeoutError`;
  unparseable/missing `message.content` → malformed. `CancelledError`
  propagates. Empty `content` is returned raw for the core to judge.
- No API key, no external calls when the provider is Ollama, no fallback.

## `config.py` — settings + wiring

`ProviderSettings.from_env()` reads `LLM_PROVIDER` (only `ollama` in V1),
`OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `LLM_MAX_CONCURRENT_REQUESTS`,
`LLM_REQUEST_TIMEOUT_S` (see `fastapi-poe/.env.example`). Bad values raise
content-free `LLMConfigurationError` at startup. `build_client()` builds the
adapter; `build_pipeline(settings, classifier=...)` injects **one shared
client** into `RequirementAnalyzer` and `PromptGenerator` (a stage needing a
different model would get its own client instance). No dotenv loader is
bundled: `.env.example` is documentation for exported variables.

## `generation.py` — step 3

`PromptGenerator(client, validator, config).generate(prompt, classification,
analysis, *, deadline=None, is_current=None, on_result=None)` returns one
`GeneratedAlternative(strategy, prompt)` **or** `GenerationError` per strategy,
in `STRATEGIES` order.

- One request per strategy: same prompt/classification/analysis, exactly one
  `StrategyDefinition`, response schema `{"prompt": string}`.
- Concurrent via `asyncio.gather(return_exceptions=True)` + explicit
  cancellation handling — not `TaskGroup` (fail-fast would discard siblings).
- Per-request timeout = `min(per_request_timeout_s, time until the shared
  deadline)`; the deadline is computed once by the pipeline and never
  refreshed for a retry.
- At most one correction retry, only for correctable failures: malformed
  JSON / empty prompt / validator violations. The retry repeats
  inputs/strategy and appends the violations' generic descriptions.
  Timeouts, provider and configuration errors are never retried.
- Staleness (`is_current()`) is checked before every attempt (including
  retries); a stale retry returns the original failure without a new call.
- Ordinary per-strategy failures become that strategy's `GenerationError`;
  siblings are preserved. `CancelledError` always propagates. A raising
  `on_result` consumer is swallowed per callback.

## `validation.py` — step 4

`OutputValidator` is stateless and never calls an LLM.
`validate(strategy, text, *, original_prompt, analysis) -> AlternativeValidation`
and `validate_collection(alternatives, ...)` (exactly one per strategy, no
duplicates). Checks, in order: non-empty/identity (structural); placeholder
shape `[insert <detail>]` (structural); explicit analysis constraints
preserved via evidence match / stemmed overlap / specifics-subset, with
negation cues required when the constraint is negated (constraint);
explicit technologies/numbers from the original prompt still present
(constraint); original-prompt negation retained even if analysis missed it
(constraint); invented specifics via `grounding.ungrounded_specifics` with
placeholders, markdown headings/bold labels, and step/list numbers removed
(semantic). Violation descriptions are generic (no quoted user/generated
text) and double as retry instructions.

Real-run regressions caught here (qwen3.5:4b, 2026-12-10): markdown heading
words were flagged as unsupported specifics, and `(no Java)` failed the
`without using Java` exclusion — both fixed, with regression tests.

These are heuristics, not proofs of semantic preservation (shared limitation
with `grounding`): paraphrase can false-positive; drift can pass.

## `pipeline.py` — step 5

`PromptPipeline(classifier, analyzer, generator, validator, config)`:
`run(snapshot, *, is_current, on_event)` matches the scheduler's `process`
signature (wire it as in `fastapi-poe/README.md`). It emits `intent_ready`,
`analysis_ready`, `alternative_ready` (per successful strategy, as it
finishes), `pipeline_completed` — each with the snapshot id — and drops
stale events before forwarding (checked at every emit). Consumer exceptions
are swallowed. Statuses: `COMPLETE` (3 valid), `PARTIAL` (1–2), `FAILED` (0,
or analysis failed), plus `STALE` when the input was superseded before
generation started (scheduler discards it either way). Analysis failure
short-circuits generation. The overall deadline starts at `run()` and is
handed to the generator unchanged.

## Tests

| File | Covers |
| --- | --- |
| `test_analysis.py` | Step-2 contract restored: grounding downgrade/drop, per-item isolation, malformed/timeout/provider mapping, cancellation, delimiter hardening |
| `test_ollama_client.py` | Payload shape, schema `format`, status/error mapping without leaks, concurrency cap, cancellation, config validation |
| `test_validation.py` | Structural/constraint/placeholder/unsupported checks, negation, collection, real-run regressions |
| `test_generation.py` | 3 strategies/shared inputs, concurrency, sibling isolation, timeout, retry policy (once/correctable/same-inputs/stale/deadline), cancellation |
| `test_pipeline.py` | Ordering, events + snapshot ids, stale filtering, PARTIAL/FAILED/STALE, consumer failure, cancellation |
| `test_ollama_real.py` | **Opt-in only** (`RUN_REAL_OLLAMA_TESTS=1`): plain completion, small schema, model-not-found, real analyzer end-to-end |

Run the unit suite with `PYTHONPATH=app .venv/bin/python -m pytest app -q`
from `fastapi-poe/` (no Ollama or Laya needed). Real-run records:
adapter tests 4 passed in 33 s; full pipeline smoke with the real model
reached `COMPLETE` 3/3 in 11.9 s warm (an earlier run was `PARTIAL` —
validator false positives above, since fixed).
