# `input_classification`

Intent-classification layer for the Prompt Optimizer Engine. It answers one
question for a settled prompt: **which strategy family should downstream
analysis use?** The layer is model-agnostic; Laya is currently the only adapter.

```
full prompt ──▶ truncate (classifier view only) ──▶ model.predict (off-loop)
                                                        │
                                   probabilities ◀──────┘
                                        │
              validate ──▶ recalibrate ──▶ rank ──▶ accept threshold + margin
                                        │
                          RESOLVED / LOW_CONFIDENCE / ERROR
                                        │
                             IntentClassificationResult
```

Input handling decides *when* classification runs; this module decides *what*
the prompt means. Invalid or too-short text must be filtered by
`input_handling` before it reaches this layer.

## Requirements covered

| Requirement | How this module contributes |
| --- | --- |
| FR-02 | Maps a prompt to one of the supported intents with a calibrated confidence. |
| FR-10 | Cheap enough to run again after every settled edit; stale results are discarded by the caller using snapshot IDs. |
| FR-13 | Reports `LOW_CONFIDENCE` with a `best_guess` instead of silently guessing, so the UI can ask for clarification. |
| FR-06 | The default Laya checkpoint is English. |
| R2 | Constrains output to a fixed intent set, applies confidence + margin thresholds, and falls back to `GENERAL` when uncertain. |
| R1 | Truncates the model view to a bounded character budget while preserving the caller's full prompt. |
| NFR-03 | Results never contain the prompt text and are safe to log in eval mode. Error text contains only a stage name and exception type, never the exception message. |
| NFR-05 | `IntentClassifier` is a protocol; only the Laya adapter knows Laya. Other backends can implement the same contract. |

## Public API

Everything below is re-exported from `agent.input_classification`
(`app/agent/input_classification/__init__.py`).

| Symbol | Kind | Purpose |
| --- | --- | --- |
| `Intent` | `StrEnum` | `SOFTWARE_DEVELOPMENT`, `SUMMARIZATION`, `LEARNING_CONCEPT`, `GENERAL`. |
| `ClassificationStatus` | `StrEnum` | `RESOLVED`, `LOW_CONFIDENCE`, `ERROR`. |
| `IntentClassificationResult` | frozen Pydantic model | The only value returned by `classify()`. |
| `IntentClassifier` | runtime-checkable `Protocol` | Contract every classifier implements. |
| `LayaIntentClassifier` | class | Adapter for the Laya model. |
| `ClassifierConfig` | frozen Pydantic model | Thresholds, temperature and truncation budget. |
| `build_laya_question` | function | Builds the typed `choice` question sent to Laya. |

`extract_probabilities`, `validate_distribution`, `recalibrate`,
`truncate_head_tail` and `decide` are public in their modules but are not
re-exported from the package.

## Components

### `intent_interface.py` — the contract

#### `Intent`

```python
SOFTWARE_DEVELOPMENT = "software_development"
SUMMARIZATION        = "summarization"
LEARNING_CONCEPT     = "learning_concept"
GENERAL              = "general"
```

`GENERAL` is both a real answer and the mandatory fallback value. Future
intents (for example data extraction) are added here and in `INTENT_CRITERIA`;
nothing downstream needs to change to read `intent`.

#### `ClassificationStatus`

| Status | Meaning | `intent` value |
| --- | --- | --- |
| `RESOLVED` | The model decided above the thresholds. | The model's answer. |
| `LOW_CONFIDENCE` | Blurry top-1 or small margin. | Always `GENERAL`. |
| `ERROR` | The classifier failed. | Always `GENERAL`. |

Use `result.is_fallback` when the distinction matters: it is true for both
`LOW_CONFIDENCE` and `ERROR`, false only for a `RESOLVED` answer. A prompt that
is explicitly classified as `GENERAL` is therefore *not* a fallback.

#### `IntentClassificationResult`

```python
intent: Intent
status: ClassificationStatus
confidence: float | None = None   # calibrated top-1 probability, 0..1
best_guess: Intent | None = None  # LOW_CONFIDENCE only
error: str | None = None          # ERROR only
model: str = ""                   # checkpoint / backend that answered
latency_ms: float = 0.0           # >= 0
truncated: bool = False           # the model saw a shortened view
```

The model is frozen, so a result cannot be changed after delivery. A validator
enforces the shape, which means invalid combinations are rejected at
construction:

1. `RESOLVED` must not carry `error` or `best_guess`.
2. Every non-`RESOLVED` result must use `intent=GENERAL`.
3. `LOW_CONFIDENCE` requires `best_guess` and must not carry `error`.
4. `ERROR` requires a non-empty `error`, and must not carry `best_guess` or
   `confidence`.

`confidence`, when present, is also checked to be within `[0, 1]`.

Prefer the constructors over `__init__`:

```python
IntentClassificationResult.resolved(Intent.SUMMARIZATION, confidence=0.9, model=...)
IntentClassificationResult.low_confidence(Intent.SOFTWARE_DEVELOPMENT, confidence=0.4)
IntentClassificationResult.failed("model_call: RuntimeError")
```

**Privacy:** the result has no prompt/text/body field. That is deliberate
(NFR-03), and `test_result_never_carries_prompt_text` guards it. The adapter
also keeps exception messages out of `error`, because libraries often echo
their input back in error text.

#### `IntentClassifier`

```python
async def warmup() -> None       # may raise; load the model once at startup
async def classify(prompt: str) -> IntentClassificationResult
async def aclose() -> None
```

The three rules every implementation must follow:

1. `classify()` never raises (except `asyncio.CancelledError`). Failures become
   an `ERROR` result with an explicit message.
2. `intent` is always safe to use as-is; on `LOW_CONFIDENCE` and `ERROR` it is
   `GENERAL`.
3. The result never contains the prompt text.

`classify()` receives the **full original prompt**. Any shortening is internal
to the classifier and is only visible through `truncated`.

`LayaIntentClassifier` passes `isinstance(..., IntentClassifier)` because the
protocol is `runtime_checkable`.

### `policy.py` — model-independent decision logic

#### `ClassifierConfig`

| Field | Default | Meaning |
| --- | --- | --- |
| `accept_threshold` | `0.60` | Minimum calibrated top-1 probability. |
| `min_margin` | `0.15` | Minimum gap between top-1 and top-2. |
| `temperature` | `1.0` | Recalibration temperature; `1.0` changes nothing. Must be finite and `> 0`. |
| `max_state_chars` | `1200` | Character budget for the classifier view. Must be `> 100`. |

Pydantic rejects non-finite values (`NaN`, `inf`) for these fields. Every
number is a **placeholder** until EXP-02 fits it on the dev split.

The character budget is deliberately under Laya's prompt capacity: the question
plus option text costs roughly 82 tokens, leaving about 430 of the 512-token
context for the prompt (roughly 1400 characters at ~3.3 chars/token).

#### `validate_distribution(probabilities, tolerance=1e-3)`

The contract every extractor's output must satisfy; raises `ValueError`
otherwise. It requires:

1. exactly the four `Intent` values, each present once;
2. every value finite and within `[0, 1]`;
3. the values sum to `1` within `SUM_TOLERANCE` (`1e-3`).

The tolerance accounts for Laya rounding probabilities to 4 decimals. Invalid
data is rejected, never repaired. `decide()` calls this before anything else,
so any extractor — not just the Laya one — is held to the same contract.

#### `recalibrate(probabilities, temperature)`

Computes `p_i ** (1/T)` and renormalises, which is equivalent to dividing the
logits by `T`. `T > 1` flattens an over-confident model; `T < 1` sharpens it;
`T = 1` changes nothing.

The calculation runs in log space, so a very small `T` cannot underflow to zero
and an exact `0.0` probability stays zero. It rejects (does not repair) an empty
list, non-finite values, negative values, an all-zero distribution, and a
`temperature` that is non-finite or `<= 0`; each raises `ValueError`.

#### `truncate_head_tail(text, max_chars, head_ratio=0.6)`

Returns `(view, was_truncated)`. Text at or below the budget is returned
unchanged. Longer text keeps 60% of the budget from the head and the rest from
the tail, joined by `" … "`. Keeping the tail matters because a pasted document
is often followed by the real instruction ("… summarise this").

The caller's original text is never modified. The pipeline still carries the
full prompt; only the model sees the shortened view.

#### `decide(probabilities, config)`

Returns `Decision(best, confidence, margin, resolved)`.

1. Calls `validate_distribution(probabilities)`: the mapping must cover every
   `Intent` exactly once with valid, normalised values, otherwise `ValueError`.
2. Probabilities are recalibrated with `config.temperature`.
3. The list is ranked by probability descending; ties follow `Intent` order for
   determinism.
4. `margin = top1 - top2`.
5. `resolved` is true only when `top1 >= accept_threshold` **and**
   `margin >= min_margin`. A high top-1 with a small margin is still blurry.

### `laya_classification.py` — the Laya adapter

This is the only file that knows Laya's API.

| Constant | Value / purpose |
| --- | --- |
| `DEFAULT_CHECKPOINT` | `convaiinnovations/laya` (English, ModernBERT-large, ~512-token budget). |
| `INTENT_CRITERIA` | One sentence per intent, sent as the option text. Treat wording as a versioned artifact and evaluate changes on the dev split. |
| `QUESTION_KEY` | `"intent"`. |

`build_laya_question()` returns the documented `choice` shape:

```python
{
    "intent": {
        "type": "choice",
        "instructions": "What does the user want an AI assistant to help with?",
        "criteria": {intent.value: description, ...},
    }
}
```

#### `extract_probabilities(raw)`

Converts a real Laya `predict()` answer into `{Intent: probability}`. It reads
the shape confirmed by the probe run:

```python
raw["answers"]["intent"]["probabilities"] == {
    "software_development": 0.9441,
    "summarization": 0.0134,
    "learning_concept": 0.0215,
    "general": 0.0209,
}
```

The function only handles the **shape**; it does not repair values or
renormalise. Validation happens in `decide()` via `validate_distribution`, so
the same contract applies to any injected extractor.

It deliberately ignores `raw["answers"]["intent"]["choice"]` (just the argmax)
and Laya's own `confidence` (which is not the top probability;
`answer_confidence` is). Calibration is this module's job. Whether Laya's
confidence separates right from wrong better is an EXP-02 question.

Failure modes are explicit `ValueError`s:

- a missing/unexpected answer shape;
- an option name that is not a member of `Intent`.

The adapter turns either into an `ERROR` result (`extract: ValueError`), not an
exception.

`LayaIntentClassifier` has injectable seams for tests:

```python
LayaIntentClassifier(
    config: ClassifierConfig | None = None,
    *,
    checkpoint=DEFAULT_CHECKPOINT,
    extract: Callable[[Any], Mapping[Intent, float]] = extract_probabilities,
    loader: Callable[[str], Any] = _default_loader,
)
```

#### Lifecycle

| Method | Behaviour |
| --- | --- |
| `warmup()` | Loads the checkpoint with `asyncio.to_thread`, because a cold build blocks for seconds. |
| `classify(prompt)` | Runs one prediction and returns an `IntentClassificationResult`. Never raises except `CancelledError`. |
| `aclose()` | Drops the model reference. |

`classify()` before `warmup()` returns an `ERROR` result
(`"not_ready: classifier not warmed up"`), not an exception.

#### What `classify()` does

1. Start a latency timer and set the current stage to `prepare`.
2. Fail fast if the model is not loaded (`_NotReady`).
3. Compute the classifier view with `truncate_head_tail(...)`.
4. Run `agent.predict({"body": view}, build_laya_question())` inside
   `asyncio.to_thread`, so blocking inference does not stall debounce timers.
5. Convert raw output with `extract(...)`, then call `decide(...)`, which
   validates the distribution, recalibrates and applies the thresholds.
6. Build a `RESOLVED` or `LOW_CONFIDENCE` result with `confidence`, `model`,
   `latency_ms` and `truncated`.
7. On any other exception, return `IntentClassificationResult.failed(...)` with
   `"{stage}: {ExceptionType}"`. The exception **message** is never included;
   full detail goes to `logger.debug(..., exc_info=True)` only. `CancelledError`
   is re-raised.

Stages are `prepare`, `model_call`, `extract`, `decide` and `result`, so the
error string localises where the failure happened. Because `truncated` is
tracked independently of the try block, a failure after truncation still
reports `truncated=True`.

`_default_loader` sets `USE_TF=0` before importing `transformers`/`laya`; the
model card documents a TensorFlow-probing deadlock during construction.

### `probe_laya.py` — EXP-02 discovery script

The extractor was written against a real probe run, but the script remains the
way to inspect raw model output when the checkpoint, option wording or Laya
version changes. It loads the checkpoint, discards a warm-up prediction, then
runs five representative prompts (code, summarization, explanation, general,
mixed). For each it prints the prompt, latency, the Python type of the raw
answer, and the answer as indented JSON.

```bash
cd fastapi-poe/app
../.venv/bin/python -m agent.input_classification.probe_laya
```

or from `fastapi-poe/`:

```bash
PYTHONPATH=app .venv/bin/python -m agent.input_classification.probe_laya
```

Use the output to confirm the `answers.<question>.probabilities` shape before
changing `extract_probabilities()`, and to collect the samples used for
calibration.

## Wiring with `input_handling`

The two modules meet at `LatestWinsScheduler.submit`, which receives an
`InputSnapshot`; the scheduler's `process` must return the classification for
`snapshot.text`:

```python
import asyncio

from agent.input_classification import LayaIntentClassifier
from input_handling import InputPipeline, LatestWinsScheduler

classifier = LayaIntentClassifier()

scheduler = LatestWinsScheduler(
    process=lambda snap: classifier.classify(snap.text),  # full prompt, verbatim
    is_current=lambda sid: pipeline.is_current(sid),      # late-bound; set below
    on_result=lambda snap, result: render(snap.id, result),
    on_error=lambda snap, exc: show_error(snap.id, exc),
    on_stale=lambda snap, result: count_stale(snap.id),   # optional metrics hook
)
pipeline = InputPipeline(
    scheduler.submit,
    debounce_s=0.3,
    on_invalid=lambda sid, result: show_validation_error(sid, result.reason),
)

await classifier.warmup()
scheduler.start()
```

Important properties of this seam:

- **Only valid, settled text arrives.** `InputPipeline` drops empty/too-short/
  too-long text, so the classifier does not need to validate length.
- **Text is verbatim.** `normalize()` is used for counting and dedupe only; the
  classifier receives `snapshot.text` as typed (R8).
- **No extra `to_thread`.** `classify()` already offloads the blocking model
  call, so the scheduler's `process` can call it directly.
- **Latest wins.** A slow classification that finishes after newer input is
  dropped via `pipeline.is_current(snapshot.id)`. It is passed to `on_stale`
  when that hook is supplied, which makes wasted work observable.
- **Failures are results.** Because `classify()` never raises (except
  cancellation), a model failure arrives at `on_result` as `ERROR`/`GENERAL`;
  `on_error` is reserved for unexpected adapter or wiring bugs.
- **No persistence.** Neither layer stores prompt text beyond the live objects
  (NFR-03).

`app/test_input_flow.py` exercises this seam with the real pipeline, scheduler
and Laya adapter: verbatim text flow, invalid input never reaching the
classifier, latest-wins with a slow model (including the stale hook),
failure-as-result, and whitespace-only dedupe.

## Tests

`app/agent/input_classification/test_input_classification.py` covers:

- the three outcomes (`RESOLVED`, `LOW_CONFIDENCE`, `ERROR`);
- explicit `GENERAL` versus a fallback;
- failures and classify-before-warmup;
- the real Laya answer shape and the five recorded probe samples under the
  placeholder thresholds;
- unexpected answer shapes and unknown option names becoming `ERROR` results;
- error results never leaking prompt text, even if the library echoes it;
- the `truncated` flag surviving a failure;
- blocking `predict` not blocking the event loop;
- head+tail truncation of long prompts (and short text being left alone);
- the question shape sent to Laya;
- result invariants and the no-prompt-text guarantee;
- protocol conformance;
- threshold/margin/temperature behaviour in `policy`;
- invalid distributions becoming `ERROR` results, and missing intents being
  rejected;
- `recalibrate` rejecting invalid input/temperature, preserving zeros and
  surviving a tiny temperature;
- `ClassifierConfig` rejecting non-finite numbers.

Run from `fastapi-poe/`:

```bash
.venv/bin/python -m pytest app/agent/input_classification/test_input_classification.py -q
.venv/bin/python -m pytest app/test_input_flow.py -q
```

## Invariants and gotchas

- **Call `warmup()` first.** Otherwise every classification is an `ERROR`.
- **Never wrap `classify()` in another `asyncio.to_thread`.** It already does its
  own offloading; nesting just adds latency.
- **Do not swallow `asyncio.CancelledError`.** It is the one exception allowed
  to escape.
- **`truncated` is informational.** It only says the model saw a shortened
  view; the snapshot and any user-facing text remain complete.
- **`confidence` is calibrated, not raw.** Recalibration is applied inside
  `decide()`; the value in the result is the calibrated top-1 probability.
- **Thresholds are placeholders.** Do not treat `0.60` / `0.15` as final until
  EXP-02 calibrates them on the dev split.
- **The result set is closed.** Adding an intent means updating `Intent`,
  `INTENT_CRITERIA` and the extractor's expected distribution; `decide()`
  already rejects an incomplete enum.
- **Error text is `stage: ExceptionType` only.** Never add the exception
  message to `result.error`: libraries often echo their input, which would put
  prompt fragments into a result that may be logged or shown. Full detail is
  available at DEBUG level and may contain prompt fragments, so it is off by
  default (the explicit `--debug` exception to NFR-03).
- **The extractor trusts Laya's key names.** It reads
  `answers.<QUESTION_KEY>.probabilities`; if Laya changes that shape, the
  adapter fails visibly as `extract: ValueError` instead of guessing.
- **Probabilities must be a valid distribution.** Missing/extra intents,
  non-finite values, values outside `[0, 1]`, and sums more than `1e-3` away
  from `1` are rejected, not repaired.
- **English only for now.** FR-07 (Arabic) is out of scope for v1; the current
  checkpoint is English.
