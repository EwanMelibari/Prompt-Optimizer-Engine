# Prompt Optimizer Engine (`fastapi-poe`)

Text-only V1 engine: a settled user prompt is classified (intent), analysed
for grounded requirements/constraints, then rewritten into exactly three
alternatives — **decomposition**, **context_injection** and
**structured_reasoning** — validated deterministically, and delivered with
progress events. The runtime LLM is a **local Ollama model**
(`qwen3.5:4b` by default); there is no cloud fallback.

```
InputSnapshot → IntentClassifier → RequirementAnalyzer (1 LLM call)
              → PromptGenerator (3 independent concurrent requests)
              → OutputValidator → PipelineResult (COMPLETE | PARTIAL | FAILED)
```

## Setup

```bash
cd fastapi-poe
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# optional, for the Laya intent classifier (installs torch/transformers):
# .venv/bin/pip install laya
```

All imports assume `app/` is the import root (the existing convention:
`agent.*` and `input_handling.*` are top-level packages under it), so run
Python with `PYTHONPATH=app` from this directory.

## Ollama (default runtime provider)

```bash
ollama serve                 # if the server is not already running
ollama list                  # confirm the exact installed model tag
ollama pull qwen3.5:4b       # only if it is missing — do not re-download otherwise
```

Configuration is environment-based; see `.env.example`. Defaults:
`LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`,
`OLLAMA_MODEL=qwen3.5:4b`, `LLM_MAX_CONCURRENT_REQUESTS=1`,
`LLM_REQUEST_TIMEOUT_S=120`. Copy the example to `.env` only if your
shell/tooling loads it (no loader is bundled), or export the variables.
No API key is needed or sent. If Ollama is down, calls fail as safe
`provider_error` results — the engine never silently calls a cloud model.

Notes verified against Ollama 0.40.21 + `qwen3.5:4b`:

- JSON Schema structured output is sent as `/api/chat`'s `format` field and
  was accepted, including the analyzer's Pydantic schema with `$defs/$ref`.
- The adapter sends `think: false`: this model's thinking mode defaults on
  and otherwise spends the entire token budget on the discarded thinking
  trace, returning empty content.
- A cold model load took ~33 s in probing. Warm the model once
  (`ollama run qwen3.5:4b "hi"`) or expect the first request to be slow;
  stage timeouts are placeholders until measured (EXP-04/05).

### Concurrency

The three generation requests are always independent and concurrently
scheduled in the generator. Actual inference is capped at the Ollama
adapter by `LLM_MAX_CONCURRENT_REQUESTS` (default **1**, conservative for a
local 4B model on a 6 GB GPU). To test 2: set it to `2`, run the same
pipeline prompt a few times with `nvidia-smi` watched, and compare wall
time/memory. Local probe (3 short concurrent completions): limit 1 ≈ 1.5 s,
limit 2 ≈ 1.5 s — no gain measured, GPU ~3.9/6 GB used. Keep 1 unless your
hardware shows a real throughput win.

## Run the app

```bash
PYTHONPATH=app .venv/bin/python -m uvicorn main:app --port 8000
curl http://127.0.0.1:8000/health   # provider/model configuration (no LLM call)
```

`/health` reports configuration only; it never calls the model.

## Use the pipeline in code

```python
import asyncio
from agent.input_classification import LayaIntentClassifier
from agent.llm import ProviderSettings, build_pipeline
from input_handling import InputPipeline, InputSnapshot, LatestWinsScheduler

async def main():
    classifier = LayaIntentClassifier()
    pipeline = build_pipeline(ProviderSettings.from_env(), classifier=classifier)
    await classifier.warmup()  # Laya must be warmed up before classify(); see input_classification docs
    scheduler = LatestWinsScheduler(
        process=lambda snap: pipeline.run(snap, is_current=lambda sid: input_pipeline.is_current(sid),
                                          on_event=render_event),
        is_current=lambda sid: input_pipeline.is_current(sid),
        on_result=lambda snap, result: render(snap.id, result),
        on_stale=lambda snap, result: None,  # optional metrics hook
    )
    input_pipeline = InputPipeline(scheduler.submit, debounce_s=0.3)
    scheduler.start()
    input_pipeline.submit_text("write a python script that parses logs ...")
    await asyncio.sleep(...)
    await scheduler.aclose()
```

Simpler: `PromptPipeline.run(snapshot, is_current=..., on_event=...)` matches
the scheduler's `process` signature directly. Events
(`intent_ready`, `analysis_ready`, `alternative_ready`, `pipeline_completed`)
carry the snapshot id; stale events are dropped by the pipeline before they
reach your consumer. See `app/agent/llm/pipeline.py`.

## Tests

```bash
# Unit suite (no Ollama server, no Laya model needed):
PYTHONPATH=app .venv/bin/python -m pytest app -q

# Real Ollama integration (separate, opt-in; small requests only):
PYTHONPATH=app RUN_REAL_OLLAMA_TESTS=1 .venv/bin/python -m pytest app/agent/llm/test_ollama_real.py -v
```

## Layout

| Module | Responsibility |
| --- | --- |
| `app/input_handling/` | Debounce → validate → snapshot → latest-wins scheduling |
| `app/agent/input_classification/` | Intent contract + Laya adapter + decision policy |
| `app/agent/llm/client.py` | Provider-independent `LLMClient`/`LLMRequest` + safe error types |
| `app/agent/llm/ollama.py` | Ollama `/api/chat` adapter (schema `format`, `think:false`, semaphore) |
| `app/agent/llm/config.py` | Env settings + `build_pipeline` wiring (one shared client) |
| `app/agent/llm/analysis.py` | Requirement analysis: 1 LLM call + deterministic grounding |
| `app/agent/llm/grounding.py` | Evidence/specifics heuristics shared by analysis + validation |
| `app/agent/llm/strategies.py` | The three fixed strategy definitions (pure data) |
| `app/agent/llm/generation.py` | 3 independent concurrent requests, ≤1 correction retry |
| `app/agent/llm/validation.py` | Deterministic output validation (no LLM) |
| `app/agent/llm/pipeline.py` | Stage orchestration, progress events, COMPLETE/PARTIAL/FAILED |
| `app/agent/llm/errors.py` | Content-free `GenerationError` contract |

## Limitations (V1, known)

- Validation and grounding are heuristics, not semantic proofs: paraphrases
  can false-positive, fluent drift can pass. Intent/scope preservation is a
  golden-dataset evaluation concern.
- English only; text only; exactly three fixed strategies, always all applied.
- Timeouts/thresholds are placeholders until EXP-02/04/05 are measured.
- Small local models can still produce invalid output; the retry/validation
  boundary contains it as a per-strategy error instead of crashing.
