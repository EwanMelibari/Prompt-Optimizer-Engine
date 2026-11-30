# `input_handling`

Pre-classification input handling for the Prompt Optimizer Engine. It turns a raw stream of text changes into a bounded sequence of immutable work units, prioritizing the latest settled input. 

```
text changes ──▶ debounce ──▶ dedupe ──▶ version ──▶ validate ──▶ snapshot ──▶ schedule
                                                         │
                                                         └──▶ on_invalid (optional hook)
```

The module is interface-independent (NFR-05): it knows nothing about the terminal, HTTP, or any model. It only exposes callbacks.

## Requirements covered

| Requirement | How this module contributes |
| --- | --- |
| FR-01, FR-08, FR-10 | Feedback starts from the *settled* text after every edit, not just the first one. |
| FR-11, R3 | Monotonic snapshot IDs and `is_current()` let later stages discard stale results. |
| FR-12, R9 | `validate()` suppresses work below `MIN_WORDS` (5 words). |
| NFR-03 | `close()` / `aclose()` purge pending text, pending snapshots, and timers. |
| R1 | Trailing-edge debouncing plus a single pending slot bound the amount of work. |
| R7 | `LatestWinsScheduler` keeps at most **one running + one pending** job. |
| R8 | `normalize()` is used for counting/dedupe only; downstream text is never rewritten. |

## Public API

Everything below is re-exported from `input_handling` (`app/input_handling/__init__.py`).

| Symbol | Kind | Purpose |
| --- | --- | --- |
| `Debouncer` | class | Collapse a burst of text updates into one trailing-edge callback. |
| `InputPipeline` | class | Orchestrate debounce → dedupe → version → validate → snapshot. |
| `InputSnapshot` | frozen dataclass | The immutable unit of work passed downstream. |
| `validate(text, *, min_words=5, max_chars=4000)` | function | Return a `ValidationResult`. |
| `normalize(text)` | function | Collapse whitespace runs; used for counting and change detection. |
| `ValidationResult` | frozen dataclass | `valid`, `word_count`, optional `reason`. |
| `InvalidReason` | `StrEnum` | `EMPTY`, `TOO_SHORT`, `TOO_LONG`. |
| `LatestWinsScheduler[R]` | class | One worker that runs snapshots to completion and drops stale results. |

## Components

### `snapshot.py` — `InputSnapshot`

```python
@dataclass(frozen=True, slots=True)
class InputSnapshot:
    id: int
    text: str
    created_at: float  # time.monotonic() at creation
```

- `id` is a **per-session monotonic integer** assigned by `InputPipeline`. It is the only information result selection needs: a result is displayable iff its snapshot ID is still the latest.
- `text` is preserved verbatim. Whitespace normalization never reaches downstream stages.
- Frozen + slotted so no stage can mutate what another stage reads.

### `input_validation.py` — validation rules

Constants: `MIN_WORDS = 5` (FR-12), `MAX_CHARS = 4_000` (placeholder; tune after EXP-01 to bound context size, R1).

```python
normalize(text) -> str          # " ".join(text.split())
validate(text, *, min_words=MIN_WORDS, max_chars=MAX_CHARS) -> ValidationResult
```

Evaluation order and edge cases:

1. Whitespace-only / empty text → `valid=False`, `reason=EMPTY`, `word_count=0`.
2. `len(text) > max_chars` → `TOO_LONG`. The character limit is measured on the **raw** text.
3. Fewer than `min_words` whitespace-separated words → `TOO_SHORT`.
4. Otherwise `valid=True`, with the word count of the normalized text.

Notes:

- `normalize()` is used **only** for word counting and change detection; the text sent downstream is never rewritten (R8).
- Both limits are overridable per `InputPipeline` instance, while `validate()` can also be called standalone.
- `ValidationResult` and `InvalidReason` are immutable, so hooks may safely retain them.

### `input_debouncing.py` — `Debouncer`

```python
Debouncer(delay_s: float, callback: Callable[[str], None], loop: asyncio.AbstractEventLoop | None = None)
```

- **Trailing edge:** `submit(text)` stores the latest text and cancels/replaces the pending `loop.call_later` timer. `callback(text)` fires `delay_s` after the *last* submit. `submit()` is O(1) and non-blocking, so it is safe on every keystroke.
- `flush()` fires immediately if text is pending (explicit user trigger).
- `close()` cancels the timer and purges the buffer (NFR-03).
- `delay_s` must be positive, otherwise `ValueError`.
- **Event-loop affinity:** construct and use the debouncer in the loop's thread. From another thread, hand updates over with `loop.call_soon_threadsafe(debouncer.submit, text)`. The loop is captured at construction (explicit `loop` argument or `asyncio.get_running_loop()`).

### `input_pipeline.py` — `InputPipeline`

```python
InputPipeline(
    submit_snapshot: Callable[[InputSnapshot], None],
    *,
    debounce_s: float,
    on_invalid: Callable[[int, ValidationResult], None] | None = None,
    min_words: int = MIN_WORDS,
    max_chars: int = MAX_CHARS,
)
```

| Method | Behavior |
| --- | --- |
| `submit_text(text)` | Forward every raw text change to the debouncer. Cheap and non-blocking. |
| `flush()` | Fire the debouncer now. |
| `close()` | Close the debouncer and clear the dedupe key. |
| `latest_id` (property) | ID of the most recently settled change. |
| `is_current(snapshot_id)` | True iff the ID is still the latest. Used for stale-result rejection. |

`_on_settled(text)` implements the core policy:

1. `key = normalize(text)`. If `key == self._last_key`, return: a whitespace-only edit is not a real change, so existing results stay valid.
2. Store the new key and allocate a **new ID for every settled change, valid or not**. This is deliberate: if IDs were assigned only to valid input, deleting text down to three words would leave older suggestions "current" for text that no longer exists.
3. `validate()` the raw text. On failure, call `on_invalid(snapshot_id, result)` if configured and stop.
4. On success, call `submit_snapshot(InputSnapshot(snapshot_id, text, time.monotonic()))`.

### `scheduler.py` — `LatestWinsScheduler[R]`

```python
LatestWinsScheduler(
    process: Callable[[InputSnapshot], Awaitable[R]],
    is_current: Callable[[int], bool],
    on_result: Callable[[InputSnapshot, R], None],
    on_error: Callable[[InputSnapshot, Exception], None] | None = None,
    on_stale: Callable[[InputSnapshot, R], None] | None = None,
)
```

- `start()` launches a single worker task (no-op if one already exists).
- `submit(snapshot)` overwrites the single pending slot and wakes the worker. Intermediate snapshots arriving while a job runs are coalesced away; the newest one wins.
- **A running job is never cancelled due to newer input. During shutdown, the worker is cancelled and its pending work is discarded.**, so there are no cancellation states to manage. It runs to completion; its result is delivered via `on_result` only if `is_current(snapshot.id)` is still true, otherwise `on_stale` is called (hooks for counting wasted work) and the result is dropped (FR-11, R3).
- Exceptions from `process` are passed to `on_error` only when the snapshot is still current, and the worker always stays alive.
- `await aclose()` purges the pending snapshot, cancels the worker, and swallows `CancelledError`.
- `process` **must not block the event loop**. In-process CPU/GPU inference should be wrapped with `asyncio.to_thread(...)`; otherwise debounce timers stall while the model runs.

## Wiring example

```python
import asyncio

from input_handling import InputPipeline, LatestWinsScheduler

async def process(snapshot):
    # For CPU/GPU work: return await asyncio.to_thread(my_model, snapshot.text)
    return await my_async_analysis(snapshot.text)

scheduler = LatestWinsScheduler(
    process=process,
    is_current=lambda sid: pipeline.is_current(sid),  # late-bound closure
    on_result=lambda snap, result: render(snap, result),
)
pipeline = InputPipeline(
    scheduler.submit,
    debounce_s=0.3,
    on_invalid=lambda sid, result: show_validation_error(sid, result.reason),
)
scheduler.start()

pipeline.submit_text("write a python script that parses logs")
# ... on every keystroke: pipeline.submit_text(current_buffer)
# ... on explicit submit: pipeline.flush()
# ... on shutdown:
pipeline.close()
await scheduler.aclose()
```

> `my_async_analysis`, `render`, and `show_validation_error` are placeholders for your integration code. Invalid input is reported through `InputPipeline(on_invalid=...)`, not through the scheduler.

## Invariants and gotchas

- **At most one active inference:** one running job + one pending snapshot (R7). The scheduler never queues a backlog.
- **Stale by ID, not by content:** a result is displayable iff its snapshot ID is still `pipeline.latest_id`, which is also advanced on invalid edits.
- **No text mutation:** suggestions/analysis should operate on `snapshot.text` as typed (R8).
- **Loop threading:** `Debouncer` and `LatestWinsScheduler.start()` require a running event loop in the calling thread.
- **No persistence:** all state is in memory and is purged on `close()` / `aclose()` (NFR-03).
- **Validation order:** `TOO_LONG` takes precedence over `TOO_SHORT` when both apply.
- **IDs are per session:** counters start at 1 and are not reset by `close()`; create a fresh pipeline for a fresh session.

## Tests

`test_input_handling.py` covers validation rules, debounce collapsing, latest-wins coalescing without interrupting a running job, invalidation of older results after editing down to invalid text, and deduplication of whitespace-only edits.

Run from `fastapi-poe/`:

```bash
.venv/bin/python -m pytest app/input_handling/test_input_handling.py -q
```

All five tests pass. The tests use short real-time delays (0.02–0.4s), so timings are intentionally generous rather than mocking the clock.
