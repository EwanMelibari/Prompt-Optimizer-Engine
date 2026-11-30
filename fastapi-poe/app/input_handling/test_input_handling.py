import asyncio

from input_handling import (
    Debouncer,
    InputPipeline,
    InvalidReason,
    LatestWinsScheduler,
    validate,
)

TEXT = "write a python script that parses logs"  # 7 words


# ---- validation (FR-12) ----------------------------------------------------
def test_validation_rules():
    assert validate("").reason is InvalidReason.EMPTY
    assert validate("   \n\t ").reason is InvalidReason.EMPTY
    assert validate("one two three four").reason is InvalidReason.TOO_SHORT
    assert validate("one two three four five").valid
    assert validate("one  two\nthree\tfour five").valid  # whitespace-insensitive
    assert validate("word " * 2000).reason is InvalidReason.TOO_LONG


# ---- debounce --------------------------------------------------------------
def test_debounce_collapses_burst_into_last_text():
    async def scenario():
        fired = []
        d = Debouncer(0.03, fired.append)
        for t in ("a", "ab", "abc"):
            d.submit(t)
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.08)
        return fired

    assert asyncio.run(scenario()) == ["abc"]


# ---- pipeline + scheduler wiring -------------------------------------------
class Harness:
    def __init__(self, durations):
        self.durations = durations          # snapshot id -> seconds of fake work
        self.processed, self.delivered = [], []
        self.stale, self.invalid = [], []
        self.scheduler = LatestWinsScheduler(
            process=self._process,
            is_current=lambda i: self.pipeline.is_current(i),
            on_result=lambda s, r: self.delivered.append(s.id),
            on_stale=lambda s, r: self.stale.append(s.id),
        )
        self.pipeline = InputPipeline(
            self.scheduler.submit,
            debounce_s=0.02,
            on_invalid=lambda i, r: self.invalid.append((i, r.reason)),
        )
        self.scheduler.start()

    async def _process(self, snap):
        self.processed.append(snap.id)
        await asyncio.sleep(self.durations.get(snap.id, 0.02))
        return snap.text


def test_latest_wins_coalesces_and_never_interrupts():
    async def scenario():
        h = Harness({1: 0.2})  # snapshot 1 is slow
        h.pipeline.submit_text(TEXT)                 # -> snapshot 1 (slow, running)
        await asyncio.sleep(0.06)
        for extra in ("now", "now with", "now with more"):  # 2, 3, 4 arrive meanwhile
            h.pipeline.submit_text(f"{TEXT} {extra}")
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.4)
        await h.scheduler.aclose()
        return h

    h = asyncio.run(scenario())
    assert h.processed == [1, 4]   # 2 and 3 coalesced away; 1 ran to completion
    assert h.stale == [1]          # finished, but dropped: no longer the latest
    assert h.delivered == [4]


def test_editing_down_to_invalid_invalidates_older_results():
    async def scenario():
        h = Harness({1: 0.15})
        h.pipeline.submit_text(TEXT)        # snapshot 1, slow
        await asyncio.sleep(0.06)
        h.pipeline.submit_text("hi")        # settles as snapshot 2 (invalid)
        await asyncio.sleep(0.3)
        await h.scheduler.aclose()
        return h

    h = asyncio.run(scenario())
    assert h.invalid == [(2, InvalidReason.TOO_SHORT)]
    assert h.delivered == []               # result of 1 is stale: text no longer exists
    assert h.stale == [1]


def test_unchanged_text_is_not_reprocessed():
    async def scenario():
        h = Harness({})
        h.pipeline.submit_text(TEXT)
        await asyncio.sleep(0.1)
        h.pipeline.submit_text(TEXT + "   ")   # whitespace-only difference
        await asyncio.sleep(0.1)
        await h.scheduler.aclose()
        return h

    h = asyncio.run(scenario())
    assert h.processed == [1]
    assert h.delivered == [1]