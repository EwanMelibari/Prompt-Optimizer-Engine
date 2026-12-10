import asyncio
import math
import time

import pytest
from pydantic import ValidationError

from agent.input_classification import (
    ClassificationStatus,
    ClassifierConfig,
    Intent,
    IntentClassificationResult,
    IntentClassifier,
    LayaIntentClassifier,
    build_laya_question,
)
from agent.input_classification.laya_classification import extract_probabilities
from agent.input_classification.policy import (
    decide,
    recalibrate,
    truncate_head_tail,
    validate_distribution,
)


def probs(sd=0.0, su=0.0, lc=0.0, ge=0.0):
    return {Intent.SOFTWARE_DEVELOPMENT: sd, Intent.SUMMARIZATION: su,
            Intent.LEARNING_CONCEPT: lc, Intent.GENERAL: ge}


class FakeAgent:
    def __init__(self, answer=None, delay=0.0, boom=None):
        self.answer, self.delay, self.boom, self.calls = answer, delay, boom, []

    def predict(self, state, questions):
        self.calls.append((state, questions))
        time.sleep(self.delay)  # blocking on purpose
        if self.boom:
            raise self.boom
        return self.answer


def make(agent, **cfg):
    return LayaIntentClassifier(
        ClassifierConfig(**cfg), extract=lambda raw: raw, loader=lambda checkpoint: agent
    )


async def ready(agent, **cfg):
    clf = make(agent, **cfg)
    await clf.warmup()
    return clf


PROMPT = "write a python function that parses nginx logs"


# ---- the contract's three outcomes -----------------------------------------
def test_resolved():
    async def go():
        clf = await ready(FakeAgent(probs(sd=0.9, su=0.04, lc=0.04, ge=0.02)))
        return await clf.classify(PROMPT)

    r = asyncio.run(go())
    assert r.status is ClassificationStatus.RESOLVED
    assert r.intent is Intent.SOFTWARE_DEVELOPMENT
    assert r.confidence == pytest.approx(0.9) and not r.is_fallback and r.error is None


def test_blurry_moves_to_general_but_keeps_best_guess():
    async def go():
        clf = await ready(FakeAgent(probs(sd=0.40, su=0.25, lc=0.20, ge=0.15)))
        return await clf.classify(PROMPT)

    r = asyncio.run(go())
    assert r.status is ClassificationStatus.LOW_CONFIDENCE
    assert r.intent is Intent.GENERAL and r.best_guess is Intent.SOFTWARE_DEVELOPMENT
    assert r.is_fallback


def test_explicit_general_is_not_a_fallback():
    async def go():
        clf = await ready(FakeAgent(probs(sd=0.03, su=0.03, lc=0.04, ge=0.90)))
        return await clf.classify("what should I cook tonight")

    r = asyncio.run(go())
    assert r.intent is Intent.GENERAL and r.status is ClassificationStatus.RESOLVED
    assert not r.is_fallback


def test_laya_failure_moves_to_general_with_explicit_message_and_never_raises():
    async def go():
        clf = await ready(FakeAgent(boom=RuntimeError("CUDA out of memory")))
        return await clf.classify(PROMPT)

    r = asyncio.run(go())
    assert r.status is ClassificationStatus.ERROR and r.intent is Intent.GENERAL
    assert r.error == "model_call: RuntimeError"  # stage + exception TYPE, never its text
    assert r.confidence is None and r.best_guess is None


def test_classify_before_warmup_is_an_error_result():
    r = asyncio.run(make(FakeAgent(probs(ge=1.0))).classify(PROMPT))
    assert r.status is ClassificationStatus.ERROR and "warmed up" in r.error


# ---- the real extractor, on probabilities copied from the real probe run -----
# (software_development, summarization, learning_concept, general)
REAL = {
    "nginx": (0.9441, 0.0134, 0.0215, 0.0209),
    "solar": (0.0118, 0.9603, 0.0109, 0.0171),
    "attention": (0.4552, 0.0322, 0.4655, 0.0471),
    "chicken": (0.349, 0.0805, 0.1359, 0.4347),
    "py_summary": (0.3324, 0.4699, 0.1469, 0.0508),
}
NAMES = ("software_development", "summarization", "learning_concept", "general")


def laya_raw(sd, su, lc, ge):
    """Same shape as the real `predict()` output seen in the probe."""
    p = dict(zip(NAMES, (sd, su, lc, ge)))
    top = max(p, key=p.get)
    return {
        "model": "laya-rl-agent",
        "answers": {"intent": {"type": "choice", "choice": top, "probabilities": p,
                               "confidence": 0.5, "answer_confidence": p[top]}},
        "usage": {"truncated": False},
    }


def test_extractor_reads_the_real_laya_shape():
    got = extract_probabilities(laya_raw(*REAL["nginx"]))
    assert got == dict(zip(Intent, REAL["nginx"]))


def test_real_samples_with_the_placeholder_thresholds():
    """Characterisation, not a quality claim: documents what 0.60 / 0.15 do to 5 real answers."""
    cfg = ClassifierConfig(accept_threshold=0.60, min_margin=0.15)
    expected = {
        "nginx": (ClassificationStatus.RESOLVED, Intent.SOFTWARE_DEVELOPMENT),
        "solar": (ClassificationStatus.RESOLVED, Intent.SUMMARIZATION),
        "attention": (ClassificationStatus.LOW_CONFIDENCE, Intent.GENERAL),   # top 0.4655 < 0.60
        "chicken": (ClassificationStatus.LOW_CONFIDENCE, Intent.GENERAL),     # top 0.4347 < 0.60
        "py_summary": (ClassificationStatus.LOW_CONFIDENCE, Intent.GENERAL),  # margin 0.1375 < 0.15
    }

    async def go(key):
        clf = LayaIntentClassifier(cfg, loader=lambda c: FakeAgent(laya_raw(*REAL[key])))
        await clf.warmup()
        return await clf.classify(PROMPT)

    for key, (status, intent) in expected.items():
        r = asyncio.run(go(key))
        assert (r.status, r.intent) == (status, intent), key
    assert asyncio.run(go("attention")).best_guess is Intent.LEARNING_CONCEPT
    assert asyncio.run(go("py_summary")).best_guess is Intent.SUMMARIZATION


def test_unexpected_answer_shape_is_an_error_result():
    async def go():
        clf = LayaIntentClassifier(loader=lambda c: FakeAgent({"answers": {}}))
        await clf.warmup()
        return await clf.classify(PROMPT)

    r = asyncio.run(go())
    assert r.status is ClassificationStatus.ERROR and r.error == "extract: ValueError"


def test_unknown_option_name_is_an_error_result():
    bad = laya_raw(*REAL["nginx"])
    bad["answers"]["intent"]["probabilities"]["other"] = 0.1

    async def go():
        clf = LayaIntentClassifier(loader=lambda c: FakeAgent(bad))
        await clf.warmup()
        return await clf.classify(PROMPT)

    assert asyncio.run(go()).status is ClassificationStatus.ERROR


# ---- behaviour around the model call ---------------------------------------
def test_blocking_predict_does_not_block_the_event_loop():
    async def go():
        clf = await ready(FakeAgent(probs(sd=0.9, su=0.04, lc=0.04, ge=0.02), delay=0.15))
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.005)
                ticks += 1

        t = asyncio.create_task(ticker())
        await clf.classify(PROMPT)
        t.cancel()
        return ticks

    assert asyncio.run(go()) >= 10  # would be ~0 if predict ran on the loop


def test_long_prompt_is_shortened_for_laya_only():
    agent = FakeAgent(probs(su=0.9, sd=0.04, lc=0.04, ge=0.02))
    long_prompt = "START " + "x" * 5000 + " please summarise this END"

    async def go():
        clf = await ready(agent, max_state_chars=300)
        return await clf.classify(long_prompt)

    r = asyncio.run(go())
    body = agent.calls[0][0]["body"]
    assert r.truncated and len(body) <= 300
    assert body.startswith("START") and body.endswith("END")


def test_question_sent_to_laya_matches_the_documented_shape():
    q = build_laya_question()["intent"]
    assert q["type"] == "choice" and set(q["criteria"]) == {i.value for i in Intent}


# ---- contract invariants ---------------------------------------------------
def test_invariants_reject_inconsistent_results():
    with pytest.raises(ValueError):
        IntentClassificationResult(intent=Intent.GENERAL, status=ClassificationStatus.ERROR)  # no message
    with pytest.raises(ValueError):
        IntentClassificationResult(intent=Intent.SUMMARIZATION, status=ClassificationStatus.LOW_CONFIDENCE,
                                   best_guess=Intent.SUMMARIZATION)  # fallback must be GENERAL
    with pytest.raises(ValueError):
        IntentClassificationResult.resolved(Intent.SUMMARIZATION, error="x")


def test_result_never_carries_prompt_text():
    r = IntentClassificationResult.resolved(Intent.SUMMARIZATION)
    assert not any(k in ("prompt", "text", "body") for k in r.model_dump())


def test_laya_classifier_satisfies_the_protocol():
    assert isinstance(LayaIntentClassifier(), IntentClassifier)


# ---- policy ----------------------------------------------------------------
def test_small_margin_is_blurry_even_when_top_is_high():
    d = decide(probs(sd=0.46, su=0.44, lc=0.05, ge=0.05), ClassifierConfig(accept_threshold=0.40))
    assert not d.resolved  # "summarise this python code"


def test_temperature_flattens_overconfidence():
    flat = recalibrate([0.97, 0.01, 0.01, 0.01], 2.0)
    assert flat[0] < 0.97 and flat[0] == max(flat) and sum(flat) == pytest.approx(1.0)
    assert decide(probs(sd=0.70, su=0.10, lc=0.10, ge=0.10), ClassifierConfig()).resolved
    assert not decide(probs(sd=0.70, su=0.10, lc=0.10, ge=0.10), ClassifierConfig(temperature=4.0)).resolved


def test_truncate_short_text_untouched():
    assert truncate_head_tail("write a script", 300) == ("write a script", False)


# ---- error messages never carry prompt text (contract rule 3) ---------------
SECRET_PROMPT = "my secret codename zebra-17 needs a python script that parses logs"


def test_error_result_never_leaks_prompt_text_even_if_the_library_echoes_it():
    class Leaky:
        def predict(self, state, questions):
            raise ValueError(f"cannot tokenize: {state['body']}")

    async def go():
        clf = LayaIntentClassifier(loader=lambda c: Leaky(), extract=lambda r: r)
        await clf.warmup()
        return await clf.classify(SECRET_PROMPT)

    r = asyncio.run(go())
    assert r.status is ClassificationStatus.ERROR
    assert "zebra" not in r.model_dump_json()
    assert r.error == "model_call: ValueError"


def test_truncated_flag_survives_a_failure():
    agent = FakeAgent(boom=RuntimeError("boom"))

    async def go():
        clf = await ready(agent, max_state_chars=300)
        return await clf.classify("START " + "x" * 5000 + " END")

    r = asyncio.run(go())
    assert r.status is ClassificationStatus.ERROR and r.truncated is True


# ---- invalid model output is an ERROR result, never an exception -------------
@pytest.mark.parametrize(
    "bad",
    [
        probs(math.nan, 0.5, 0.3, 0.2),
        probs(math.inf, 0.5, 0.3, 0.2),
        probs(-0.5, 0.9, 0.3, 0.3),   # negative: used to be silently clamped
        probs(0.5, 0.1, 0.1, 0.1),    # sums to 0.8
        probs(0.0, 0.0, 0.0, 0.0),    # all zero
        probs(1.5, -0.2, -0.2, -0.1), # out of range
    ],
)
def test_invalid_distribution_becomes_an_error_result_not_an_exception(bad):
    async def go():
        clf = await ready(FakeAgent(bad))
        return await clf.classify(PROMPT)

    r = asyncio.run(go())
    assert r.status is ClassificationStatus.ERROR and r.intent is Intent.GENERAL
    assert r.error == "decide: ValueError"


def test_missing_intent_in_distribution_is_rejected():
    with pytest.raises(ValueError):
        validate_distribution({Intent.GENERAL: 1.0})


def test_real_probe_samples_satisfy_the_distribution_contract():
    for p in REAL.values():
        validate_distribution(dict(zip(Intent, p)))  # Laya's 4-decimal rounding is tolerated


# ---- recalibrate rejects instead of repairing --------------------------------
@pytest.mark.parametrize(
    "bad", [[math.nan, 0.5, 0.5], [math.inf, 0.1, 0.1], [-0.1, 0.6, 0.5], [0.0, 0.0, 0.0], []]
)
def test_recalibrate_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        recalibrate(bad, 1.0)


@pytest.mark.parametrize("t", [0.0, -1.0, math.nan, math.inf])
def test_recalibrate_rejects_invalid_temperature(t):
    with pytest.raises(ValueError):
        recalibrate([0.5, 0.5], t)


def test_recalibrate_keeps_zeros_and_survives_tiny_temperature():
    assert recalibrate([0.9, 0.1, 0.0, 0.0], 1.0) == pytest.approx([0.9, 0.1, 0.0, 0.0])
    sharp = recalibrate([0.9, 0.1, 0.0, 0.0], 1e-6)  # p ** 1e6 would underflow without log space
    assert sharp == pytest.approx([1.0, 0.0, 0.0, 0.0])


def test_config_rejects_non_finite_numbers():
    with pytest.raises(ValidationError):
        ClassifierConfig(temperature=math.inf)
    with pytest.raises(ValidationError):
        ClassifierConfig(accept_threshold=math.nan)