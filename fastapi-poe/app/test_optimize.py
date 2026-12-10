"""POST /optimize tests (app/main.py). Fake pipeline via the lifespan seam:
no Laya load, no Ollama server, no per-request construction.

Run: PYTHONPATH=app .venv/bin/python -m pytest app/test_optimize.py -q
"""
import pytest

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    pytest.skip("fastapi not installed", allow_module_level=True)

from agent.input_classification import Intent, IntentClassificationResult
from agent.llm import (
    Constraint,
    ConstraintKind,
    FailureStage,
    FailureType,
    GeneratedAlternative,
    GenerationError,
    PipelineResult,
    PipelineStatus,
    RequirementAnalysisResult,
    Strategy,
)

import main

PROMPT = ("Write a python script that parses nginx logs and outputs a CSV "
          "summary in under 200 words, without using Java.")
GOOD = ("Write a python script that parses nginx logs. Output a CSV summary in under 200 words. "
        "Do not use Java. Explain each step briefly.")
CLASSIFICATION = IntentClassificationResult.resolved(Intent.SOFTWARE_DEVELOPMENT)
ANALYSIS = RequirementAnalysisResult(constraints=(
    Constraint(text="without using Java", kind=ConstraintKind.EXCLUSION,
               evidence="without using Java"),))


def make_result(status, alternatives=(), errors=()):
    return PipelineResult(
        snapshot_id=1, status=status, classification=CLASSIFICATION,
        analysis=ANALYSIS, alternatives=tuple(alternatives), errors=tuple(errors))


class FakePipeline:
    """Records builds, warmup, run calls and closes; scriptable result/failure."""

    def __init__(self, result=None, exc=None):
        self.calls = []
        self.run_calls = []
        self.result = result
        self.exc = exc

    async def warmup(self):
        self.calls.append("warmup")

    async def aclose(self):
        self.calls.append("aclose")

    async def run(self, snapshot, *, is_current, on_event=None):
        self.calls.append("run")
        self.run_calls.append((snapshot, is_current(snapshot.id)))
        if self.exc is not None:
            raise self.exc
        return self.result


def client_for(monkeypatch, fake):
    builds = []

    def build():
        builds.append(fake)
        return fake

    monkeypatch.setattr(main, "_build_pipeline", build)
    return TestClient(main.app), builds


def complete_result():
    return make_result(PipelineStatus.COMPLETE,
                         alternatives=[GeneratedAlternative(s, GOOD) for s in Strategy])


def test_valid_prompt_returns_structured_response(monkeypatch):
    fake = FakePipeline(result=complete_result())
    client, _ = client_for(monkeypatch, fake)
    with client as c:
        response = c.post("/optimize", json={"prompt": PROMPT})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "complete"
    assert body["prompt"] == PROMPT  # echoed verbatim, unmodified
    assert body["classification"]["intent"] == "software_development"
    assert body["analysis"]["constraints"][0]["kind"] == "exclusion"
    assert [a["strategy"] for a in body["alternatives"]] == [s.value for s in Strategy]
    assert all(a["prompt"] == GOOD and a["status"] == "accepted" for a in body["alternatives"])
    assert body["errors"] == []
    # snapshot handed to the engine carries the prompt verbatim
    assert fake.run_calls[0][0].text == PROMPT


@pytest.mark.parametrize("payload", [
    {"prompt": "   \n\t  "},
    {"prompt": ""},
    {},
    {"prompt": 123},
    {"prompt": None},
])
def test_invalid_prompt_rejected_with_422(monkeypatch, payload):
    fake = FakePipeline(result=complete_result())
    client, _ = client_for(monkeypatch, fake)
    with client as c:
        response = c.post("/optimize", json=payload)
    assert response.status_code == 422
    assert fake.run_calls == []  # engine never invoked for invalid input


def test_partial_result_is_http_200_with_safe_errors(monkeypatch):
    error = GenerationError(FailureStage.PROMPT_GENERATION, FailureType.PROVIDER_ERROR,
                            Strategy.CONTEXT_INJECTION)
    result = make_result(
        PipelineStatus.PARTIAL,
        alternatives=[GeneratedAlternative(Strategy.DECOMPOSITION, GOOD),
                      GeneratedAlternative(Strategy.STRUCTURED_REASONING, GOOD)],
        errors=[error])
    fake = FakePipeline(result=result)
    client, _ = client_for(monkeypatch, fake)
    with client as c:
        response = c.post("/optimize", json={"prompt": PROMPT})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial" and len(body["alternatives"]) == 2
    assert body["errors"] == [{"stage": "prompt_generation", "error_type": "provider_error",
                                "strategy": "context_injection"}]


def test_failed_pipeline_result_is_502_with_structured_body(monkeypatch):
    error = GenerationError(FailureStage.ANALYSIS, FailureType.PROVIDER_ERROR)
    fake = FakePipeline(result=make_result(PipelineStatus.FAILED, errors=[error]))
    client, _ = client_for(monkeypatch, fake)
    with client as c:
        response = c.post("/optimize", json={"prompt": PROMPT})
    assert response.status_code == 502
    body = response.json()
    assert body["status"] == "failed" and body["alternatives"] == []
    assert body["errors"][0]["stage"] == "analysis"


def test_stale_pipeline_result_is_409(monkeypatch):
    fake = FakePipeline(result=make_result(PipelineStatus.STALE))
    client, _ = client_for(monkeypatch, fake)
    with client as c:
        response = c.post("/optimize", json={"prompt": PROMPT})
    assert response.status_code == 409
    assert response.json()["status"] == "stale"


def test_unexpected_exception_is_safe_500(monkeypatch):
    fake = FakePipeline(exc=RuntimeError("provider blew up with key sk-live-secret"))
    client, _ = client_for(monkeypatch, fake)
    with client as c:
        response = c.post("/optimize", json={"prompt": PROMPT})
    assert response.status_code == 500
    assert "sk-live-secret" not in response.text
    assert "Traceback" not in response.text
    assert response.json() == {"detail": "internal error"}


def test_same_lifespan_pipeline_is_reused_and_not_closed_per_request(monkeypatch):
    fake = FakePipeline(result=complete_result())
    client, builds = client_for(monkeypatch, fake)
    with client as c:
        assert c.post("/optimize", json={"prompt": PROMPT}).status_code == 200
        assert c.post("/optimize", json={"prompt": PROMPT}).status_code == 200
        assert len(builds) == 1  # constructed once by lifespan, never per request
        assert fake.calls.count("run") == 2
        assert "aclose" not in fake.calls  # shared clients stay open during serving
        health = c.get("/health").json()
        assert health["ready"] is True and health["model"] == "qwen3.5:4b"
    assert fake.calls[-1] == "aclose"  # closed only at shutdown


def test_openapi_documents_optimize(monkeypatch):
    fake = FakePipeline(result=complete_result())
    client, _ = client_for(monkeypatch, fake)
    with client as c:
        spec = c.get("/openapi.json").json()
    operation = spec["paths"]["/optimize"]["post"]
    assert operation["summary"]
    assert "requestBody" in operation and "responses" in operation
    assert {"200", "409", "422", "500", "502"} <= set(operation["responses"])
    schema = spec["components"]["schemas"]["OptimizeRequest"]
    assert "prompt" in schema["properties"]
