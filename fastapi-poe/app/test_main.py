"""App startup/lifecycle tests (FastAPI lifespan, main.py).

Fake pipeline only: no Laya load, no Ollama server. The real warmup effect
(cold model load) is covered by the opt-in Ollama integration tests.

Run: PYTHONPATH=app .venv/bin/python -m pytest app/test_main.py -q
"""
import pytest

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    pytest.skip("fastapi not installed", allow_module_level=True)

import main


class FakePipeline:
    def __init__(self, fail_warmup=False):
        self.calls = []
        self.fail_warmup = fail_warmup

    async def warmup(self):
        self.calls.append("warmup")
        if self.fail_warmup:
            raise RuntimeError("model load failed")

    async def aclose(self):
        self.calls.append("aclose")


def test_lifespan_warms_up_before_serving_and_closes_on_shutdown(monkeypatch):
    fake = FakePipeline()
    monkeypatch.setattr(main, "_build_pipeline", lambda: fake)
    with TestClient(main.app) as client:
        assert fake.calls == ["warmup"]  # warmed before any request is handled
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["configured"] is True and body["ready"] is True
        assert body["provider"] == "ollama" and body["model"] == "qwen3.5:4b"
        assert client.get("/").status_code == 200
    assert fake.calls == ["warmup", "aclose"]  # shutdown closes resources


def test_lifespan_startup_failure_prevents_serving(monkeypatch):
    fake = FakePipeline(fail_warmup=True)
    monkeypatch.setattr(main, "_build_pipeline", lambda: fake)
    with pytest.raises(RuntimeError, match="model load failed"):
        with TestClient(main.app) as client:
            client.get("/health")  # pragma: no cover - must never be served


def test_health_reports_not_ready_before_warmup_completes():
    from types import SimpleNamespace

    fake_request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(pipeline=None)))
    body = main.health(fake_request)
    assert body["configured"] is True and body["ready"] is False
