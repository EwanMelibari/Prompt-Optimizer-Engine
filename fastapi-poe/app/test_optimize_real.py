"""REAL /optimize integration test — NOT part of the ordinary unit suite.

Requires a running local Ollama with the configured model installed:

    PYTHONPATH=app RUN_REAL_OLLAMA_TESTS=1 .venv/bin/python -m pytest app/test_optimize_real.py -v

Uses the real lifespan (Laya warmup + model-load warmup), so startup is slow
on a cold model. One prompt only.
"""
import os

import pytest

try:
    from fastapi.testclient import TestClient
except ImportError:  # pragma: no cover
    pytest.skip("fastapi not installed", allow_module_level=True)

import main

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_REAL_OLLAMA_TESTS") != "1",
    reason="set RUN_REAL_OLLAMA_TESTS=1 (with a running Ollama) to run real integration tests",
)

PROMPT = ("Write a python script that parses nginx logs and outputs a CSV "
          "summary in under 200 words, without using Java.")


def test_real_optimize_returns_structured_result():
    with TestClient(main.app) as client:
        response = client.post("/optimize", json={"prompt": PROMPT}, timeout=600)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in ("complete", "partial")
    assert body["prompt"] == PROMPT
    assert body["classification"] is not None
    assert body["analysis"] is not None
    assert 1 <= len(body["alternatives"]) <= 3
    assert all(a["status"] == "accepted" and a["prompt"] for a in body["alternatives"])
    assert "11434" not in response.text and "Traceback" not in response.text
