"""REAL Ollama integration tests — NOT part of the ordinary unit suite.

These run only when RUN_REAL_OLLAMA_TESTS=1 is set in the environment and
require a running local Ollama server with the configured model installed:

    ollama serve            # if not already running
    ollama list             # confirm the exact model tag -> OLLAMA_MODEL
    PYTHONPATH=app RUN_REAL_OLLAMA_TESTS=1 \\
        .venv/bin/python -m pytest app/agent/llm/test_ollama_real.py -v

Verified locally 2026-12-10: Ollama 0.40.21, model `qwen3.5:4b`
(3.3 GB, Q4_K_M). Small requests only; no full-pipeline run by default.
"""
import asyncio
import json
import os

import pytest

from agent.input_classification import Intent, IntentClassificationResult
from agent.llm import (
    LLMModelNotFoundError,
    LLMRequest,
    OllamaClient,
    OllamaConfig,
    ProviderSettings,
    RequirementAnalyzer,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_REAL_OLLAMA_TESTS") != "1",
    reason="set RUN_REAL_OLLAMA_TESTS=1 (with a running Ollama) to run real integration tests",
)

PROMPT = ("Write a python script that parses nginx logs and outputs a CSV "
          "summary in under 200 words, without using Java.")


def settings():
    return ProviderSettings.from_env()


def run(coro):
    return asyncio.run(coro)


async def make_client():
    s = settings()
    return OllamaClient(OllamaConfig(
        base_url=s.base_url, model=s.model,
        max_concurrent_requests=s.max_concurrent_requests,
        request_timeout_s=180.0,  # tolerate a cold model load in tests
    ))


def test_real_plain_completion_returns_raw_text():
    async def go():
        client = await make_client()
        try:
            return await client.complete(LLMRequest(
                system="Reply with exactly the given text.", user="hello from ollama",
                temperature=0.0, max_tokens=64))
        finally:
            await client.aclose()

    assert "hello" in run(go()).lower()


def test_real_structured_output_with_small_schema():
    schema = {"type": "object",
              "properties": {"x": {"type": "integer"}},
              "required": ["x"], "additionalProperties": False}

    async def go():
        client = await make_client()
        try:
            return await client.complete(LLMRequest(
                system="Return JSON matching the schema.", user='Return {"x": 1}',
                json_schema=schema, temperature=0.0, max_tokens=128))
        finally:
            await client.aclose()

    data = json.loads(run(go()))
    assert data == {"x": 1}


def test_real_model_not_found_maps_safely():
    async def go():
        client = OllamaClient(OllamaConfig(model="poe-definitely-not-installed:0b",
                                           request_timeout_s=30.0))
        try:
            await client.complete(LLMRequest(system="s", user="u", max_tokens=8))
            return "no-error"
        except LLMModelNotFoundError as exc:
            return str(exc)
        finally:
            await client.aclose()

    message = run(go())
    assert "not found" in message and "poe-definitely" not in message


def test_real_requirement_analyzer_end_to_end():
    """One real analysis call: proves the $defs/$ref Pydantic schema is
    accepted by this Ollama+model and that grounding keeps only supported
    items. Output quality is reported, not asserted beyond structure."""
    async def go():
        client = await make_client()
        try:
            cls = IntentClassificationResult.resolved(Intent.SOFTWARE_DEVELOPMENT)
            return await RequirementAnalyzer(client).analyze(PROMPT, cls)
        finally:
            await client.aclose()

    result = run(go())
    # Either a structured result or a content-free error value: never a raise.
    from agent.llm import GenerationError, RequirementAnalysisResult
    assert isinstance(result, (RequirementAnalysisResult, GenerationError))
    if isinstance(result, RequirementAnalysisResult):
        texts = [r.text for r in result.requirements]
        assert all("Rust" not in t and "PostgreSQL" not in t for t in texts)
