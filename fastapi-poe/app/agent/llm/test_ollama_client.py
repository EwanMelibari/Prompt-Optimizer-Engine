"""Ollama adapter + env config tests. MockTransport / fake transports only:
the regular suite must pass with no Ollama server running.

Run: PYTHONPATH=app .venv/bin/python -m pytest app/agent/llm/test_ollama_client.py -q
"""
import asyncio
import json

import pytest

try:
    import httpx
except ImportError:  # pragma: no cover - environment dependent
    import httpx2 as httpx

from agent.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMMalformedResponseError,
    LLMModelNotFoundError,
    LLMProviderError,
    LLMRequest,
    LLMTimeoutError,
    LLMUnavailableError,
    OllamaClient,
    OllamaConfig,
    ProviderSettings,
)

SECRET = "my secret zebra-17 prompt text"


def ok_async_transport(content="hello", delay=0.0, tracker=None):
    class Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if tracker is not None:
                tracker["active"] += 1
                tracker["max"] = max(tracker["max"], tracker["active"])
            try:
                if delay:
                    await asyncio.sleep(delay)
                return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})
            finally:
                if tracker is not None:
                    tracker["active"] -= 1

    return Transport()


def run(coro):
    return asyncio.run(coro)


def make_client(handler=None, transport=None, **cfg):
    if transport is None and handler is not None:
        transport = httpx.MockTransport(handler)
    return OllamaClient(OllamaConfig(**cfg), transport=transport)


def test_payload_shape_model_thinking_and_options():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": "done"}})

    client = make_client(handler, model="qwen3.5:4b", base_url="http://localhost:11434")
    out = run(client.complete(LLMRequest(system="SYS", user="USR", temperature=0.2, max_tokens=50)))
    run(client.aclose())
    assert out == "done"
    assert captured["url"] == "http://localhost:11434/api/chat"
    body = captured["body"]
    assert body["model"] == "qwen3.5:4b" and body["stream"] is False
    assert body["think"] is False  # qwen3.5 thinking would otherwise eat the token budget
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    assert body["options"] == {"temperature": 0.2, "num_predict": 50}
    assert "format" not in body  # no schema requested -> no structured-output claim


def test_schema_is_sent_as_format_when_requested():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"content": '{"x": 1}'}})

    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    client = make_client(handler)
    out = run(client.complete(LLMRequest(system="s", user="u", json_schema=schema)))
    run(client.aclose())
    assert captured["body"]["format"] == schema and json.loads(out) == {"x": 1}


def test_empty_content_is_returned_raw_for_the_core_to_judge():
    client = make_client(lambda req: httpx.Response(200, json={"message": {"content": ""}}))
    assert run(client.complete(LLMRequest(system="s", user=SECRET))) == ""
    run(client.aclose())


@pytest.mark.parametrize("status,exc_type", [
    (404, LLMModelNotFoundError),
    (400, LLMConfigurationError),
    (500, LLMUnavailableError),
    (403, LLMUnavailableError),
])
def test_http_status_mapping_is_content_free(status, exc_type):
    def handler(request):
        return httpx.Response(status, json={"error": f"model nope-secret for prompt {SECRET}"})

    client = make_client(handler)
    with pytest.raises(exc_type) as caught:
        run(client.complete(LLMRequest(system="s", user=SECRET)))
    run(client.aclose())
    assert SECRET not in str(caught.value) and "nope-secret" not in str(caught.value)
    assert isinstance(caught.value, LLMProviderError)


def test_connection_failure_maps_to_unavailable_without_leaking():
    def handler(request):
        raise httpx.ConnectError(f"refused while sending {SECRET}", request=request)

    client = make_client(handler)
    with pytest.raises(LLMUnavailableError) as caught:
        run(client.complete(LLMRequest(system="s", user=SECRET)))
    run(client.aclose())
    assert SECRET not in str(caught.value)


def test_timeout_maps_to_llm_timeout():
    def handler(request):
        raise httpx.ReadTimeout("too slow", request=request)

    client = make_client(handler)
    with pytest.raises(LLMTimeoutError):
        run(client.complete(LLMRequest(system="s", user="u")))
    run(client.aclose())


@pytest.mark.parametrize("response", [
    httpx.Response(200, content=b"not json"),
    httpx.Response(200, json={"message": {"role": "assistant"}}),  # no content
    httpx.Response(200, json={"message": {"content": 7}}),        # wrong type
    httpx.Response(200, json=["a list"]),
])
def test_malformed_responses_are_mapped_safely(response):
    client = make_client(lambda req: response)
    with pytest.raises(LLMMalformedResponseError):
        run(client.complete(LLMRequest(system="s", user="u")))
    run(client.aclose())


def test_concurrency_limit_is_enforced_at_the_adapter():
    async def go(limit):
        tracker = {"active": 0, "max": 0}
        client = OllamaClient(
            OllamaConfig(max_concurrent_requests=limit),
            transport=ok_async_transport(delay=0.05, tracker=tracker),
        )
        outs = await asyncio.gather(*(
            client.complete(LLMRequest(system="s", user=f"u{i}")) for i in range(3)))
        await client.aclose()
        return tracker["max"], outs

    max1, outs1 = run(go(1))
    max2, outs2 = run(go(2))
    assert max1 == 1 and outs1 == ["hello"] * 3   # serialised inference, all complete
    assert max2 == 2 and outs2 == ["hello"] * 3   # the limit is a cap, not always serial


def test_cancellation_propagates_through_the_adapter():
    async def go():
        client = OllamaClient(transport=ok_async_transport(delay=5.0))
        task = asyncio.create_task(client.complete(LLMRequest(system="s", user="u")))
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
            result = "not-cancelled"
        except asyncio.CancelledError:
            result = "cancelled"
        await client.aclose()
        return result

    assert run(go()) == "cancelled"


def test_invalid_config_fails_fast_with_clear_errors():
    for kwargs in ({"base_url": "localhost:11434"}, {"base_url": "ftp://x"}, {"model": "  "},
                   {"max_concurrent_requests": 0}, {"request_timeout_s": 0}):
        with pytest.raises(LLMConfigurationError):
            OllamaConfig(**kwargs)


def test_client_satisfies_the_protocol():
    client = make_client(lambda req: httpx.Response(200, json={"message": {"content": "x"}}))
    assert isinstance(client, LLMClient)
    run(client.aclose())


# --------------------------------------------------------------------------- #
# ProviderSettings / env
# --------------------------------------------------------------------------- #
def test_settings_defaults_match_the_local_ollama_setup():
    settings = ProviderSettings.from_env({})
    assert settings.provider == "ollama"
    assert settings.base_url == "http://localhost:11434"
    assert settings.model == "qwen3.5:4b"
    assert settings.max_concurrent_requests == 1


def test_settings_read_env_overrides():
    settings = ProviderSettings.from_env({
        "LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://localhost:9999",
        "OLLAMA_MODEL": "qwen3.5:4b", "LLM_MAX_CONCURRENT_REQUESTS": "2",
        "LLM_REQUEST_TIMEOUT_S": "30",
    })
    assert settings.base_url == "http://localhost:9999"
    assert settings.max_concurrent_requests == 2 and settings.request_timeout_s == 30.0
    client = settings.build_client()
    assert isinstance(client, OllamaClient) and client.config.model == "qwen3.5:4b"
    run(client.aclose())


def test_settings_reject_unsupported_provider_without_echoing_it():
    with pytest.raises(LLMConfigurationError) as caught:
        ProviderSettings.from_env({"LLM_PROVIDER": "sk-secret-cloud"})
    assert "sk-secret-cloud" not in str(caught.value)


def test_settings_reject_bad_numbers():
    with pytest.raises(LLMConfigurationError):
        ProviderSettings.from_env({"LLM_MAX_CONCURRENT_REQUESTS": "many"})
    with pytest.raises(LLMConfigurationError):
        ProviderSettings.from_env({"LLM_REQUEST_TIMEOUT_S": "soon"})
    with pytest.raises(LLMConfigurationError):
        ProviderSettings.from_env({"LLM_MAX_CONCURRENT_REQUESTS": "0"})


def test_direct_unsupported_provider_settings_cannot_build_a_client():
    with pytest.raises(LLMConfigurationError):
        ProviderSettings(provider="openai").build_client()


def test_adapter_errors_do_not_chain_secrets_into_tracebacks():
    import traceback

    def handler(request):
        raise httpx.ConnectError(f"refused while sending {SECRET}", request=request)

    client = make_client(handler)
    try:
        with pytest.raises(LLMUnavailableError) as caught:
            run(client.complete(LLMRequest(system="s", user=SECRET)))
    finally:
        run(client.aclose())
    exc = caught.value
    assert SECRET not in str(exc)
    assert exc.__cause__ is None and exc.__suppress_context__ is True
    assert SECRET not in "".join(traceback.format_exception(exc))


def test_config_errors_do_not_chain_raw_env_values():
    import traceback

    with pytest.raises(LLMConfigurationError) as caught:
        ProviderSettings.from_env({"LLM_MAX_CONCURRENT_REQUESTS": "sk-live-secret-value"})
    exc = caught.value
    assert "sk-live-secret-value" not in str(exc)
    assert exc.__cause__ is None and exc.__suppress_context__ is True
    # format_exception() also renders test-file source lines (which contain
    # the literal), so assert on the exception's own final line + chain absence:
    rendered = "".join(traceback.format_exception(exc, chain=False))
    assert rendered.strip().endswith(
        "LLMConfigurationError: LLM_MAX_CONCURRENT_REQUESTS must be an integer")
    assert "During handling of the above exception" not in rendered
