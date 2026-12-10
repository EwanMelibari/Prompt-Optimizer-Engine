"""Ollama adapter: the ONLY file that knows the local Ollama HTTP API.

Uses the native `/api/chat` endpoint. Verified against Ollama 0.40.21 with
qwen3.5:4b: a JSON Schema passed as `format` is honoured, and `think: false`
must be sent because this model's thinking mode is on by default and would
otherwise spend the whole `num_predict` budget on the (discarded) thinking
trace, returning empty content.

The adapter returns raw model text. JSON parsing / Pydantic validation stay
in the core. All raised errors have fixed, content-free messages.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from urllib.parse import urlparse

try:  # the real package name; the deployment venv ships the httpx2 fork
    import httpx
except ImportError:  # pragma: no cover - depends on environment
    import httpx2 as httpx  # type: ignore[no-redef]

from .client import (
    LLMClient,
    LLMConfigurationError,
    LLMRequest,
    LLMTimeoutError,
    LLMUnavailableError,
    LLMMalformedResponseError,
    LLMModelNotFoundError,
)


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:4b"
    max_concurrent_requests: int = 1
    request_timeout_s: float = 120.0
    disable_thinking: bool = True

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise LLMConfigurationError("invalid Ollama base URL")
        if not self.model.strip():
            raise LLMConfigurationError("Ollama model must not be empty")
        if self.max_concurrent_requests < 1:
            raise LLMConfigurationError("LLM_MAX_CONCURRENT_REQUESTS must be >= 1")
        if self.request_timeout_s <= 0:
            raise LLMConfigurationError("Ollama request timeout must be positive")


class OllamaClient:
    """LLMClient backed by a local Ollama server. No API key; local only.

    Concurrency is capped here (asyncio semaphore) rather than in the
    generator: the three generation requests stay independent and concurrent
    at the orchestration level, while the adapter serialises actual model
    inference when the local hardware cannot run them in parallel.
    """

    def __init__(
        self,
        config: OllamaConfig | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._config = config or OllamaConfig()
        self._semaphore = asyncio.Semaphore(self._config.max_concurrent_requests)
        self._client = httpx.AsyncClient(
            base_url=self._config.base_url.rstrip("/"),
            transport=transport,
            timeout=httpx.Timeout(self._config.request_timeout_s),
        )

    @property
    def config(self) -> OllamaConfig:
        return self._config

    async def aclose(self) -> None:
        await self._client.aclose()

    def build_payload(self, request: LLMRequest) -> dict:
        """The exact JSON body sent to `/api/chat` (separated for testing)."""
        options: dict = {"temperature": request.temperature}
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        payload: dict = {
            "model": self._config.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "options": options,
        }
        if self._config.disable_thinking:
            payload["think"] = False
        if request.json_schema is not None:
            # Real JSON Schema structured output, not JSON mode: verified
            # supported by the installed Ollama + model.
            payload["format"] = request.json_schema
        return payload

    async def complete(self, request: LLMRequest) -> str:
        async with self._semaphore:
            try:
                response = await self._client.post("/api/chat", json=self.build_payload(request))
            except asyncio.CancelledError:
                raise
            except httpx.TimeoutException:
                raise LLMTimeoutError("ollama request timed out") from None
            except httpx.HTTPError:
                # ConnectError / network errors: fixed message, chaining
                # suppressed so traceback logging cannot leak exception text
                # (which may echo the URL, request or prompt).
                raise LLMUnavailableError("ollama unavailable") from None
        return self._content_from(response)

    @staticmethod
    def _content_from(response: httpx.Response) -> str:
        status = response.status_code
        if status == 404:
            raise LLMModelNotFoundError("ollama model not found")
        if status == 400:
            raise LLMConfigurationError("ollama rejected the request (check model and schema)")
        if status >= 500:
            raise LLMUnavailableError("ollama unavailable")
        if status >= 400:
            raise LLMUnavailableError("ollama request failed")
        try:
            data = response.json()
        except ValueError:
            raise LLMMalformedResponseError("ollama returned a malformed response") from None
        if not isinstance(data, dict):
            raise LLMMalformedResponseError("ollama returned a malformed response")
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMMalformedResponseError("ollama returned a malformed response")
        return content
