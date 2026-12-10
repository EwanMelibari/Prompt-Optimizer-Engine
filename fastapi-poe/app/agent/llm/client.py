"""Provider-independent LLM contract: one request in, raw model text out.

The core stages (analysis, generation) only ever see `LLMRequest` /
`LLMClient`. Provider adapters (Ollama, a future cloud API, test fakes) own
the wire format, model name, endpoint and provider errors. Parsing and
validation of the returned text belong to the core, never to the adapter.

Error values raised here carry FIXED messages only: they must never embed a
provider response body or exception text, which could echo the user prompt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class LLMProviderError(Exception):
    """The provider failed to produce a completion. Message is content-free."""


class LLMUnavailableError(LLMProviderError):
    """The provider could not be reached (connection refused, DNS, 5xx)."""


class LLMModelNotFoundError(LLMProviderError):
    """The configured model is not installed on the provider."""


class LLMTimeoutError(LLMProviderError):
    """The provider did not answer within the request timeout."""


class LLMMalformedResponseError(LLMProviderError):
    """The provider answered with a body that is not a usable chat response."""


class LLMConfigurationError(LLMProviderError):
    """Misconfiguration (bad env value, unsupported provider, rejected request).

    Raised at construction/startup so a broken setup fails fast and loudly
    instead of surfacing as per-request failures. Not retryable per request
    (it is a subclass of LLMProviderError only for catch convenience; callers
    that map error types check it before the generic provider case).
    """


@dataclass(frozen=True, slots=True)
class LLMRequest:
    system: str
    user: str
    json_schema: dict | None = None  # JSON Schema for structured output, if wanted
    temperature: float = 0.0
    max_tokens: int | None = None


@runtime_checkable
class LLMClient(Protocol):
    async def complete(self, request: LLMRequest) -> str:
        """Return the model's raw text output for `request`.

        Implementations raise LLMProviderError subclasses (content-free
        messages) on provider failure, and must let asyncio.CancelledError
        propagate.
        """
        ...

    async def aclose(self) -> None: ...
