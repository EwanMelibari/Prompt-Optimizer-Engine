"""Environment-based provider configuration and dependency injection.

One `ProviderSettings` value drives construction outside the core: the same
Ollama client instance is injected into both the RequirementAnalyzer and the
PromptGenerator. Stage code never reads the environment and never names a
model or a URL.

Variables (see `.env.example`):
    LLM_PROVIDER                  default "ollama" (only supported value, V1)
    OLLAMA_BASE_URL               default http://localhost:11434
    OLLAMA_MODEL                  default qwen3.5:4b (verify with `ollama list`)
    LLM_MAX_CONCURRENT_REQUESTS   default 1 (local-hardware inference cap)
    LLM_REQUEST_TIMEOUT_S         default 120 (per HTTP request)
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from .client import LLMClient, LLMConfigurationError
from .ollama import OllamaClient, OllamaConfig

SUPPORTED_PROVIDER = "ollama"


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    provider: str = SUPPORTED_PROVIDER
    base_url: str = "http://localhost:11434"
    model: str = "qwen3.5:4b"
    max_concurrent_requests: int = 1
    request_timeout_s: float = 120.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ProviderSettings:
        source = os.environ if env is None else env
        provider = source.get("LLM_PROVIDER", SUPPORTED_PROVIDER).strip().lower()
        if provider != SUPPORTED_PROVIDER:
            # Fixed message: never echo the offending value back.
            raise LLMConfigurationError("unsupported LLM_PROVIDER (only 'ollama' is supported)")
        raw_concurrent = source.get("LLM_MAX_CONCURRENT_REQUESTS", "1")
        raw_timeout = source.get("LLM_REQUEST_TIMEOUT_S", "120")
        try:
            max_concurrent = int(raw_concurrent)
        except (TypeError, ValueError):
            # Suppressed chaining: int() error text echoes the raw env value.
            raise LLMConfigurationError("LLM_MAX_CONCURRENT_REQUESTS must be an integer") from None
        try:
            timeout = float(raw_timeout)
        except (TypeError, ValueError):
            raise LLMConfigurationError("LLM_REQUEST_TIMEOUT_S must be a number") from None
        settings = cls(
            provider=provider,
            base_url=source.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=source.get("OLLAMA_MODEL", "qwen3.5:4b"),
            max_concurrent_requests=max_concurrent,
            request_timeout_s=timeout,
        )
        # Reuse OllamaConfig's validation so env errors fail fast, once.
        OllamaConfig(
            base_url=settings.base_url,
            model=settings.model,
            max_concurrent_requests=settings.max_concurrent_requests,
            request_timeout_s=settings.request_timeout_s,
        )
        return settings

    def build_client(self) -> LLMClient:
        """Build the configured provider client. Raises LLMConfigurationError
        (content-free) on any misconfiguration; never falls back to a cloud
        provider when Ollama is unavailable."""
        if self.provider != SUPPORTED_PROVIDER:
            raise LLMConfigurationError("unsupported LLM_PROVIDER (only 'ollama' is supported)")
        return OllamaClient(
            OllamaConfig(
                base_url=self.base_url,
                model=self.model,
                max_concurrent_requests=self.max_concurrent_requests,
                request_timeout_s=self.request_timeout_s,
            )
        )


def build_pipeline(settings: ProviderSettings | None = None, *, classifier=None,
                   analyzer_config=None):
    """Wire classifier + analyzer + generator + pipeline sharing one client.

    Imports are local so `agent.llm.config` stays usable for a bare
    `ProviderSettings.from_env()` check (e.g. /health) without pulling the
    whole pipeline. Callers must `await pipeline.warmup()` before serving
    (classifier load + one throwaway model-load completion) and
    `await pipeline.aclose()` at shutdown.

    Timeout separation is deliberate: `settings.request_timeout_s` bounds a
    single provider HTTP request, while the analyzer's stage timeout is its
    own `AnalyzerConfig` (default 20 s, a measured placeholder). They are
    never silently substituted for each other; pass `analyzer_config` to set
    the stage timeout explicitly at wiring time.
    """
    from agent.input_classification import LayaIntentClassifier

    from .analysis import RequirementAnalyzer
    from .generation import PromptGenerator
    from .pipeline import PromptPipeline
    from .validation import OutputValidator

    settings = settings or ProviderSettings.from_env()
    client = settings.build_client()
    return PromptPipeline(
        classifier=classifier or LayaIntentClassifier(),
        analyzer=RequirementAnalyzer(client, analyzer_config),
        generator=PromptGenerator(client, OutputValidator()),
    )
