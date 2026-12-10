"""Content-free failure values for the prompt-generation layer.

A GenerationError carries ONLY enums: which stage failed, what kind of failure,
and (for per-alternative stages) which strategy. It has no free-text field on
purpose, so neither the user's prompt nor generated content can end up in it.
It is a result value, not an exception: stages return it instead of raising.

Convention for this whole package: never log prompt text, analysis results or
generated alternatives. Log stage / strategy / failure type only.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum

from pydantic import ValidationError

from .client import LLMProviderError, LLMTimeoutError
from .strategies import Strategy


class FailureStage(StrEnum):
    ANALYSIS = "analysis"
    PROMPT_GENERATION = "prompt_generation"
    STRUCTURAL_VALIDATION = "structural_validation"
    CONSTRAINT_VALIDATION = "constraint_validation"
    SEMANTIC_VALIDATION = "semantic_validation"


class FailureType(StrEnum):
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"          # the LLM backend failed
    MALFORMED_RESPONSE = "malformed_response"  # unparsable or off-schema output
    INTERNAL_ERROR = "internal_error"          # anything else: a bug on our side


@dataclass(frozen=True, slots=True)
class GenerationError:
    stage: FailureStage
    error_type: FailureType
    strategy: Strategy | None = None

    def __post_init__(self) -> None:
        # Analysis is shared by all strategies; every later stage is per alternative,
        # and the contract says it must be possible to tell WHICH strategy failed.
        if self.stage is FailureStage.ANALYSIS and self.strategy is not None:
            raise ValueError("an analysis failure is not tied to a strategy")
        if self.stage is not FailureStage.ANALYSIS and self.strategy is None:
            raise ValueError("this stage requires the failing strategy")


def error_type_from_exception(exc: BaseException) -> FailureType:
    """Map an exception to a content-free type. The exception TEXT is never read.

    Callers must re-raise asyncio.CancelledError before calling this.
    """
    if isinstance(exc, TimeoutError):  # asyncio.TimeoutError is TimeoutError (3.11+)
        return FailureType.TIMEOUT
    if isinstance(exc, LLMTimeoutError):  # subclass of LLMProviderError: check first
        return FailureType.TIMEOUT
    if isinstance(exc, LLMProviderError):
        return FailureType.PROVIDER_ERROR
    if isinstance(exc, (json.JSONDecodeError, ValidationError)):
        return FailureType.MALFORMED_RESPONSE
    return FailureType.INTERNAL_ERROR