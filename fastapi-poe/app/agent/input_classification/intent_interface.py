"""Contract of the intent-classification layer. Model-agnostic: nothing here knows Laya.

Any classifier (Laya, an Ollama LLM, a rules fallback) implements `IntentClassifier`
and returns `IntentClassificationResult`. Every implementation must follow:

  1. classify() never raises (except asyncio.CancelledError). A failure becomes
     status=ERROR, intent=GENERAL and an explicit `error` message.
  2. `intent` is always safe to use as-is: on LOW_CONFIDENCE and ERROR it is GENERAL.
     Downstream code that only needs "which strategy family" reads `intent` and is done.
  3. The result never contains the prompt text (NFR-03): results can be logged in
     eval mode without leaking prompts.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Intent(StrEnum):
    SOFTWARE_DEVELOPMENT = "software_development"
    SUMMARIZATION = "summarization"
    LEARNING_CONCEPT = "learning_concept"
    GENERAL = "general"


class ClassificationStatus(StrEnum):
    RESOLVED = "resolved"              # the model decided; `intent` is its answer
    LOW_CONFIDENCE = "low_confidence"  # blurry -> intent=GENERAL (FR-13 can use best_guess later)
    ERROR = "error"                    # classifier failed -> intent=GENERAL + error message


class IntentClassificationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    intent: Intent
    status: ClassificationStatus
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)  # calibrated top-1 probability
    best_guess: Intent | None = None   # LOW_CONFIDENCE only: what the model leaned towards
    error: str | None = None           # ERROR only
    model: str = ""                    # which classifier/checkpoint answered
    latency_ms: float = Field(default=0.0, ge=0.0)
    truncated: bool = False            # the model saw a shortened view of the prompt

    @model_validator(mode="after")
    def _invariants(self) -> IntentClassificationResult:
        s = self.status

        if s is ClassificationStatus.RESOLVED:
            
            if self.error is not None or self.best_guess is not None:
                raise ValueError("RESOLVED must not carry error or best_guess")
        
        else:
            
            if self.intent is not Intent.GENERAL:
                raise ValueError(f"{s.value} results must use intent=GENERAL")
        
        if s is ClassificationStatus.LOW_CONFIDENCE:
            
            if self.best_guess is None or self.error is not None:
                raise ValueError("LOW_CONFIDENCE needs best_guess and no error")
        
        if s is ClassificationStatus.ERROR:
            
            if not self.error:
                raise ValueError("ERROR needs an explicit message")
            
            if self.best_guess is not None or self.confidence is not None:
                raise ValueError("ERROR must not carry best_guess or confidence")
        
        return self

    @property
    def is_fallback(self) -> bool:
        """True when GENERAL is a fallback rather than the model's own answer."""
        return self.status is not ClassificationStatus.RESOLVED

    # Constructors: use these so the invariants are hard to get wrong.
    @classmethod
    def resolved(cls, intent: Intent, **kw) -> IntentClassificationResult:
        return cls(intent=intent, status=ClassificationStatus.RESOLVED, **kw)

    @classmethod
    def low_confidence(cls, best_guess: Intent, **kw) -> IntentClassificationResult:
        return cls(
            intent=Intent.GENERAL,
            status=ClassificationStatus.LOW_CONFIDENCE,
            best_guess=best_guess,
            **kw,
        )

    @classmethod
    def failed(cls, error: str, **kw) -> IntentClassificationResult:
        return cls(intent=Intent.GENERAL, status=ClassificationStatus.ERROR, error=error, **kw)


@runtime_checkable
class IntentClassifier(Protocol):
    async def warmup(self) -> None:
        """Load the model once at startup (may raise). classify() before this -> ERROR."""
        ...

    async def classify(self, prompt: str) -> IntentClassificationResult:
        """Never raises. Receives the FULL original prompt; any shortening is internal."""
        ...

    async def aclose(self) -> None: ...