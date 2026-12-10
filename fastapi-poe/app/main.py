import contextlib
import itertools
import logging
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from agent.input_classification import IntentClassificationResult
from agent.llm import (
    PipelineStatus,
    ProviderSettings,
    RequirementAnalysisResult,
    Strategy,
    build_pipeline,
)
from agent.llm.client import LLMConfigurationError
from agent.llm.pipeline import PipelineResult
from input_handling import InputSnapshot

logger = logging.getLogger(__name__)

# One snapshot id per HTTP request. HTTP requests are independent (no
# InputPipeline/latest-wins tracking), so a request's snapshot is current
# for the whole of its own pipeline run.
_snapshot_ids = itertools.count(1)


def _build_pipeline():
    """Composition seam for lifespan (and tests)."""
    return build_pipeline(ProviderSettings.from_env())


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    """Build + warm up before serving a single request; close on shutdown.

    Warmup loads the classifier and pays the one-time cold Ollama model load
    (~33 s probed) via a throwaway completion, so the first real request
    never hits the analyzer's 20 s stage timeout on a cold model. If warmup
    fails, startup fails and the app does not accept traffic.
    """
    pipeline = _build_pipeline()
    app.state.pipeline = pipeline
    await pipeline.warmup()
    try:
        yield
    finally:
        await pipeline.aclose()
        app.state.pipeline = None


app = FastAPI(
    title="Prompt Optimizer Engine",
    description="An adaptive, real-time prompt enhancement engine designed to help users construct clearer, more effective AI prompts.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    """Configuration + readiness: no LLM call, no prompt data, no secrets."""
    try:
        settings = ProviderSettings.from_env()
    except LLMConfigurationError:
        return {"configured": False, "ready": False, "provider": None, "model": None}
    return {
        "configured": True,
        "ready": getattr(request.app.state, "pipeline", None) is not None,
        "provider": settings.provider,
        "model": settings.model,
        "base_url": settings.base_url,
        "max_concurrent_requests": settings.max_concurrent_requests,
    }


@app.get("/")
def root():
    return {"message": "Welcome to the Prompt Optimizer Engine!"}


class OptimizeRequest(BaseModel):
    prompt: str = Field(description="The original user prompt to optimize.")

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value  # verbatim: the engine receives the prompt unmodified


class AlternativeOut(BaseModel):
    strategy: Strategy
    prompt: str
    status: Literal["accepted"] = "accepted"


class SafeErrorOut(BaseModel):
    """Content-free stage failure (never carries prompt/generated/provider text)."""

    stage: str
    error_type: str
    strategy: Strategy | None = None


class OptimizeResponse(BaseModel):
    status: PipelineStatus
    prompt: str
    classification: IntentClassificationResult | None = None
    analysis: RequirementAnalysisResult | None = None
    alternatives: list[AlternativeOut] = []
    errors: list[SafeErrorOut] = []


def _to_response(result: PipelineResult, prompt: str) -> OptimizeResponse:
    return OptimizeResponse(
        status=result.status,
        prompt=prompt,
        classification=result.classification,
        analysis=result.analysis,
        alternatives=[
            AlternativeOut(strategy=alt.strategy, prompt=alt.prompt)
            for alt in result.alternatives
        ],
        errors=[
            SafeErrorOut(stage=err.stage.value, error_type=err.error_type.value,
                         strategy=err.strategy)
            for err in result.errors
        ],
    )


@app.post(
    "/optimize",
    response_model=OptimizeResponse,
    responses={
        409: {"model": OptimizeResponse, "description": "Pipeline reported the input stale (no result produced)."},
        422: {"description": "Invalid request data (e.g. missing or blank prompt)."},
        500: {"description": "Unexpected internal error (safe public message only)."},
        502: {"model": OptimizeResponse, "description": "Pipeline execution failed; body carries status FAILED and safe stage errors."},
    },
    summary="Optimize a prompt into three strategy alternatives",
    description=(
        "Runs the existing engine pipeline (intent classification → requirement "
        "analysis → three fixed-strategy generations → deterministic validation) "
        "on the given prompt and returns the structured result. COMPLETE and "
        "PARTIAL results are HTTP 200; a FAILED pipeline result is HTTP 502 "
        "with the same structured body. Errors are content-free stage/type "
        "values only."
    ),
)
async def optimize(payload: OptimizeRequest, request: Request):
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=500, detail="internal error")
    snapshot = InputSnapshot(
        id=next(_snapshot_ids), text=payload.prompt, created_at=time.monotonic())
    try:
        result = await pipeline.run(snapshot, is_current=lambda _sid: True)
    except Exception as exc:  # never leak internals; CancelledError is BaseException and propagates
        logger.error("optimize failed: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="internal error") from None
    response = _to_response(result, payload.prompt)
    if result.status is PipelineStatus.FAILED:
        return JSONResponse(status_code=502, content=response.model_dump(mode="json"))
    if result.status is PipelineStatus.STALE:
        return JSONResponse(status_code=409, content=response.model_dump(mode="json"))
    return response
