import contextlib

from fastapi import FastAPI, Request

from agent.llm import ProviderSettings, build_pipeline
from agent.llm.client import LLMConfigurationError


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
