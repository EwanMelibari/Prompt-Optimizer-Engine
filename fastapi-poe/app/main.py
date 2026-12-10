from fastapi import FastAPI

from agent.llm import ProviderSettings
from agent.llm.client import LLMConfigurationError

app = FastAPI(
    title="Prompt Optimizer Engine",
    description="An adaptive, real-time prompt enhancement engine designed to help users construct clearer, more effective AI prompts.",
    version="0.1.0",
)


@app.get("/health")
def health():
    """Configuration status only: no LLM call, no prompt data, no secrets."""
    try:
        settings = ProviderSettings.from_env()
    except LLMConfigurationError:
        return {"configured": False, "provider": None, "model": None}
    return {
        "configured": True,
        "provider": settings.provider,
        "model": settings.model,
        "base_url": settings.base_url,
        "max_concurrent_requests": settings.max_concurrent_requests,
    }


@app.get("/")
def root():
    return {"message": "Welcome to the Prompt Optimizer Engine!"}
