import logging
import os
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("local-assistant")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.started_at = time.time()
    yield


app = FastAPI(
    title="Local AI Assistant API",
    version="1.0.0",
    description="W8D1 Docker-ready API starter. Merge your existing assistant logic here.",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)


class ChatResponse(BaseModel):
    response: str
    model: str
    latency_ms: float


@app.get("/health")
async def health():
    return {"status": "ok", "service": "local-ai-assistant"}


@app.get("/ready")
async def ready():
    """Checks whether the configured Ollama service is reachable."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            result = await client.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags")
            result.raise_for_status()
        return {"status": "ready", "ollama": "reachable", "model": OLLAMA_MODEL}
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Ollama readiness check failed: %s", exc)
        raise HTTPException(status_code=503, detail="Ollama is unavailable") from exc


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            result = await client.post(
                f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [{"role": "user", "content": payload.message}],
                    "stream": False,
                },
            )
            result.raise_for_status()
            body = result.json()
        answer = body.get("message", {}).get("content", "")
        if not answer:
            raise HTTPException(status_code=502, detail="Ollama returned an empty response")
        latency = (time.perf_counter() - started) * 1000
        logger.info("chat_completed model=%s latency_ms=%.2f", OLLAMA_MODEL, latency)
        return ChatResponse(response=answer, model=OLLAMA_MODEL, latency_ms=round(latency, 2))
    except httpx.TimeoutException as exc:
        logger.exception("Ollama request timed out")
        raise HTTPException(status_code=504, detail="Ollama request timed out") from exc
    except httpx.HTTPError as exc:
        logger.exception("Ollama request failed")
        raise HTTPException(status_code=502, detail="Ollama request failed") from exc
