"""FastAPI app: OpenAI-style chat route in front of Ollama, with nickname routing."""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from app.auth import make_auth_dependency
from app.backends import BackendError, OllamaClient
from app.config import Settings, get_settings
from app.logging_utils import client_fingerprint, log_request
from app.models import ChatRequest
from app.ratelimit import SlidingWindowLimiter

logger = logging.getLogger("gateway")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level.upper(), format="%(message)s")

    model_map = settings.model_map
    ollama = OllamaClient(
        settings.ollama_base_url,
        timeout=settings.ollama_timeout_seconds,
        connect_timeout=settings.ollama_connect_timeout_seconds,
        think=settings.ollama_think,
    )
    limiter = SlidingWindowLimiter(settings.rate_limit_per_minute)
    auth_dependency = Depends(make_auth_dependency(settings))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await ollama.start()
        try:
            yield
        finally:
            await ollama.close()

    app = FastAPI(title="LLM Inference Gateway", version="1.1.0", lifespan=lifespan)

    @app.exception_handler(BackendError)
    async def backend_error_handler(_, exc: BackendError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.message})

    def enforce_rate_limit(client_id: str) -> None:
        allowed, retry_after = limiter.allow(client_id)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="rate limit exceeded",
                headers={"Retry-After": str(max(1, int(retry_after) + 1))},
            )

    @app.get("/")
    async def root():
        return {"message": "LLM Inference Gateway is running!"}

    @app.get("/health")
    async def health():
        up = await ollama.is_healthy()
        body = {"status": "ok" if up else "degraded", "ollama": "up" if up else "down"}
        return JSONResponse(status_code=200 if up else 503, content=body)

    @app.get("/v1/models")
    async def list_models(client_id: str = auth_dependency):
        enforce_rate_limit(client_id)
        return {
            "object": "list",
            "data": [
                {"id": nickname, "object": "model", "owned_by": "gateway"} for nickname in model_map
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat(request: ChatRequest, client_id: str = auth_dependency):
        enforce_rate_limit(client_id)
        request_id = uuid.uuid4().hex[:12]
        base_log = {
            "request_id": request_id,
            "route": "/v1/chat/completions",
            "client": client_fingerprint(client_id),
            "nickname": request.model,
            "stream": request.stream,
        }

        if request.model not in model_map:
            log_request(**base_log, status=400, latency_ms=0)
            raise HTTPException(
                status_code=400,
                detail=f"Unknown model '{request.model}'. Available models: {list(model_map)}",
            )
        real_model = model_map[request.model]
        messages = [m.model_dump() for m in request.messages]
        start = time.perf_counter()

        def elapsed_ms() -> int:
            return round((time.perf_counter() - start) * 1000)

        if request.stream:
            upstream = await ollama.open_chat_stream(real_model, messages, request.max_tokens)
            return StreamingResponse(
                _sse_events(upstream, base_log | {"model": real_model}, start),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            result = await ollama.chat(real_model, messages, request.max_tokens)
        except BackendError as exc:
            log_request(
                **base_log,
                model=real_model,
                status=exc.status_code,
                latency_ms=elapsed_ms(),
                error=exc.message,
            )
            raise
        log_request(
            **base_log,
            model=real_model,
            status=200,
            latency_ms=elapsed_ms(),
            prompt_tokens=result.get("prompt_eval_count"),
            completion_tokens=result.get("eval_count"),
        )
        return result

    async def _sse_events(upstream: httpx.Response, fields: dict, start: float):
        """Relays Ollama's NDJSON stream as Server-Sent Events, then logs once."""
        status, usage, error = 200, {}, None
        try:
            async for line in upstream.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if chunk.get("done"):
                    usage = {
                        "prompt_tokens": chunk.get("prompt_eval_count"),
                        "completion_tokens": chunk.get("eval_count"),
                    }
                yield f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n"
            yield "data: [DONE]\n\n"
        except (httpx.HTTPError, ValueError):
            status, error = 502, "backend interrupted"
            logger.warning("stream interrupted by backend")
            yield f"data: {json.dumps({'error': error})}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            await upstream.aclose()
            log_request(
                **fields,
                status=status,
                latency_ms=round((time.perf_counter() - start) * 1000),
                error=error,
                **usage,
            )

    return app


app = create_app()
