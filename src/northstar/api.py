"""Hardened FastAPI service.

Controls: API-key auth (constant time), per-key token-bucket rate limit, request
size cap, strict pydantic schemas (extra=forbid), no raw question logging,
security headers, no docs endpoints in production, generic error bodies.
"""

import logging
import threading
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .config import Settings, load_settings
from .pipeline import RAGPipeline
from .retrieval import build_retriever
from .runner import build_components, effective_threshold
from .schemas import SystemName
from .security import fingerprint, verify_api_key

log = logging.getLogger("northstar.api")


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=4000)
    system: SystemName = "rag-lora"


class AskResponse(BaseModel):
    answer: str
    status: str
    citations: list[str]
    retrieved_sources: list[str]
    flags: list[str]
    request_id: str


class RateLimiter:
    """In-memory token bucket per principal. Use Redis/gateway limits when scaled out."""

    def __init__(self, per_minute: int) -> None:
        self.rate, self.cap = per_minute / 60.0, float(per_minute)
        self._state: dict[str, tuple[float, float]] = defaultdict(
            lambda: (self.cap, time.monotonic())
        )
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        with self._lock:
            tokens, last = self._state[key]
            now = time.monotonic()
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            if tokens < 1:
                self._state[key] = (tokens, now)
                return False
            self._state[key] = (tokens - 1, now)
            return True


def create_app(settings: Settings | None = None, *, pipeline: RAGPipeline | None = None) -> FastAPI:
    s = settings or load_settings()
    app = FastAPI(
        title="Northstar Support Assistant",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    limiter = RateLimiter(s.rate_limit_per_minute)
    state: dict[str, RAGPipeline] = {}
    lock = threading.Lock()  # one model, serialise generation

    def get_pipeline() -> RAGPipeline:
        if "p" not in state:
            if pipeline is not None:
                state["p"] = pipeline
            else:
                comp = build_components(s)
                state["p"] = RAGPipeline(
                    build_retriever(s, comp.embedder, min_score=effective_threshold(s)),
                    comp.generator,
                    max_question_chars=s.max_question_chars,
                )
        return state["p"]

    @app.middleware("http")
    async def harden(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > s.max_request_bytes:
            return Response("payload too large", status_code=413)
        response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'none'",
            }
        )
        return response

    def auth(x_api_key: Annotated[str | None, Header()] = None) -> str:
        if not verify_api_key(x_api_key, s.api_key_set):
            raise HTTPException(status_code=401, detail="unauthorized")
        key = fingerprint(x_api_key or "")
        if not limiter.allow(key):
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        return key

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(body: AskRequest, principal: Annotated[str, Depends(auth)]) -> AskResponse:
        rid = fingerprint(f"{principal}{time.time_ns()}")
        try:
            with lock:
                a = get_pipeline().answer(body.question, body.system)
        except Exception:
            log.exception("ask failed", extra={"fields": {"request_id": rid}})
            raise HTTPException(status_code=500, detail="internal error") from None
        fields = {
            "request_id": rid,
            "principal": principal,
            "system": body.system,
            "status": a.status,
            "flags": a.flags,
            "latency_s": round(a.latency_seconds, 3),
            "q_fp": fingerprint(body.question),
        }
        if s.log_raw_questions:
            fields["question"] = body.question
        log.info("ask", extra={"fields": fields})
        return AskResponse(
            answer=a.answer,
            status=a.status,
            citations=a.citations,
            retrieved_sources=a.retrieved_sources,
            flags=a.flags,
            request_id=rid,
        )

    return app
