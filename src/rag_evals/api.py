"""HTTP API.

uvicorn rag_evals.api:app        (or: rag serve)
POST /ask   {"question": "Can I bring my cat?"}
GET  /health
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag_evals.rag import RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Source(BaseModel):
    n: int
    doc_id: str
    section: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    abstained: bool
    trace_id: str
    latency_ms: float
    cost_usd: float


def _default_pipeline() -> RAGPipeline:
    from rag_evals.config import load_settings
    from rag_evals.factory import build_pipeline

    return build_pipeline(load_settings())


def create_app(pipeline_factory: Callable[[], RAGPipeline] = _default_pipeline) -> FastAPI:
    app = FastAPI(
        title="Northstar Coaches support assistant",
        description="Answers customer questions from the policy documents, with citations.",
        version="0.1.0",
    )
    pipeline = lru_cache(maxsize=1)(pipeline_factory)  # built on first request, then reused

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        answer = pipeline().answer(request.question)
        return AskResponse(
            answer=answer.text,
            sources=[Source(**s) for s in answer.sources()],
            abstained=answer.abstained,
            trace_id=answer.trace_id,
            latency_ms=answer.latency_ms,
            cost_usd=answer.cost_usd,
        )

    return app


app = create_app()
