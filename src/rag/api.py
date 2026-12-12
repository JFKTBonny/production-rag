"""HTTP API.

Run:  uvicorn rag.api:app --host 0.0.0.0 --port 8000

Endpoints
---------
GET  /healthz   liveness  - the process is up (never touches dependencies)
GET  /readyz    readiness - the database answers; use for load-balancer checks
POST /query     ask a question, get a cited answer
POST /search    retrieval only (no LLM) - for debugging and for UIs that show results
POST /ingest    index files under RAG_INGEST_ROOT (admin; see note below)

Notes for production
--------------------
* Endpoints are plain ``def`` (not ``async def``): our DB driver, models and
  the LLM client are synchronous, so FastAPI runs them in its thread pool. An
  ``async def`` endpoint calling blocking code would stall the event loop.
* Ingestion over HTTP is fine for small corpora. At scale, push ingestion jobs
  onto a queue (SQS, Pub/Sub, Celery...) and run them in a worker, so a large
  re-index can't starve query traffic.
* Errors return a generic message plus the request id; details go to the logs.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag.config import Settings, get_settings
from rag.observability import configure_logging
from rag.pipeline import RAGPipeline
from rag.store.base import SearchFilters

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ schemas
class Filters(BaseModel):
    sources: list[str] | None = Field(None, description="Only search these document sources")
    metadata: dict[str, Any] | None = Field(None, description="Chunk metadata must contain these")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    filters: Filters | None = None
    include_contexts: bool = False


class CitationOut(BaseModel):
    number: int
    source: str
    section: str
    snippet: str


class ContextOut(BaseModel):
    id: str
    source: str
    section: str
    text: str
    scores: dict[str, float]


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    answered: bool
    citations: list[CitationOut]
    contexts: list[ContextOut] | None = None
    timings_ms: dict[str, float]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=50)
    filters: Filters | None = None


class IngestRequest(BaseModel):
    path: str = Field(..., description="Path relative to RAG_INGEST_ROOT")
    force: bool = False
    prune: bool = False


# --------------------------------------------------------------- lifecycle
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    # Load models and open the DB pool once, at start-up, not per request.
    app.state.pipeline = RAGPipeline.from_settings(settings)
    log.info("api ready", extra={"llm_model": settings.llm_model})
    yield
    app.state.pipeline.close()


app = FastAPI(title="production-rag", version="0.1.0", lifespan=lifespan)


def pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


def require_api_key(
    x_api_key: str | None = Header(None), settings: Settings = Depends(get_settings)
) -> None:
    if settings.api_key is None:
        return
    # Constant-time comparison avoids leaking the key through timing.
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key.get_secret_value()):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def _filters(f: Filters | None) -> SearchFilters | None:
    return SearchFilters(f.model_dump(exclude_none=True)) if f else None


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error", extra={"path": request.url.path})
    return JSONResponse(status_code=500, content={"detail": "internal error"})


# --------------------------------------------------------------- endpoints
@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
def readyz(p: RAGPipeline = Depends(pipeline)) -> dict[str, Any]:
    if not p.store.ping():
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ready", **p.store.stats()}


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
def query(req: QueryRequest, p: RAGPipeline = Depends(pipeline)) -> QueryResponse:
    result = p.answer(req.question, top_k=req.top_k, filters=_filters(req.filters))
    return QueryResponse(
        request_id=result.request_id,
        answer=result.text,
        answered=result.answered,
        citations=[
            CitationOut(number=c.number, source=c.source, section=c.header, snippet=c.snippet)
            for c in result.citations
        ],
        contexts=[
            ContextOut(
                id=c.id, source=c.document_source, section=c.header, text=c.text, scores=c.scores
            )
            for c in result.contexts
        ]
        if req.include_contexts
        else None,
        timings_ms=result.timings_ms,
    )


@app.post("/search", response_model=list[ContextOut], dependencies=[Depends(require_api_key)])
def search(req: SearchRequest, p: RAGPipeline = Depends(pipeline)) -> list[ContextOut]:
    results = p.retrieve(req.query, top_k=req.top_k, filters=_filters(req.filters))
    return [
        ContextOut(
            id=c.id, source=c.document_source, section=c.header, text=c.text, scores=c.scores
        )
        for c in results
    ]


@app.post("/ingest", dependencies=[Depends(require_api_key)])
def ingest(
    req: IngestRequest,
    p: RAGPipeline = Depends(pipeline),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    root = Path(settings.ingest_root).resolve()
    target = (root / req.path).resolve()
    # Path traversal guard: "../../etc" must not escape the ingest root.
    if not target.is_relative_to(root):
        raise HTTPException(status_code=400, detail="path must be inside the ingest root")
    if not target.exists():
        raise HTTPException(status_code=404, detail="path not found")
    report = p.ingest_path(target, force=req.force, prune=req.prune)
    return {**report.summary(), "errors_detail": report.errors[:20]}
