"""FastAPI service.

Model loading strategy: every model is loaded once during the lifespan startup
hook and reused for the process lifetime. Loading on first request instead would
put a 20-40 second stall inside a user-visible request and would make p99
latency meaningless. The health endpoint reports readiness separately from
liveness so an orchestrator does not route traffic before warmup completes.
"""
from __future__ import annotations

import logging
import os
import pathlib
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from .config import Config
from .ingest import Ingestor, UnsupportedDocument, index_storage_report
from .logging_utils import QueryLogger, configure_logging, new_request_id, request_id_var
from .pipeline import RAGPipeline
from .store import MetadataStore

log = logging.getLogger("ragkb.api")

MAX_QUERY_CHARS = 2000
MAX_UPLOAD_BYTES = 8 * 1024 * 1024


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_CHARS,
                       description="Natural-language question about the corpus")
    top_k: int = Field(5, ge=1, le=20, description="Passages passed to the generator")
    method: Literal["dense", "bm25", "hybrid"] = "hybrid"
    rerank: bool | None = Field(None, description="Override the configured reranker")
    generate: bool = Field(True, description="Set false for retrieval-only")
    rfc_filter: list[int] | None = Field(
        None, max_length=40, description="Restrict results to these RFC numbers")

    @field_validator("query")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank or whitespace only")
        return v


class CitationOut(BaseModel):
    label: str
    labels: list[str] = []
    citation: str
    doc_id: str
    section: str
    section_title: str


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    abstained: bool
    citations: list[CitationOut]
    sources: list[dict]
    retrieval: list[dict]
    timing: dict
    warnings: list[str]
    model: dict


class IngestRequest(BaseModel):
    paths: list[str] = Field(..., min_length=1, max_length=200)
    force: bool = False


class HealthResponse(BaseModel):
    status: str
    ready: bool
    uptime_seconds: float
    documents: int
    chunks: int
    index_backend: str
    embedding_model: str
    detail: dict


# --------------------------------------------------------------------------
# Application state
# --------------------------------------------------------------------------
class AppState:
    def __init__(self) -> None:
        self.cfg = Config.from_env()
        self.pipeline: RAGPipeline | None = None
        self.store: MetadataStore | None = None
        self.query_log: QueryLogger | None = None
        self.started = time.time()
        self.ready = False
        self.load_error: str | None = None
        self.counters = {"queries": 0, "errors": 0, "abstentions": 0,
                         "ingests": 0, "retrieval_only": 0}
        self.latencies: list[float] = []


state = AppState()


def get_state() -> AppState:
    return state


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(os.environ.get("RAGKB_LOG_LEVEL", "INFO"),
                      state.cfg.paths.log_dir)
    state.query_log = QueryLogger(state.cfg.paths.log_dir / "queries.jsonl")
    try:
        state.store = MetadataStore(state.cfg.paths.db_path)
        state.pipeline = RAGPipeline(state.cfg)
        if os.environ.get("RAGKB_SKIP_WARMUP", "").lower() not in ("1", "true", "yes"):
            state.pipeline.warmup()
        state.ready = True
        log.info("service ready: %d chunks", state.store.chunk_count())
    except Exception as e:                        # keep liveness, report unreadiness
        state.load_error = f"{type(e).__name__}: {e}"
        log.exception("startup failed")
    yield
    if state.pipeline:
        state.pipeline.close()
    if state.store:
        state.store.close()


app = FastAPI(
    title="RAG Knowledge System",
    version="1.0.0",
    description="Grounded question answering over a corpus of IETF RFCs, with "
                "hybrid retrieval, cross-encoder reranking and source citations.",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or new_request_id()
    request_id_var.set(rid)
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        state.counters["errors"] += 1
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={
            "error": "internal_error", "request_id": rid,
            "detail": "The request could not be completed."})
    elapsed = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Response-Time-ms"] = f"{elapsed:.2f}"
    log.info("%s %s -> %d in %.1fms", request.method, request.url.path,
             response.status_code, elapsed)
    return response


def _require_ready(st: AppState) -> RAGPipeline:
    if not st.ready or st.pipeline is None:
        raise HTTPException(status_code=503, detail={
            "error": "service_unavailable",
            "reason": st.load_error or "index or models are not loaded",
            "hint": "build the index with scripts/build_index.py, then restart"})
    return st.pipeline


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(st: AppState = Depends(get_state)) -> HealthResponse:
    docs = chunks = 0
    backend = embed = "unknown"
    if st.store is not None:
        try:
            docs = len(st.store.list_documents())
            chunks = st.store.chunk_count()
            meta = st.store.all_meta()
            backend = meta.get("vector_backend", "unknown")
            embed = meta.get("embedding_model", "unknown")
        except Exception as e:
            log.warning("health probe could not read the store: %s", e)
    return HealthResponse(
        status="ok" if st.ready else "degraded",
        ready=st.ready,
        uptime_seconds=round(time.time() - st.started, 2),
        documents=docs, chunks=chunks,
        index_backend=backend, embedding_model=embed,
        detail={"load_error": st.load_error, "counters": st.counters})


@app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
def metrics(st: AppState = Depends(get_state)) -> str:
    """Prometheus text exposition. Deliberately minimal and dependency-free."""
    lat = sorted(st.latencies)

    def pct(p: float) -> float:
        if not lat:
            return 0.0
        i = max(0, min(len(lat) - 1, int(p / 100 * len(lat)) - 1))
        return lat[i]

    lines = [
        "# HELP ragkb_queries_total Total answered queries.",
        "# TYPE ragkb_queries_total counter",
        f"ragkb_queries_total {st.counters['queries']}",
        "# HELP ragkb_errors_total Total failed requests.",
        "# TYPE ragkb_errors_total counter",
        f"ragkb_errors_total {st.counters['errors']}",
        "# HELP ragkb_abstentions_total Queries answered with an abstention.",
        "# TYPE ragkb_abstentions_total counter",
        f"ragkb_abstentions_total {st.counters['abstentions']}",
        "# HELP ragkb_query_latency_ms Observed end-to-end query latency.",
        "# TYPE ragkb_query_latency_ms summary",
        f'ragkb_query_latency_ms{{quantile="0.5"}} {pct(50):.3f}',
        f'ragkb_query_latency_ms{{quantile="0.95"}} {pct(95):.3f}',
        f'ragkb_query_latency_ms{{quantile="0.99"}} {pct(99):.3f}',
        f"ragkb_query_latency_ms_count {len(lat)}",
        "# HELP ragkb_ready Whether models and index are loaded.",
        "# TYPE ragkb_ready gauge",
        f"ragkb_ready {1 if st.ready else 0}",
        "# HELP ragkb_uptime_seconds Process uptime.",
        "# TYPE ragkb_uptime_seconds gauge",
        f"ragkb_uptime_seconds {time.time() - st.started:.1f}",
    ]
    return "\n".join(lines) + "\n"


@app.post("/query", response_model=QueryResponse, tags=["query"])
def query(req: QueryRequest, st: AppState = Depends(get_state)) -> QueryResponse:
    pipeline = _require_ready(st)
    rid = request_id_var.get()
    t0 = time.perf_counter()
    try:
        result = pipeline.answer(
            req.query, method=req.method, top_k=req.top_k, rerank=req.rerank,
            rfc_filter=req.rfc_filter, request_id=rid, generate=req.generate)
    except ValueError as e:
        raise HTTPException(status_code=422, detail={
            "error": "invalid_query", "detail": str(e)}) from e
    except Exception as e:
        st.counters["errors"] += 1
        log.exception("query failed")
        raise HTTPException(status_code=500, detail={
            "error": "query_failed", "detail": f"{type(e).__name__}",
            "request_id": rid}) from e

    elapsed = (time.perf_counter() - t0) * 1000
    st.latencies.append(elapsed)
    if len(st.latencies) > 10000:
        del st.latencies[:5000]
    st.counters["queries"] += 1
    if not req.generate:
        st.counters["retrieval_only"] += 1
    if result.abstained:
        st.counters["abstentions"] += 1
    if st.query_log:
        st.query_log.log({
            "request_id": result.request_id, "question": result.question,
            "method": req.method, "top_k": req.top_k, "abstained": result.abstained,
            "answer": result.answer,
            "citations": [c["citation"] for c in result.citations],
            "retrieved": [r["citation"] for r in result.retrieval],
            "warnings": result.warnings, "timing": result.timing})
    return QueryResponse(**result.to_dict())


@app.get("/documents", tags=["documents"])
def list_documents(st: AppState = Depends(get_state)) -> dict:
    _require_ready(st)
    docs = st.store.list_documents()
    return {"count": len(docs), "documents": [
        {"doc_id": d["doc_id"], "rfc_number": d["rfc_number"], "title": d["title"],
         "category": d["category"], "chunks": d["chunk_count"],
         "sections": d["section_count"], "source_url": d["source_url"]}
        for d in docs]}


@app.get("/documents/{doc_id}", tags=["documents"])
def get_document(doc_id: str, include_sections: bool = False,
                 st: AppState = Depends(get_state)) -> dict:
    _require_ready(st)
    doc = st.store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail={
            "error": "document_not_found", "doc_id": doc_id,
            "hint": "list available documents at GET /documents"})
    out = dict(doc)
    if include_sections:
        seen: dict[str, dict] = {}
        for r in st.store.iter_chunks_ordered():
            if r["doc_id"] != doc_id:
                continue
            key = r["section_number"] or r["section_title"]
            if key not in seen:
                seen[key] = {"section": r["section_number"],
                             "title": r["section_title"],
                             "citation": r["citation"], "chunks": 0, "tokens": 0}
            seen[key]["chunks"] += 1
            seen[key]["tokens"] += r["token_count"]
        out["sections"] = list(seen.values())
    return out


@app.post("/documents/ingest", tags=["documents"])
def ingest(req: IngestRequest, st: AppState = Depends(get_state)) -> dict:
    _require_ready(st)
    corpus_root = st.cfg.paths.corpus_dir.resolve()
    resolved: list[pathlib.Path] = []
    for raw in req.paths:
        p = (corpus_root / raw).resolve() if not pathlib.Path(raw).is_absolute() \
            else pathlib.Path(raw).resolve()
        # Path containment check: an ingest request must not be able to read
        # arbitrary files from the host by supplying "../../etc/passwd".
        if corpus_root not in p.parents and p != corpus_root:
            raise HTTPException(status_code=400, detail={
                "error": "path_outside_corpus",
                "detail": f"{raw!r} resolves outside the configured corpus directory"})
        resolved.append(p)

    ing = Ingestor(st.cfg, st.pipeline.retriever.encoder)
    try:
        report = ing.ingest_paths(resolved, force=req.force)
    except UnsupportedDocument as e:
        raise HTTPException(status_code=415, detail={
            "error": "unsupported_document", "path": e.path, "reason": e.reason}) from e
    finally:
        ing.close()
    st.counters["ingests"] += 1
    return {"request_id": request_id_var.get(), **report.to_dict()}


@app.post("/documents/upload", tags=["documents"])
async def upload(file: UploadFile = File(...), st: AppState = Depends(get_state)) -> dict:
    _require_ready(st)
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={
            "error": "file_too_large", "limit_bytes": MAX_UPLOAD_BYTES,
            "received_bytes": len(raw)})
    name = pathlib.Path(file.filename or "upload.txt").name
    dest = st.cfg.paths.corpus_dir / name
    tmp = pathlib.Path(tempfile.mkstemp(suffix=name)[1])
    tmp.write_bytes(raw)
    try:
        shutil.move(str(tmp), dest)
        ing = Ingestor(st.cfg, st.pipeline.retriever.encoder)
        try:
            report = ing.ingest_paths([dest])
        finally:
            ing.close()
    finally:
        tmp.unlink(missing_ok=True)
    if report.rejected:
        raise HTTPException(status_code=415, detail={
            "error": "unsupported_document",
            "reason": report.rejected[0].reason, "filename": name})
    return {"filename": name, **report.to_dict()}


@app.get("/stats", tags=["ops"])
def stats(st: AppState = Depends(get_state)) -> dict:
    _require_ready(st)
    return {"retriever": st.pipeline.retriever.stats(),
            "storage": index_storage_report(st.cfg),
            "counters": st.counters,
            "generator": st.pipeline.generator.describe()}
