"""API endpoint, validation and error-handling tests (check G9).

The tests run against the real FastAPI app with a stubbed pipeline. Loading four
real models for an endpoint contract test would make the suite unusable, and the
pipeline itself is covered by the retrieval, ingestion and generation tests.
"""
from __future__ import annotations

import pathlib

import pytest
from fastapi.testclient import TestClient

from ragkb import api as api_module
from ragkb.config import Config
from ragkb.retrieval import Hit


class StubGenerator:
    def describe(self):
        return {"model": "stub", "device": "cpu", "temperature": 0.0,
                "max_new_tokens": 8, "context_chunks": 5}


class StubRetriever:
    def __init__(self):
        self.encoder = object()

    def stats(self):
        return {"vectors": {"backend": "flat", "vectors": 3},
                "bm25": {"documents": 3}, "chunks": 3, "documents": 1,
                "index_meta": {}}

    def retrieve(self, query, **kw):
        if "nothingmatches" in query.lower():
            return []
        return [Hit(chunk_id="rfc9110::15.5.5::0", score=0.9, rank=1,
                    citation="RFC 9110 §15.5.5", doc_id="rfc9110", rfc_number=9110,
                    section_number="15.5.5", section_title="404 Not Found",
                    doc_title="HTTP Semantics", text="The 404 status code ...")]

    def close(self):
        pass


class StubPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.retriever = StubRetriever()
        self.generator = StubGenerator()
        self.fail_with: Exception | None = None

    def warmup(self):
        return self

    def close(self):
        pass

    def answer(self, question, *, method="hybrid", top_k=None, rerank=None,
               rfc_filter=None, request_id=None, generate=True):
        if self.fail_with:
            raise self.fail_with
        if not question.strip():
            raise ValueError("question must not be empty")
        from ragkb.pipeline import QueryResult
        hits = self.retriever.retrieve(question)
        abstained = not hits
        return QueryResult(
            request_id=request_id or "test", question=question,
            answer=("INSUFFICIENT_EVIDENCE nothing retrieved" if abstained
                    else "The 404 status code means not found [S1]."),
            abstained=abstained,
            citations=([] if abstained else [{"label": "S1",
                                              "citation": "RFC 9110 §15.5.5",
                                              "doc_id": "rfc9110", "section": "15.5.5",
                                              "section_title": "404 Not Found"}]),
            sources=[], retrieval=[{"rank": h.rank, "chunk_id": h.chunk_id,
                                    "citation": h.citation, "doc_id": h.doc_id,
                                    "section": h.section_number,
                                    "section_title": h.section_title,
                                    "score": h.score, "dense_rank": 1,
                                    "bm25_rank": 1, "rerank_score": None}
                                   for h in hits],
            timing={"total_ms": 1.0, "generation_ms": 0.5}, warnings=[],
            model={"embedding": "stub", "reranker": None, "generator": "stub",
                   "retrieval_method": method})


@pytest.fixture
def client(tmp_path, monkeypatch):
    cfg = Config()
    cfg.paths.index_dir = tmp_path / "index"
    cfg.paths.db_path = tmp_path / "index" / "metadata.sqlite3"
    cfg.paths.corpus_dir = tmp_path / "corpus"
    cfg.paths.log_dir = tmp_path / "logs"
    cfg.paths.corpus_dir.mkdir(parents=True)

    st = api_module.state
    monkeypatch.setattr(st, "cfg", cfg)
    monkeypatch.setattr(api_module, "RAGPipeline", StubPipeline)
    monkeypatch.setenv("RAGKB_SKIP_WARMUP", "1")
    with TestClient(api_module.app) as c:
        yield c


# -- health and metrics -----------------------------------------------------
def test_health_reports_ready(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["ready"] is True
    assert body["uptime_seconds"] >= 0


def test_metrics_is_prometheus_text(client):
    client.post("/query", json={"query": "what is 404"})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "text/plain" in r.headers["content-type"]
    body = r.text
    assert "ragkb_queries_total" in body
    assert "# TYPE ragkb_queries_total counter" in body
    assert 'ragkb_query_latency_ms{quantile="0.95"}' in body
    assert "ragkb_ready 1" in body


def test_request_id_is_returned_and_echoed(client):
    r = client.get("/health")
    assert r.headers.get("X-Request-ID")
    assert float(r.headers["X-Response-Time-ms"]) >= 0
    r2 = client.get("/health", headers={"X-Request-ID": "caller-supplied-id"})
    assert r2.headers["X-Request-ID"] == "caller-supplied-id"


# -- query validation -------------------------------------------------------
def test_valid_query_returns_citations(client):
    r = client.post("/query", json={"query": "What does 404 mean?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is False
    assert body["citations"][0]["citation"] == "RFC 9110 §15.5.5"
    assert body["retrieval"][0]["doc_id"] == "rfc9110"
    assert body["request_id"]


def test_empty_query_is_rejected(client):
    assert client.post("/query", json={"query": ""}).status_code == 422


def test_whitespace_only_query_is_rejected(client):
    r = client.post("/query", json={"query": "    \n\t "})
    assert r.status_code == 422


def test_missing_query_field_is_rejected(client):
    assert client.post("/query", json={"top_k": 3}).status_code == 422


def test_oversized_query_is_rejected(client):
    r = client.post("/query", json={"query": "x" * (api_module.MAX_QUERY_CHARS + 1)})
    assert r.status_code == 422


def test_long_but_allowed_query_is_accepted(client):
    r = client.post("/query", json={"query": "why " * 400})
    assert r.status_code == 200


def test_invalid_top_k_is_rejected(client):
    assert client.post("/query", json={"query": "a", "top_k": 0}).status_code == 422
    assert client.post("/query", json={"query": "a", "top_k": 99}).status_code == 422


def test_invalid_method_is_rejected(client):
    r = client.post("/query", json={"query": "a", "method": "telepathy"})
    assert r.status_code == 422


def test_malformed_json_is_rejected(client):
    r = client.post("/query", content=b"{not json",
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_abstains_when_nothing_retrieved(client):
    r = client.post("/query", json={"query": "nothingmatches at all"})
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is True
    assert body["citations"] == []
    assert "INSUFFICIENT_EVIDENCE" in body["answer"]


def test_repeated_identical_queries_are_stable(client):
    payload = {"query": "What does 404 mean?"}
    first = client.post("/query", json=payload).json()
    second = client.post("/query", json=payload).json()
    assert first["answer"] == second["answer"]
    assert first["request_id"] != second["request_id"]


# -- failure paths ----------------------------------------------------------
def test_pipeline_failure_returns_500_without_leaking_internals(client):
    api_module.state.pipeline.fail_with = RuntimeError("vector database unavailable")
    try:
        r = client.post("/query", json={"query": "anything"})
        assert r.status_code == 500
        body = r.json()
        assert "vector database unavailable" not in str(body), \
            "internal error text must not be echoed to the client"
        assert body["detail"]["error"] == "query_failed"
        assert body["detail"]["request_id"]
    finally:
        api_module.state.pipeline.fail_with = None


def test_unready_service_returns_503(client, monkeypatch):
    monkeypatch.setattr(api_module.state, "ready", False)
    monkeypatch.setattr(api_module.state, "load_error", "index missing")
    r = client.post("/query", json={"query": "anything"})
    assert r.status_code == 503
    assert r.json()["detail"]["error"] == "service_unavailable"
    # Liveness must still answer while readiness is false.
    assert client.get("/health").json()["status"] == "degraded"


def test_error_counter_increments(client):
    before = api_module.state.counters["errors"]
    api_module.state.pipeline.fail_with = RuntimeError("boom")
    try:
        client.post("/query", json={"query": "anything"})
    finally:
        api_module.state.pipeline.fail_with = None
    assert api_module.state.counters["errors"] > before


# -- documents --------------------------------------------------------------
def test_missing_document_returns_404(client):
    r = client.get("/documents/rfc0000")
    assert r.status_code == 404
    assert r.json()["detail"]["error"] == "document_not_found"


def test_list_documents_on_empty_index(client):
    r = client.get("/documents")
    assert r.status_code == 200 and r.json()["count"] == 0


def test_ingest_rejects_paths_outside_the_corpus(client):
    r = client.post("/documents/ingest",
                    json={"paths": ["../../../../etc/passwd"]})
    assert r.status_code == 400
    assert r.json()["detail"]["error"] == "path_outside_corpus"


def test_ingest_rejects_absolute_path_outside_corpus(client):
    r = client.post("/documents/ingest", json={"paths": ["/etc/hosts"]})
    assert r.status_code == 400


def test_ingest_requires_at_least_one_path(client):
    assert client.post("/documents/ingest", json={"paths": []}).status_code == 422


def test_upload_rejects_oversized_file(client, monkeypatch):
    monkeypatch.setattr(api_module, "MAX_UPLOAD_BYTES", 32)
    r = client.post("/documents/upload",
                    files={"file": ("big.txt", b"x" * 100, "text/plain")})
    assert r.status_code == 413
    assert r.json()["detail"]["error"] == "file_too_large"


def test_openapi_schema_is_generated(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    spec = r.json()
    for path in ("/query", "/health", "/metrics", "/documents/ingest",
                 "/documents/{doc_id}"):
        assert path in spec["paths"], f"{path} missing from OpenAPI schema"
