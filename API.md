# API

FastAPI service exposing the same pipeline used by every evaluation script, so
what is measured offline is what is served.

```bash
uvicorn ragkb.api:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI docs at `/docs`; the raw schema at `/openapi.json`.

Tests: `python3 scripts/verify/run_pytest.py tests/test_api.py VERIFY_G9_PASS` (24 tests).

## Conventions

- Every response carries `X-Request-ID` and `X-Response-Time-ms`. Supply your own
  `X-Request-ID` and it is echoed, so a request can be correlated across client
  logs, server logs and the query audit log.
- Errors return `{"detail": {"error": "<machine_code>", ...}}`. Internal exception
  text is never included.
- All timings are milliseconds.

## `POST /query`

```jsonc
{
  "query": "What does the 429 status code mean?",  // required, 1–2000 chars, non-blank
  "top_k": 5,                                       // 1–20, default 5
  "method": "hybrid",                               // dense | bm25 | hybrid
  "rerank": null,                                   // null = configured default (off)
  "generate": true,                                 // false = retrieval only
  "rfc_filter": [6585, 9110]                        // optional, max 40 RFC numbers
}
```

Response:

```jsonc
{
  "request_id": "a1b2c3d4e5f6",
  "question": "What does the 429 status code mean?",
  "answer": "The 429 status code indicates that the user has sent too many requests in a given amount of time ('rate limiting') [S2].",
  "abstained": false,
  "citations": [
    {"label": "S2", "labels": ["S2"], "citation": "RFC 6585 §4",
     "doc_id": "rfc6585", "section": "4", "section_title": "429 Too Many Requests"}
  ],
  "sources":   [ /* every passage shown to the model, with its label */ ],
  "retrieval": [ /* ranked hits with score, dense_rank, bm25_rank, rerank_score */ ],
  "timing": {"embed_ms": 8.5, "dense_ms": 0.1, "bm25_ms": 0.1, "fuse_ms": 0.0,
             "rerank_ms": 0.0, "hydrate_ms": 0.4, "generation_ms": 7300.0,
             "total_ms": 7309.1},
  "warnings": [],
  "model": {"embedding": "BAAI/bge-small-en-v1.5", "reranker": null,
            "generator": "Qwen/Qwen2.5-1.5B-Instruct", "retrieval_method": "hybrid"}
}
```

### Reading the response honestly

- **`abstained: true`** means the system declined. `answer` begins
  `INSUFFICIENT_EVIDENCE` and states what was missing. This is a correct outcome,
  not a failure.
- **`citations`** are only the sources the answer actually used, deduplicated by
  section (several retrieved chunks can belong to one section, and all their
  labels are listed in `labels`).
- **`sources`** is everything the model was shown — the audit trail for what it
  *could* have used.
- **`warnings`** is where the system reports on itself. Possible values include:
  - `N claim citation(s) were re-attributed…` — citation repair fired
  - `N proposed claim(s) failed verification and were removed…` — a claim was
    dropped for lack of support
  - `generator output was not parseable; abstained`
  - `instruction-like text detected in retrieved passages: …` — possible
    prompt injection in the corpus
  - `retrieval returned no candidates`

  A response with a non-empty `warnings` array is still a valid response; the
  array exists so the caller can see what the system did rather than having to
  trust it.

### Errors

| Status | `error` | Cause |
|---|---|---|
| `422` | validation | Blank/oversized query, bad `top_k`, unknown `method`, malformed JSON |
| `503` | `service_unavailable` | Index or models not loaded; includes a remediation hint |
| `500` | `query_failed` | Pipeline failure; carries `request_id`, never internal text |

### Retrieval-only mode

`{"generate": false}` skips the LLM entirely and returns ranked passages in
~13 ms instead of seconds. Useful for search UIs, for debugging retrieval, and
for load testing the retrieval path independently of generation.

## `GET /health`

```json
{"status": "ok", "ready": true, "uptime_seconds": 412.6,
 "documents": 34, "chunks": 2779,
 "index_backend": "flat", "embedding_model": "BAAI/bge-small-en-v1.5",
 "detail": {"load_error": null, "counters": {"queries": 12, "errors": 0, "abstentions": 3}}}
```

`status` is liveness, `ready` is readiness, and they are deliberately separate.
The process answers `/health` within a second of starting, but models take tens of
seconds to load; routing traffic before `ready` is true would put a 30-second
stall inside a user request. The Docker healthcheck greps for `"ready":true` and
allows a 180-second start period.

If startup fails, the process stays alive with `status: "degraded"` and
`detail.load_error` set, rather than crash-looping.

## `GET /metrics`

Prometheus text exposition, dependency-free:

```
ragkb_queries_total 12
ragkb_errors_total 0
ragkb_abstentions_total 3
ragkb_query_latency_ms{quantile="0.5"} 7309.100
ragkb_query_latency_ms{quantile="0.95"} 18420.500
ragkb_query_latency_ms{quantile="0.99"} 21903.200
ragkb_query_latency_ms_count 12
ragkb_ready 1
ragkb_uptime_seconds 412.6
```

Latency quantiles are computed over an in-process ring buffer of the last ~10,000
requests. They are **not** durable across restarts and are not a substitute for a
real metrics backend.

## `GET /documents` and `GET /documents/{doc_id}`

List indexed documents, or fetch one by id (`rfc9110`). `?include_sections=true`
adds a per-section breakdown with chunk and token counts. Unknown id → `404`
`document_not_found` with a hint pointing at `GET /documents`.

## `POST /documents/ingest`

```json
{"paths": ["rfc9110.txt"], "force": false}
```

Paths are resolved relative to the configured corpus directory and **must** stay
inside it; anything escaping returns `400 path_outside_corpus`. Returns the full
ingest report: documents indexed / unchanged / rejected, chunks added, duplicates,
and per-stage timings.

Unchanged documents are skipped with no re-embedding.

## `POST /documents/upload`

Multipart upload of a single `.txt`/`.md` file (≤ 8 MB), stored under its
basename in the corpus directory and ingested immediately. Rejections return
`415` with the reason.

## `GET /stats`

Index internals: vector backend and count, BM25 vocabulary and postings size,
storage breakdown, request counters, generator configuration. Intended for
debugging, not for dashboards.

## Operational notes

- **One worker per container, by design.** Each Uvicorn worker loads its own copy
  of every model (~3.5 GB resident). Scale horizontally with replicas, not with
  `--workers N`.
- **No authentication and no rate limiting.** See `SECURITY.md` §6.
- **No response caching.** It was considered and rejected: the evaluation set has
  no repeated queries, so a cache would have shown a fabricated hit rate. Adding
  one without a workload that justifies it would be optimising for a benchmark
  that does not exist.
- Every answered query is appended to `data/logs/queries.jsonl` with its
  retrieved evidence, citations, warnings and timings, after redaction.
