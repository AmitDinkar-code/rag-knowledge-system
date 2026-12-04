# LOAD TESTING

## Tooling choice

Locust and k6 were both considered and rejected. Each would add a dependency
(and k6 a platform binary) to produce the same percentile data that ~150 lines of
`asyncio` + `httpx` produce. The driver in `scripts/load_test.py` exercises the
**real HTTP service** — FastAPI validation, Pydantic serialisation, the whole
request path — not Python functions called in a loop.

```bash
# terminal 1
uvicorn ragkb.api:app --port 8000

# terminal 2
python3 scripts/load_test.py --sweep 1,2,4,8 --requests 120            # retrieval only
python3 scripts/load_test.py --sweep 1,2,4 --requests 24 --generate    # with the LLM
```

The driver refuses to run unless `/health` reports `ready: true`, so a run cannot
accidentally measure model-loading time.

## What the numbers mean before you read them

Two properties of this service dominate every result, and both are architectural
rather than incidental:

1. **One process, one copy of each model.** Uvicorn runs a single worker by
   design — each worker would load its own ~3.5 GB of models. Scaling is
   horizontal (replicas), not `--workers N`.
2. **Generation is serialised on one GPU.** Python's GIL is released during the
   forward pass, but the MPS device is a single resource. Concurrent generation
   requests queue behind each other. Throughput with `--generate` is therefore
   **bounded by the model, not by the server**, and increasing concurrency
   increases latency almost linearly while leaving throughput flat.

That second point is the honest headline: this service is not concurrency-limited
by its web layer, it is throughput-limited by a 1.5B model at ~15 tok/s.

## Results

Retrieval-only (`generate: false`), 200 requests per concurrency level, measured
against the running HTTP service on the reference machine:

| Concurrency | Throughput (rps) | p50 | p95 | p99 | Errors |
|---:|---:|---:|---:|---:|---:|
| 1 | 49.31 | 16.76 ms | 28.36 ms | 164.11 ms | 0 |
| 2 | 86.69 | 20.99 ms | 36.93 ms | 46.99 ms | 0 |
| 4 | 53.45 | 46.79 ms | 208.29 ms | 224.24 ms | 0 |
| 8 | 90.09 | 85.28 ms | 116.56 ms | 126.33 ms | 0 |
| 16 | 73.47 | 210.50 ms | 247.72 ms | 252.64 ms | 0 |

**1,000 requests, 0 client errors, 0 server-side errors.**

Throughput plateaus around **50–90 rps** and does not improve past a concurrency
of about 2. Latency then grows roughly linearly with concurrency (p50 16.8 ms at
c=1 to 210.5 ms at c=16) while throughput stays flat — the classic signature of a
single saturated resource. Here that resource is the query-embedding forward
pass: it is ~93% of retrieval latency, and one process serves it.

Run-to-run variance is visible (c=4 is slower than c=8 in this run, and c=1 has a
164 ms p99 from a cold outlier). With 200 requests per level on a laptop that is
also running a desktop, these figures show the *shape* of the curve reliably and
individual cells only approximately.

With generation enabled, throughput measured **0.07 rps at concurrency 1**
(p50 15.2 s) — three orders of magnitude lower, and bounded by the model rather
than the server, exactly as §"What the numbers mean" predicts.

### A bug these numbers found

An earlier run of this same sweep produced **1 failure in 480 requests**: a
`500` from `IndexError: tuple index out of range` inside the metadata store.
The cause was a single SQLite connection shared across FastAPI's threadpool —
`check_same_thread=False` makes a connection *shareable*, not thread-safe, so two
concurrent requests interleaved on one cursor.

It never appeared in 86 single-threaded tests, nor in any offline evaluation,
because neither ever issues two requests at once. After switching to one
connection per thread the sweep above ran 1,000 requests with zero errors, and
the case is now pinned by `test_store_is_safe_under_concurrent_reads`.

### How to interpret the two modes

**Retrieval-only** (`generate: false`) is the mode that scales. The work per
request is one 384-dim query embedding, one 4 MB matmul, one inverted-index
lookup, fusion, and a SQLite hydrate — single-digit milliseconds. Here the server
genuinely benefits from concurrency until CPU saturates.

**With generation**, each request occupies the GPU for seconds. Expect
throughput to plateau at roughly `1 / mean_generation_time` regardless of
concurrency, and p95/p99 to grow with queue depth. This is the expected shape;
if it were not observed, the measurement would be wrong.

## Per-stage latency budget

![p50 latency by stage](results/figures/latency_budget.png)

`scripts/benchmark_latency.py` measures each stage separately, after warming
every model. Figures are in `LATENCY_RESULTS.csv` and
`results/latency_report.json`, broken down by scenario and stage
(`embed`, `search`, `fuse`, `hydrate`, `rerank`, `generation`, `total`).

Measured on the reference machine (65 queries × 3 repeats, warm):

| Scenario | Stage | p50 | p95 | p99 |
|---|---|---:|---:|---:|
| BM25 only | total | 0.320 ms | 1.344 ms | 1.748 ms |
| BM25 only | index lookup | 0.191 ms | 0.359 ms | 0.415 ms |
| Dense only | total | 17.853 ms | 33.345 ms | 48.735 ms |
| Dense only | **query embedding** | **17.204 ms** | 32.806 ms | 47.643 ms |
| Dense only | vector search | 0.306 ms | 0.426 ms | 0.833 ms |
| Hybrid | total | 18.525 ms | 22.614 ms | 27.333 ms |
| Hybrid | query embedding | 17.296 ms | 21.767 ms | 26.251 ms |
| Hybrid | both retrievers | 0.638 ms | 0.969 ms | 1.189 ms |
| Hybrid + rerank@10 | total | 130.574 ms | 173.449 ms | 219.672 ms |
| Hybrid + rerank@10 | reranking | 97.381 ms | 139.468 ms | 159.833 ms |
| Hybrid + rerank@30 | total | 343.756 ms | 410.161 ms | 797.716 ms |
| Hybrid + rerank@30 | reranking | 304.738 ms | 357.676 ms | 738.023 ms |
| End-to-end (generation) | total | 16,790 ms | 72,285 ms | 93,063 ms |
| End-to-end (generation) | **generation** | **16,693 ms** | 71,698 ms | 92,884 ms |

**The single most useful operational fact:** query embedding is **93% of dense
retrieval latency** (17.2 ms of 17.9 ms) and generation is **99.4% of end-to-end
latency** (16.7 s of 16.8 s). Actual retrieval — the vector search and the
inverted-index lookup combined — is **under 1 ms**. Any optimisation
effort belongs in generation (batching, quantisation, a faster runtime), not in
the retrieval path — which is exactly why the reranker's 8× latency cost for a
statistically indistinguishable quality change was not worth paying.

## Failure behaviour under load

| Condition | Behaviour |
|---|---|
| Invalid request | `422`, rejected before any model work |
| Service not ready | `503` with a remediation hint; `/health` still answers |
| Pipeline exception | `500`, internal text suppressed, error counter incremented |
| Client timeout | The server has no request deadline — see below |

**No admission control.** There is no bounded queue, no per-client rate limit and
no server-side generation timeout. Under sustained concurrent generation load,
requests queue without limit and latency grows without bound. A real deployment
needs a bounded queue with fast rejection, and that is listed in `SECURITY.md` §6
and in the future-work section of `FINAL_PROJECT_REPORT.md`.

## Limitations of these measurements

- **Single machine, loopback.** No network latency, no TLS termination, no proxy.
- **Apple M4 / MPS.** The Docker image is CPU-only and will be several times
  slower; that is stated in the `Dockerfile` itself.
- **Cold cache not measured.** All runs are warm. First-request latency after a
  restart is dominated by model loading (tens of seconds), which is why readiness
  is reported separately from liveness.
- **No soak test.** Runs are minutes, not hours, so memory growth and file-handle
  leaks over long uptimes are unmeasured.
- **Queries come from the evaluation set**, cycled. Real traffic would have a
  different length and cache-locality profile.
