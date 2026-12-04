# ARCHITECTURE

## 1. Stack selection

The brief listed several candidate technologies. Each was chosen against a
concrete constraint rather than by popularity, and the rejected options are
recorded because "why not X" is the question an interviewer actually asks.

| Layer | Chosen | Rejected | Reason |
|---|---|---|---|
| Vector store | NumPy flat inner-product index + SQLite | Qdrant, FAISS HNSW, pgvector | At ~2.8k chunks × 384 dims the entire matrix is ~4 MB. Exact search is a single BLAS call at sub-millisecond cost (measured in `INDEXING.md`), so an ANN index would add a service dependency, a tuning surface and recall loss in exchange for nothing. FAISS HNSW is implemented as a selectable backend and benchmarked, so the choice rests on a measurement, not a preference. |
| Metadata | SQLite | PostgreSQL | Single-writer, few thousand rows, and the project must run with one command and no service. The SQL is ordinary; the move to PostgreSQL is a connection string and an `ON CONFLICT` dialect change. |
| Lexical retrieval | Okapi BM25, implemented in-repo | Elasticsearch, `rank_bm25` | ~150 lines, no service, fully inspectable, and pinned against `rank_bm25` in `tests/test_bm25_reference.py`. Elasticsearch would dominate the deployment story for one component. |
| Embeddings | `transformers` directly | `sentence-transformers` | The pooling and normalisation are read from each model's own `1_Pooling/config.json` and reproduced. This matters: MiniLM is mean-pooled and BGE is CLS-pooled, and silently applying mean pooling to BGE degrades it. One fewer dependency, and the behaviour is explicit. |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Larger rerankers, Cohere Rerank API | 22.7M parameters, runs locally, no API key, no per-query cost. |
| Generator | `Qwen2.5-1.5B-Instruct` (local) | GPT-4/Claude API, 7B+ local | Must run on a laptop with no API key and no spend. The quality ceiling this imposes is measured and reported rather than hidden. |
| API | FastAPI + Uvicorn | Flask | Pydantic request validation and generated OpenAPI are directly useful for the validation and error-handling requirements. |
| Tests | pytest | — | Standard. |
| Load testing | in-repo `asyncio` + `httpx` driver | Locust, k6 | No extra dependency or binary; emits the same percentile data. |

Everything runs locally. **Total cost of running this project: £0.** The models
are 87 MB (MiniLM), 133 MB (BGE-small), 90 MB (cross-encoder) and ~2.9 GB
(Qwen2.5-1.5B-Instruct) of open-weights downloads.

## 2. System diagram

```
INGESTION (offline, scripts/build_index.py)
┌──────────────────────────────────────────────────────────────────────┐
│  RFC .txt files                                                      │
│        │                                                             │
│        ▼                                                             │
│  parsing.py    strip form feeds, [Page N] footers, running headers   │
│                segment sections on numbered + named headings         │
│                exclude legal/editorial boilerplate                   │
│        │                                                             │
│        ▼                                                             │
│  chunking.py   pack paragraphs to ~220 whitespace tokens, 40 overlap │
│                NEVER across a section boundary  ── citation accuracy │
│        │                                                             │
│        ├──────────────┬───────────────────────┐                      │
│        ▼              ▼                       ▼                      │
│  embeddings.py    bm25.py                 store.py                   │
│  (MPS, batch 64)  (inverted index)        (SQLite metadata)          │
│        │              │                       │                      │
│        ▼              ▼                       ▼                      │
│  vectors.npy      bm25.pkl             metadata.sqlite3              │
└──────────────────────────────────────────────────────────────────────┘
                               │
                     index is the contract
                               │
QUERY (online, src/ragkb/pipeline.py)
┌──────────────────────────────────────────────────────────────────────┐
│  question                                                            │
│      │                                                               │
│      ├────────────────────────┬──────────────────────────┐           │
│      ▼                        ▼                          │           │
│  dense retrieval        BM25 retrieval                   │           │
│  (encode → IP search)   (inverted index)                 │           │
│      │                        │                          │           │
│      └────────► hybrid fusion ◄──────────────────────────┘           │
│                 RRF or weighted        → 50 candidates               │
│                        │                                             │
│                        ▼                                             │
│               cross-encoder rerank      → top 5                      │
│                        │                                             │
│                        ▼                                             │
│               context selection + prompt construction                │
│               (sources fenced and labelled as untrusted data)        │
│                        │                                             │
│                        ▼                                             │
│               Qwen2.5-1.5B-Instruct, greedy                          │
│                        │                                             │
│                        ▼                                             │
│        answer + [S#] citations  ─or─  INSUFFICIENT_EVIDENCE          │
│                        │                                             │
│                        ▼                                             │
│        citation validation · uncited-claim detection ·               │
│        injection-signal reporting · JSONL audit log                  │
└──────────────────────────────────────────────────────────────────────┘
```

## 3. Module map

| Module | Responsibility |
|---|---|
| `config.py` | All tunables in one place; env overrides; device resolution |
| `parsing.py` | RFC text → cleaned text + ordered `Section` list |
| `chunking.py` | `Section` → `Chunk` list with citation metadata |
| `text.py` | Tokenisation, Porter stemmer, compound expansion |
| `bm25.py` | Okapi BM25 index, search, persistence |
| `embeddings.py` | Dense encoder with model-declared pooling |
| `vectorindex.py` | Flat (exact) and FAISS-HNSW (approximate) backends |
| `store.py` | SQLite documents/chunks/index-metadata |
| `ingest.py` | Orchestration, incremental logic, duplicate policy |
| `retrieval.py` | Dense / BM25 / hybrid fusion, timing instrumentation |
| `rerank.py` | Cross-encoder scoring and reordering |
| `prompts.py` | Prompt template, source fencing, injection scanning |
| `generate.py` | Grounded generation, citation parsing and validation |
| `pipeline.py` | The single query path shared by the API and the evaluators |
| `api.py` | FastAPI endpoints, validation, error handling, metrics |
| `logging_utils.py` | JSON logging, request IDs, redaction, query audit log |
| `metrics.py` | Recall/precision/hit/MRR/nDCG, percentiles |
| `evalset.py` | Evaluation-set loading and validation |

## 4. Key design decisions

### 4.1 Chunks never cross section boundaries

A chunk spanning `9.3.1 GET` and `9.3.2 HEAD` cannot be cited honestly: the
answer would point at one section while quoting the other. Section-bounded
chunking costs a tail of short chunks, mitigated by merging runts *within* a
section. Citation precision is the product's core value, so it wins over packing
efficiency.

### 4.2 The section heading is prepended to every chunk

Each chunk begins `RFC 9110 - 15.5.5. 404 Not Found`. This is cheap context that
helps BM25 (heading terms are the user's vocabulary) and the cross-encoder (it
sees what the passage is *about*, not just its prose). It is stripped again
before the text reaches the generator, where the source header already carries it.

### 4.3 The store is the single source of truth for the vector index

An early implementation appended new vectors and dropped only colliding ids.
Re-ingesting a document whose section structure changed then left orphaned
vectors: retrievable, but no longer resolvable to a citation. The vector matrix is
now rebuilt in store order on every change, which also guarantees that row *i* is
the chunk with ordinal *i*. This was caught by a test, not by inspection.

### 4.4 BM25 is rebuilt in full on every ingest

IDF and average document length are collection-global. Adding documents
invalidates every previously computed score, so an incremental append would serve
silently stale rankings. A full rebuild over a few thousand chunks costs under a
second — far cheaper than being quietly wrong.

### 4.5 Duplicate policy: detect, don't delete

Measured on this corpus: after boilerplate exclusion, ~0.5% of chunk bodies are
byte-identical to another chunk. Deleting them would save negligible storage
while making one of the two citations unreachable. Exact repeats *within* one
document are dropped; cross-document duplicates are counted and reported.

### 4.6 Retrieved passages are untrusted input

Instructions live in the system turn; retrieved content lives fenced in the user
turn and is explicitly labelled as data. A coarse detector flags instruction-like
text and surfaces it as a response warning. This reduces exposure; it does not
solve prompt injection, and `SECURITY.md` says so directly.

### 4.7 Models load at startup, not on first request

Loading four models takes tens of seconds. Doing that inside the first user
request would make p99 latency meaningless and would stall a real client.
Readiness is reported separately from liveness so an orchestrator does not route
traffic during warmup.

## 5. Data flow invariants

These are asserted in tests, not assumed:

1. `len(vector_index.ids) == bm25.n_docs == store.chunk_count()`
2. `vector_index.ids == [chunk_id for chunk in store ordered by ordinal]`
3. Every chunk in the store has an embedding (ingest raises otherwise)
4. Every chunk belongs to exactly one section
5. Every citation emitted by the generator resolves to a chunk that was retrieved
