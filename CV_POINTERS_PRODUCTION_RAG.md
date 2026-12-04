# CV POINTERS — Production RAG Knowledge System

Every number in this document is resolvable to a results file. Check G12
(`python3 scripts/verify/check_cv_claims.py`) reads each claim from
`eval/cv_claims.json`, resolves the value from the named file, and fails on any
mismatch — and fails equally if a number appears in the evidence table without a
registry entry backing it.

---

## 1. Project title

**Production RAG Knowledge System — grounded question answering over IETF RFC
standards**

## 2. One-line description

A retrieval-augmented QA system over 34 IETF RFCs that combines dense retrieval
with a from-scratch BM25 implementation and verifies every generated claim
against its cited source before answering — refusing when the corpus cannot
support an answer.

## 3. Exact stack actually used

| Layer | Technology |
|---|---|
| Language | Python 3.13 |
| Dense encoder | `BAAI/bge-small-en-v1.5` via `transformers` (CLS pooling, L2-normalised) |
| Lexical retrieval | Okapi BM25 **implemented in-repo** (~150 lines), Porter stemmer written in-repo |
| Fusion | Weighted min–max score fusion; Reciprocal Rank Fusion also implemented |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` — built, benchmarked, **disabled by measurement** |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct`, fp16 on Apple MPS, greedy decoding |
| Vector index | NumPy flat exact inner-product; FAISS `IndexHNSWFlat` as a benchmarked alternative |
| Metadata | SQLite (WAL) |
| API | FastAPI + Uvicorn, Pydantic validation |
| Observability | JSON structured logs, request IDs, credential redaction, Prometheus `/metrics` |
| Testing | pytest (86 tests), `rank_bm25` as an independent correctness reference |
| Statistics | Paired bootstrap confidence intervals (NumPy) |
| Deployment | Docker + docker-compose (**written but unverified — no Docker on the dev machine**) |

**Not used, deliberately:** LangChain, LlamaIndex, a hosted vector database, and
any paid API. The system runs entirely locally at **zero per-query cost**.

## 4. System architecture

```
Ingestion (offline)
  34 RFCs → page-furniture stripping → section segmentation → boilerplate filter
          → section-bounded chunking (220/40 tokens) → SQLite + embeddings + BM25

Query (online)
  question → dense retrieval ─┐
          → BM25 retrieval ───┴→ weighted fusion → [cross-encoder, off by default]
          → top 5 passages → structured claim generation (JSON)
          → per-claim verification → composed answer with citations, or abstention
```

The store is the single source of truth: the vector matrix is rebuilt in store
order on every ingest, so row *i* is always the chunk with ordinal *i*.

## 5. Retrieval pipeline

1. **Chunking** — chunks never cross a section boundary, so every citation
   resolves to exactly one RFC section (`RFC 9110 §15.5.5`).
2. **Dense** — BGE-small, cosine via inner product on normalised vectors.
3. **Lexical** — BM25 with Porter stemming and compound expansion, so
   `content-type` is reachable from `content type` while the exact compound still
   matches undiluted.
4. **Fusion** — weighted min–max, w = 0.5 on dense.
5. **Reranking** — available per request; off by default (§10).
6. **Verification** — every claim checked for ≥ 0.5 content overlap with its cited
   source **and** no rare term (IDF ≥ 4.0) absent from that source.

## 6. Evaluation dataset

| | |
|---|---|
| File | `eval/eval_queries.jsonl` |
| Size | **65 queries** — 52 answerable, 13 expected-abstention |
| Categories | direct lookup (15), exact term (10), numerical (8), semantic (8), multi-document (6), multi-hop (5), ambiguous (5), unanswerable (8) |
| Gold evidence | 64 distinct `(document, section)` pairs |
| Construction | Hand-written against the source text, then **machine-verified**: every cited section must exist in the index and every reference keyword must literally appear in it |
| Validation | `python3 scripts/verify/check_evalset.py` |

The validator caught 10 queries where keywords were paraphrases rather than
quotations; all were corrected against the source before any measurement was run.

## 7. Baselines

| Comparison | Baseline | Candidate |
|---|---|---|
| Encoder | `all-MiniLM-L6-v2`, 220/40 chunks | `BAAI/bge-small-en-v1.5` |
| Fusion (weak stage) | BM25 alone | Hybrid weighted 0.5 |
| Fusion (strong stage) | Dense BGE alone | Hybrid weighted 0.7 |
| Reranking (weak stage) | Hybrid RRF, reranking off | Reranking at depth 30 |
| Reranking (strong stage) | Hybrid weighted 0.5, reranking off | Reranking at depth 10 |
| Vector backend | Flat exact search | FAISS HNSW |
| Generation | Retrieval only | Verified grounded generation |

## 8. Verified retrieval metrics

52 answerable queries. Apple M4 / macOS arm64 / Python 3.13.9 / torch 2.13.0 / MPS.

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 | p50 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 alone | 0.5513 | 0.6378 | 0.5089 | 0.5113 | 0.6731 | 0.6 ms |
| Dense MiniLM *(baseline)* | 0.5769 | 0.6987 | 0.5007 | 0.5322 | 0.6731 | 8.5 ms |
| Dense BGE-small | **0.7115** | 0.7564 | **0.6117** | 0.6218 | **0.8077** | 13.7 ms |
| Hybrid BGE + BM25 (w = 0.5) | 0.6827 | 0.7500 | 0.5912 | 0.6012 | 0.7885 | 14.7 ms |

**Significance (paired bootstrap, 20,000 resamples, 52 paired queries):**

| Change | Metric | Δ | Relative | 95% CI | Verdict |
|---|---|---:|---:|---|---|
| MiniLM → BGE | Recall@5 | **+0.1346** | +23.3% | [+0.0288, +0.2404] | **significant** |
| MiniLM → BGE | MRR | **+0.1110** | +22.2% | [+0.0182, +0.2024] | **significant** |
| BM25 → hybrid (weak stage) | Recall@5 | +0.0962 | +17.4% | [+0.0288, +0.1731] | **significant** |
| Dense → hybrid (strong stage) | all 6 | — | — | all include 0 | **not distinguishable** |

## 9. Verified generation and grounding metrics

All 65 queries.

| Metric | Value |
|---|---:|
| **Citation validity rate** | **1.0000** |
| **Answers with zero citations** | **0** |
| Citation correctness (answered) | 0.7250 |
| Citation completeness (answered) | 0.6458 |
| **Correct abstention on `unanswerable`** | **1.0000 (8/8)** |
| Correct abstention on `ambiguous` | 0.4000 (2/5) |
| False abstention on answerable queries | 0.2308 (12/52) |
| Keyword recall (answered) | 0.6917 |
| Evidence hit rate | 0.7885 |
| Uncited assertive-sentence rate | 0.0358 |

Citation validity is a **structural** guarantee: a label not supplied to the
model cannot survive verification.

## 10. Verified latency metrics

| Stage | p50 | p95 |
|---|---:|---:|
| BM25 retrieval (total) | 0.320 ms | 1.344 ms |
| Dense retrieval (total) | 17.853 ms | 33.345 ms |
| — of which query embedding | 17.204 ms | 32.806 ms |
| Hybrid retrieval (total) | 18.525 ms | 22.614 ms |
| — of which both retrievers | 0.638 ms | 0.969 ms |
| Hybrid + cross-encoder (depth 10) | 130.574 ms | 173.449 ms |
| Hybrid + cross-encoder (depth 30) | 343.756 ms | 410.161 ms |
| Flat vector search | 0.076 ms (recall 1.0) | — |
| FAISS HNSW vector search | 0.094 ms (recall 0.9985) | — |
| End-to-end with generation | 16,790 ms | 72,285 ms |

**Concurrency (retrieval-only, against the running HTTP service):**

| Concurrency | Throughput | p50 | p95 | Errors |
|---:|---:|---:|---:|---:|
| 1 | 49.31 rps | 16.76 ms | 28.36 ms | 0 |
| 2 | 86.69 rps | 20.99 ms | 36.93 ms | 0 |
| 8 | 90.09 rps | 85.28 ms | 116.56 ms | 0 |
| 16 | 73.47 rps | 210.50 ms | 247.72 ms | 0 |

**1,000 requests, 0 client errors, 0 server-side errors.** Throughput plateaus at
~50–90 rps: one process, and the query-embedding forward pass is ~93% of
retrieval latency. With generation enabled, throughput is 0.07 rps — bounded by
the model, not the server.

Full per-stage percentiles: `LATENCY_RESULTS.csv`, `results/latency_report.json`.
Generation is ~99% of end-to-end latency; the generator runs at 14.6 tok/s on MPS
versus 3.3 tok/s on CPU.

## 11. Limitations

1. **65 queries, one annotator, written by the system's author.** Resolves a 20%
   effect, not a 3% one. Gold evidence marks the best section, not every
   acceptable one, so recall and citation correctness are **lower bounds**.
2. **Fusion weight tuned on the same 52 queries it is reported on** — no held-out
   split.
3. **Per-category numbers rest on 5–15 queries** and are indicative only.
4. **Hallucination is constrained, not eliminated.** The guarantee is narrow: no
   sentence reaches the user unless it cited a retrieved source and passed two
   checks against it. The grounding check is **lexical, not entailment**, so a
   sentence contradicting its source while reusing its vocabulary would pass.
5. **Ambiguous questions are the weakest behaviour** — 3 of 5 were answered when
   they should have asked for clarification.
6. **Not production-operated.** No authentication, no rate limiting, no admission
   control; p99 is ~98 s and requests queue without bound. Never served real
   traffic. The Docker image is written but **unverified**.
7. **One reranker, two encoders, one generator tested.** Conclusions are about
   these models on this corpus.
8. **Model revisions are not pinned by hash.**

## 12. Interview-defendable technical decisions

| Decision | Defence |
|---|---|
| Flat index over a vector database | Measured: 0.076 ms p50 at recall 1.0 vs FAISS HNSW at 0.094 ms and recall 0.9985. The ANN index is slower *and* less accurate at 2,779 vectors. |
| Reranking disabled | 0 of 6 metrics significant over the strong first stage, at 8× latency. Kept as a per-request flag because the weak-stage result (+11.8% Recall@5) shows the conclusion is corpus-specific. |
| Hybrid default despite no significant gain | Explicit judgement, labelled as such in the config: BM25 covers exact-identifier queries that 10 `exact_term` queries cannot characterise, at ~1 ms cost. |
| Chunks never cross section boundaries | Citation precision is the product. A chunk spanning two sections cannot be cited honestly. |
| BM25 written in-repo | 150 lines, no service dependency, pinned against `rank_bm25` — which found two real bugs (float32 `avgdl`, non-deterministic tie-breaking). |
| Pooling read from each model's config | MiniLM is mean-pooled, BGE is CLS-pooled. Hardcoding mean would silently degrade BGE and produce a wrong conclusion from a broken measurement. |
| Structured JSON claims over prose citations | Measured: prose prompting produced **zero** citations; JSON produced them on every claim and halved generation time. |
| Verification over trust | Converts an unreliable 1.5B model into a system with a testable grounding floor, and is model-independent. |
| Citation repair | Mis-attribution was the commonest generator error; repair preserves correct answers without weakening the guarantee, and every repair is reported. |
| No conversation history | No evaluated use case requires it, and it adds an injection surface for no measured benefit. |
| No response cache | The evaluation set has no repeated queries, so a cache would report a fabricated hit rate. |

## 13. Three CV versions

### A. Conservative (safest — every claim directly measured)

> **Production RAG Knowledge System** — Python, FastAPI, PyTorch, SQLite, Docker
> - Built a retrieval-augmented QA system over 34 IETF RFCs (2,779 section-bounded chunks), combining dense retrieval with an Okapi BM25 implementation written from scratch and validated against an independent reference implementation.
> - Designed a 65-query evaluation set across 8 question types and measured every configuration with paired-bootstrap confidence intervals; selecting the embedding model by measurement improved Recall@5 from 0.5769 to 0.7115 on 52 answerable queries.
> - Implemented per-claim verification of generated answers against retrieved sources, achieving 100% citation validity across 65 queries with zero uncited answers, and correct refusal on all 8 out-of-corpus questions.
> - Delivered a FastAPI service with request-ID propagation, structured JSON logging with credential redaction, Prometheus metrics and 86 tests; HTTP load testing surfaced a thread-unsafe SQLite connection that failed once in 480 concurrent requests and was invisible to the single-threaded suite.

### B. Strong but fully supported (recommended)

> **Production RAG Knowledge System** — Python, PyTorch, FastAPI, SQLite, Docker
> - Built a retrieval pipeline over 34 IETF RFCs / 2,779 chunks combining dense retrieval, a from-scratch Okapi BM25, weighted fusion and cross-encoder reranking; **selecting the encoder by measurement raised Recall@5 from 0.5769 to 0.7115 and MRR from 0.5007 to 0.6117** on a hand-built 52-query evaluation set — **+23.3% and +22.2%** over an all-MiniLM-L6-v2 baseline (paired bootstrap, 95% CI [+0.029, +0.240], 5 of 6 metrics significant).
> - Engineered a verify-then-answer generation layer that checks every model-proposed claim against its cited source before emitting it, reaching **100% citation validity and 0 uncited answers across 65 queries**, and **correctly refusing all 8 questions the corpus cannot answer** — including probes the model answers confidently from pretraining.
> - **Benchmarked cross-encoder reranking and disabled it on the evidence**: +11.8% Recall@5 over a weak first stage (95% CI [+0.003, +0.147]) but **0 of 6 metrics distinguishable from noise** over the tuned retriever, at 8× p50 latency (14.7 ms → 113.7 ms).
> - Shipped a FastAPI service (validation, request IDs, structured JSON logs with redaction, Prometheus metrics, Docker) with **86 tests**, including a BM25 implementation pinned against an independent reference that surfaced two reproducibility bugs, and a concurrency defect found only by HTTP load testing (1 failure in 480 requests).

### C. Compact two-bullet

> - Built a RAG retrieval pipeline (dense + from-scratch BM25 + cross-encoder) over 34 IETF RFCs; measured encoder selection raised **Recall@5 from 0.5769 to 0.7115 and MRR from 0.5007 to 0.6117** on a 52-query evaluation set — **+23.3% Recall@5** over a MiniLM baseline (paired bootstrap, 95% CI [+0.029, +0.240]).
> - Added per-claim verification against retrieved sources, achieving **100% citation validity across 65 queries and correct refusal on all 8 unanswerable questions**; measured cross-encoder reranking as statistically indistinguishable over the tuned retriever at 8× latency and disabled it.

> **Precision note on these bullets.** 0.7115 / 0.6117 are the *dense-retrieval*
> figures for the selected encoder, which is what the encoder comparison measured.
> The shipped default is hybrid fusion, which scores 0.6827 / 0.5912 — not
> distinguishable from dense-only on this evaluation set (§8). The bullets
> therefore attribute the numbers to the encoder decision, not to the hybrid
> pipeline, because attributing a dense-only measurement to the hybrid system
> would be precisely the kind of quiet overclaim this project exists to avoid.

**Use B.** It is the strongest version in which every number is measured,
every comparison has a baseline, and the reranking bullet demonstrates the rarest
signal on a fresher's CV: shipping a negative result.

---

## 14. Evidence table

| CV Claim | Baseline | Evaluation Dataset | Metric | Result | Reproduction Command | Safe to Mention? |
|----------|----------|--------------------|--------|--------|----------------------|------------------|
| Corpus of 34 RFCs, 2,779 chunks | n/a (descriptive) | `data/corpus` | documents / chunks | 34 / 2,779 | `python3 scripts/build_index.py --rebuild` | **Yes** |
| Index builds in ~55 s (54.2 s measured; 54-74 s observed, load-dependent) | n/a | 34 RFCs | wall seconds | 54.24 | `python3 scripts/build_index.py --rebuild` | **Yes** |
| Persistent index size 12.17 MB | raw corpus 2.95 MB | 34 RFCs | bytes on disk | 12173947 | `python3 scripts/build_index.py --rebuild` | **Yes** |
| Dense baseline Recall@5 | — (is the baseline) | 52 answerable queries | Recall@5 | 0.5769 | `python3 scripts/evaluate_retrieval.py --suite dense` | **Yes** |
| Dense baseline MRR | — (is the baseline) | 52 answerable queries | MRR | 0.5007 | `python3 scripts/evaluate_retrieval.py --suite dense` | **Yes** |
| BGE-small Recall@5 | MiniLM-L6 (0.5769) | 52 answerable queries | Recall@5 | 0.7115 | `python3 scripts/evaluate_retrieval.py --suite dense` | **Yes** |
| BGE-small MRR | MiniLM-L6 (0.5007) | 52 answerable queries | MRR | 0.6117 | `python3 scripts/evaluate_retrieval.py --suite dense` | **Yes** |
| BGE-small Hit@5 | MiniLM-L6 (0.6731) | 52 answerable queries | Hit@5 | 0.8077 | `python3 scripts/evaluate_retrieval.py --suite dense` | **Yes** |
| Encoder change Recall@5 gain | MiniLM-L6 | 52 answerable queries | Δ Recall@5 | +0.1346 | `python3 scripts/compare_runs.py results/retrieval_dense_per_query.jsonl --baseline dense_minilm_c220 --candidate dense_bge_c220` | **Yes** |
| That gain's 95% CI lower bound | MiniLM-L6 | 52 answerable queries | CI low | +0.0288 | same as above | **Yes** |
| Encoder change MRR gain | MiniLM-L6 | 52 answerable queries | Δ MRR | +0.1110 | same as above | **Yes** |
| BM25-alone Recall@5 | — | 52 answerable queries | Recall@5 | 0.5513 | `python3 scripts/evaluate_retrieval.py --suite hybrid` | **Yes** |
| Hybrid Recall@5 (weak stage) | BM25 (0.5513) | 52 answerable queries | Recall@5 | 0.6474 | `python3 scripts/evaluate_retrieval.py --suite hybrid` | **Yes** |
| Final hybrid Recall@5 | Dense BGE (0.7115) | 52 answerable queries | Recall@5 | 0.6827 | `python3 scripts/evaluate_retrieval.py --suite final` | **Yes** |
| Final hybrid MRR | Dense BGE (0.6117) | 52 answerable queries | MRR | 0.5912 | `python3 scripts/evaluate_retrieval.py --suite final` | **Yes** |
| Final hybrid p50 latency | — | 52 answerable queries | p50 ms | 14.663 | `python3 scripts/evaluate_retrieval.py --suite final` | **Yes** |
| Reranking Recall@5, weak stage, off | — (is the baseline) | 52 answerable queries | Recall@5 | 0.5994 | `python3 scripts/evaluate_retrieval.py --suite rerank` | **Yes** |
| Reranking Recall@5, weak stage, on | rerank off (0.5994) | 52 answerable queries | Recall@5 | 0.6699 | `python3 scripts/evaluate_retrieval.py --suite rerank` | **Yes** |
| Reranking gain, weak stage | rerank off | 52 answerable queries | Δ Recall@5 | +0.0705 | `python3 scripts/compare_runs.py results/retrieval_rerank_per_query.jsonl --baseline rerank_off --candidate rerank_in30` | **Yes** |
| That gain's 95% CI lower bound | rerank off | 52 answerable queries | CI low | +0.0032 | same as above | **Yes** |
| Reranking latency cost, weak stage (off) | — | 52 answerable queries | p50 ms | 27.234 | `python3 scripts/evaluate_retrieval.py --suite rerank` | **Yes** |
| Reranking latency cost, weak stage (on) | rerank off (27.2 ms) | 52 answerable queries | p50 ms | 396.62 | `python3 scripts/evaluate_retrieval.py --suite rerank` | **Yes** |
| Reranking latency, strong stage (on) | rerank off (14.7 ms) | 52 answerable queries | p50 ms | 113.694 | `python3 scripts/evaluate_retrieval.py --suite final` | **Yes** |
| Reranking not significant on strong stage | hybrid w=0.5, rerank off | 52 answerable queries | significant metrics | 0 of 6 | `python3 scripts/compare_runs.py results/retrieval_final_per_query.jsonl --baseline final_weighted_0.5 --candidate final_weighted_0.5_rerank10` | **Yes** |
| Flat vector search latency | FAISS HNSW | 65 queries × 5 repeats | p50 ms | 0.076 | `python3 scripts/benchmark_vector_backends.py` | **Yes** |
| FAISS recall vs exact | flat (1.0) | 65 queries | recall | 0.9985 | `python3 scripts/benchmark_vector_backends.py` | **Yes** |
| 100% citation validity | retrieval-only (no citations) | 65 queries | validity rate | 1.0 | `python3 scripts/evaluate_generation.py --tag main` | **Yes** |
| Zero uncited answers | — | 65 queries | count | 0 | same as above | **Yes** |
| Correct refusal on all unanswerable | — | 8 unanswerable queries | abstention rate | 1.0 | same as above | **Yes** |
| 86 tests pass | — | test suite | passing tests | 86 | `python3 scripts/record_test_count.py` | **Yes** |
| 1,000 concurrent requests, zero errors | pre-fix run: 1 error in 480 | 65 eval queries cycled, c=1..16 | error count | 0 | `python3 scripts/load_test.py --sweep 1,2,4,8,16 --requests 200` | **Yes** |
| Concurrency bug found by load testing | — | HTTP load sweep | failures | 1 in 480 (pre-fix) | `python3 scripts/verify/run_pytest.py tests/test_robustness.py VERIFY_G10_PASS` | **Yes** |
| "Production-grade system" | — | — | — | — | — | **NO — never served traffic; no auth, no rate limiting; Docker unverified** |
| "Eliminated hallucinations" | — | — | — | — | — | **NO — constrained and measured, not eliminated; check is lexical, not entailment** |
| "Hybrid retrieval improved recall" (unqualified) | — | — | — | — | — | **NO — not significant on the shipped configuration; only true of the weaker encoder** |
| "Reranking improved retrieval" (unqualified) | — | — | — | — | — | **NO — 0 of 6 metrics significant on the shipped configuration** |
| Any per-category metric as a headline | — | 5–15 queries each | — | — | — | **NO — indicative only; too few queries per category** |
