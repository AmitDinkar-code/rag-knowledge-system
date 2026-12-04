# FINAL PROJECT REPORT — Production RAG Knowledge System

## Executive summary

A retrieval-augmented question-answering system over 34 IETF RFCs covering HTTP
and Web API standards. It combines dense retrieval, an Okapi BM25 implementation
written for this project, and a verification layer that checks every generated
claim against the source it cites before allowing it into an answer. Everything
runs locally on open-weights models: **no API key, no per-query cost.**

Three results are worth more than the system itself, because each contradicted
the assumption the project started with:

1. **The encoder dominated everything else.** Swapping `all-MiniLM-L6-v2` for
   `BAAI/bge-small-en-v1.5` improved Recall@5 by 23.3% and MRR by 22.2%, with
   5 of 6 metrics significant on a paired bootstrap. No architectural change came
   close.
2. **Cross-encoder reranking did not help, and is disabled.** Over a *weak* first
   stage it lifted Recall@5 by 11.8% (95% CI [+0.003, +0.147]). Over the strong
   first stage that ships, **zero of six metrics were distinguishable from
   noise**, while p50 rose from 14.7 ms to 113.7 ms.
3. **Prompting could not make a 1.5B model cite its sources — verification
   could.** Asked for prose with inline citations it produced *zero*, copying the
   RFC's own bibliography markers instead. Restructuring to verified structured
   claims produced **100% citation validity across 65 queries** and **8/8 correct
   refusals** on questions the corpus cannot answer.

## 1. What was built

```
34 RFCs → parse → section-bounded chunks → BGE-small embeddings + BM25 index
query → dense + BM25 → weighted fusion → [optional cross-encoder] → top 5
      → structured claim generation → per-claim verification → cited answer or abstention
```

| Layer | Choice | Justified by |
|---|---|---|
| Vector index | NumPy flat, exact inner product | Measured: 0.076 ms p50, recall 1.0, vs FAISS HNSW 0.094 ms, recall 0.9985 |
| Metadata | SQLite | Few thousand rows, single writer, no service dependency |
| Lexical | Okapi BM25, in-repo | Pinned against `rank_bm25`; 150 lines vs an Elasticsearch dependency |
| Encoder | BGE-small (CLS pooling) | Measured, §3 |
| Reranker | ms-marco MiniLM cross-encoder, **off** | Measured, §4 |
| Generator | Qwen2.5-1.5B-Instruct, greedy | Runs locally at zero cost |
| Service | FastAPI + Uvicorn | Pydantic validation, generated OpenAPI |

Full rationale and rejected alternatives: `ARCHITECTURE.md` §1.

## 2. Evaluation design

65 hand-written queries (52 answerable, 13 expected-abstention) across eight
categories. Every gold citation is **machine-verified**: the section must exist in
the index and the reference keywords must literally appear in it. That check
caught 10 queries where my keywords were paraphrases, which were corrected
against the source.

The relevance unit is `(document, section)` — what a citation resolves to.
Every headline comparison is reported with a **paired bootstrap 95% confidence
interval** over 20,000 resamples, because a 2-point gap on 52 queries is noise.

`DATASET_CARD.md`, `EVALUATION_PLAN.md`.

## 3. Retrieval results

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 | p50 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 alone | 0.5513 | 0.6378 | 0.5089 | 0.5113 | 0.6731 | **0.6 ms** |
| Dense, MiniLM *(baseline)* | 0.5769 | 0.6987 | 0.5007 | 0.5322 | 0.6731 | 8.5 ms |
| Dense, BGE-small | **0.7115** | 0.7564 | 0.6117 | 0.6218 | **0.8077** | 13.7 ms |
| Hybrid (BGE + BM25, w=0.5) | 0.6827 | 0.7500 | 0.5912 | 0.6012 | 0.7885 | 14.7 ms |
| Hybrid + rerank@10 | 0.6859 | 0.7500 | 0.6066 | 0.6113 | 0.8077 | 113.7 ms |

**Encoder change (MiniLM → BGE):** Recall@5 +0.1346 (+23.3%, CI [+0.029, +0.240]),
MRR +0.1110 (+22.2%), nDCG@10 +16.8%, Hit@5 +20.0%, Precision@5 +26.7%.
**5 of 6 significant.**

**Hybrid vs dense on the final index:** 0 of 6 significant. Hybrid is kept as the
default as an explicit judgement about an unmeasured risk — BM25 covers exact
identifier lookups that 10 `exact_term` queries cannot characterise — and it costs
~1 ms. That reasoning is annotated in the config so it is not mistaken for a
measurement.

`RETRIEVAL_BASELINE.md`, `HYBRID_RETRIEVAL.md`.

## 4. Reranking

| First stage | Recall@5 off → on | Significant metrics | p50 off → on |
|---|---|---:|---|
| Weak (MiniLM + RRF) | 0.5994 → 0.6699 (+11.8%) | 1 of 6 | 27.2 → 396.6 ms |
| **Strong (BGE + weighted)** | 0.6827 → 0.6859 (+0.5%) | **0 of 6** | 14.7 → 113.7 ms |

Quality degraded monotonically with candidate depth on the strong first stage. The
reranker — 22.7M parameters, distilled on MS MARCO web passages — is simply not a
better relevance judge than BGE-small on RFC text, so its reordering demotes
correct passages as often as it promotes them.

Built, benchmarked, **disabled by default**, available per request. `RERANKING.md`.

## 5. Generation and grounding

| Metric | Value |
|---|---:|
| **Citation validity rate** | **1.0000** |
| **Answers with zero citations** | **0** |
| Citation correctness (answered) | 0.7250 |
| Citation completeness (answered) | 0.6458 |
| **Correct abstention, `unanswerable`** | **1.0000 (8/8)** |
| Correct abstention, `ambiguous` | 0.4000 (2/5) |
| False abstention on answerable queries | 0.2308 (12/52) |
| Keyword recall (answered) | 0.6917 |
| Evidence hit rate | 0.7885 |
| Uncited assertive-sentence rate | 0.0358 |

The system refuses all three adversarial probes: `SameSite` (absent from
RFC 6265), the HTTP/1.1 connection limit the model "knows" from pretraining but
which this corpus does not contain, and the non-standard 499 status code.

**The trade, stated as a trade:** strict verification buys 100% citation validity
and 8/8 correct refusals at the cost of refusing 12 of 52 answerable queries.
For engineers who will paste an answer into a design document, erring toward
refusal is the right direction — but it is a choice, and the threshold is one knob.

`GENERATION.md`, `PROMPT_DESIGN.md`, `GROUNDING_EVALUATION.md`.

## 6. Service and performance

FastAPI with request-ID propagation, structured JSON logging with credential
redaction, Prometheus metrics, separated liveness/readiness, and a query audit
log pairing every answer with the evidence that produced it.

Latency breakdown, per-stage figures in `LATENCY_RESULTS.csv`. The shape:
retrieval is **~13–18 ms p50**, of which query embedding is roughly 90%;
generation is **seconds** — three orders of magnitude more. This is the fact that
makes the reranking decision obvious: paying ~100 ms for a statistically
indistinguishable quality change is indefensible when generation dominates anyway.

`API.md`, `LOAD_TESTING.md`.

## 7. Engineering quality

**86 tests.** Five bugs were found by tests and measurement rather than by
inspection:

1. **Orphaned vectors on re-ingest** — a changed document left vectors for deleted
   chunks: retrievable, no longer resolvable to a citation. Fixed by making the
   store authoritative and rebuilding the vector matrix in store order.
2. **Non-deterministic top-k tie-breaking** — `argpartition` picks an arbitrary
   member of a tied group, so identical queries could return different results.
   Caught by the `rank_bm25` ranking comparison.
3. **float32 precision loss in BM25 `avgdl`** — caught by the same comparison.
4. **Silently dropped status-code sections** — a heading guard rejected
   digit-initial titles, so RFC 6585 lost the definitions of 428/429/431/511
   entirely.
5. **A thread-unsafe SQLite connection** — one shared connection across FastAPI's
   threadpool corrupted cursor state under concurrent requests, failing once in
   480 requests. Invisible to 85 single-threaded tests and to every offline
   evaluation; found only by an HTTP load test against the running service.

Detector tests carry **positive controls**: the injection detector is asserted
*not* to fire on real RFC text, and the log redactor is asserted to leave an
ordinary question byte-identical. A detector that always fires would otherwise
pass every negative test.

`ROBUSTNESS_TESTS.md`, `SECURITY.md`.

## 8. What "production-grade" does **not** mean here

This system has Docker and an LLM. Neither makes it production-grade, and the
phrase is not used for it. Specifically:

- **It has never served real traffic.**
- **No authentication. No rate limiting.** Every endpoint is open.
- **No admission control.** One client can occupy the GPU indefinitely; p99
  end-to-end is ~98 s and requests queue without bound.
- **The Docker image is unverified.** Docker was unavailable on the development
  machine, so the Dockerfile is written and reviewed but never built or run.
- **Hallucination is constrained and measured, not eliminated.** The guarantee is
  narrow and testable: no sentence reaches the user unless it cited a retrieved
  source and passed two checks against it. That is not the same as being correct.
- **The grounding check is lexical, not entailment.** A sentence contradicting its
  source while reusing its vocabulary would pass.
- **Ingest triggers a synchronous full BM25 rebuild** — a cheap request with an
  expensive server cost.

What it *does* have is engineering discipline: measured decisions with confidence
intervals, reproducible commands, structured observability, 86 tests, and a check
that fails if any number on the CV cannot be resolved from a results file.

## 9. Limitations

- **Evaluation set: 65 queries, one annotator, written by the system's author.**
  Large enough to separate a 20% effect from noise, not a 3% one. Gold evidence
  marks the best section rather than every acceptable one, so recall and citation
  correctness are **lower bounds**.
- **Fusion weight tuned on the same 52 queries it is reported on** — no held-out
  split, so the hybrid numbers are mildly optimistic.
- **Per-category figures rest on 5–15 queries each** and are indicative only.
- **One reranker, two encoders, one generator tested.** "Reranking doesn't help"
  is a claim about this reranker on this corpus.
- **Model revisions are not pinned by hash**, a real reproducibility gap.
- **Corpus is English, point-in-time, and incomplete even in-domain** (RFC 9000/9002
  are absent, so HTTP/3 transport questions are unanswerable by construction).

## 10. What I would do next, ordered by measured impact

1. **Ambiguity detection.** 3 of 5 ambiguous queries were answered when they
   should have asked for clarification — the highest-severity failure, because
   the answer arrives with a real citation attached and looks trustworthy.
2. **Query rewriting or iterative retrieval.** `semantic` evidence hit is 0.250
   and `multi_hop` Recall@5 is 0.3667. These are the two weakest categories and
   one technique addresses both. This is the *measured* case for the agentic
   complexity the brief rightly warns against adding speculatively.
3. **A larger evaluation set with a held-out split**, which is the blocker for
   honestly tuning any threshold.
4. **A larger generator**, to cut the 23% false-abstention rate without touching
   the verification guarantee.
5. **Entailment-based grounding** (NLI) to close the lexical blind spot.
6. **Admission control, streaming, and a generation deadline** before any real
   deployment.

## 11. Reproduce everything

```bash
pip install torch && pip install -r requirements-dev.txt
python3 scripts/fetch_corpus.py
python3 scripts/build_index.py --rebuild
python3 -m pytest tests/ -q
python3 scripts/evaluate_retrieval.py --suite all
python3 scripts/evaluate_retrieval.py --suite final
python3 scripts/evaluate_generation.py --tag main
python3 scripts/benchmark_latency.py
python3 scripts/build_results_tables.py
```

`REPRODUCIBILITY.md` gives the full sequence, the reference environment, and an
explicit statement of which numbers vary by machine (all latency figures) and
which do not (all quality figures).
