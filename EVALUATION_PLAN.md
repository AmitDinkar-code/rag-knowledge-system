# EVALUATION PLAN

Every number published about this system must be reproducible by a third party
on their own machine. This document fixes *what* is measured, *against what*, and
*how*, before any result is quoted.

## 1. Principles

1. **No metric without a baseline.** "Recall@5 = 0.71" is not a result. "Recall@5
   = 0.71 for BGE-small vs 0.58 for MiniLM, same chunks, same 52 queries" is.
2. **No configuration chosen by intuition.** Encoder, chunk size, fusion method,
   fusion weight and rerank depth are each selected from a measured sweep. Where
   the measurement is ambiguous, the write-up says so rather than picking a winner.
3. **Improvements are reported with their cost.** A quality gain that triples
   latency is reported as both numbers, never just the gain.
4. **Deterministic by construction.** Greedy decoding (temperature 0), a fixed
   evaluation file, pinned model revisions, and a recorded environment block in
   every results file.
5. **Automated metrics are treated as proxies.** Where a metric only approximates
   the property it is named after — particularly groundedness — the write-up
   states the proxy and reports a manual spot check alongside it.

## 2. Dataset

`eval/eval_queries.jsonl` — 65 queries, 52 answerable, 13 expected-abstention.
Full description and limitations in `DATASET_CARD.md`. The set is fixed before
tuning and is not modified in response to results.

## 3. Unit of relevance

The unit is the **(document, section)** pair, because that is what a citation
resolves to. A section may be split across several chunks.

- **Recall@k** — over *sections*: of the gold sections, how many have at least one
  chunk in the top k.
- **Precision@k** — over *chunks*: what fraction of the returned k chunks belong to
  a gold section (two chunks of the same gold section both count; both are useful
  context).
- **Hit@k / evidence-source hit rate** — fraction of queries with ≥1 gold section
  in the top k. This is the metric that most directly predicts whether the
  generator can be grounded at all.
- **MRR** — reciprocal rank of the first chunk belonging to any gold section.
- **nDCG@k** — binary gain, log2 discount; a section already credited earns no
  further gain, so returning five chunks of one section is not rewarded as five
  distinct findings.

Aggregation is a macro-average over queries. Queries with no gold evidence
(ambiguous, unanswerable) are excluded from retrieval metrics and scored
separately on abstention.

## 4. Baselines

| Phase | Baseline | Compared against |
|---|---|---|
| 2 — dense | `all-MiniLM-L6-v2`, 220/40 chunks | BGE-small; chunk 120/350; overlap 0/40/80 |
| 3 — lexical & hybrid | BM25 alone, and dense alone | RRF (k=10/20/60) and weighted fusion (0.3/0.5/0.7) |
| 3 — lexical ablation | BM25 with stemming + compound expansion | without stemming; without compound expansion |
| 4 — reranking | The best Phase-3 configuration, reranking **off** | reranking on, at candidate depths 10/20/30/50 |
| 5 — generation | Retrieval-only (no generation) | Grounded generation with citations |

The Phase-4 baseline is deliberately the *tuned* Phase-3 system, not a weak one.
Measuring a reranker against a deliberately bad first stage inflates the gain.

## 5. Retrieval protocol

- Fixed evaluation file; every configuration sees identical queries.
- Models warmed before timing (a cold first query costs tens of seconds of model
  loading and would otherwise dominate every latency figure).
- Raw per-query records written to `results/retrieval_*_per_query.jsonl`,
  including the full ranked list and which items were relevant, so any aggregate
  can be recomputed independently.
- Reproduce: `python3 scripts/evaluate_retrieval.py --suite {dense|hybrid|rerank}`

## 6. Generation and grounding protocol

Five properties are measured over all 65 queries:

| Property | How it is measured | Honest status |
|---|---|---|
| **Answer correctness** | Fraction of `answer_keywords` present in the answer | Proxy. Rewards a correct answer phrased differently only if it uses the key terms. Lower bound. |
| **Citation validity** | Every `[S#]` resolves to a supplied source | Exact |
| **Citation correctness** | ≥1 cited section is a gold evidence section | Exact, given the gold annotation |
| **Citation completeness** | Fraction of gold sections that were cited | Exact, given the gold annotation |
| **Groundedness** | Per-sentence: does the sentence's content overlap the text of the source it cites? | **Proxy** — lexical overlap, not entailment. Reported with a manual spot check. |
| **Abstention quality** | Abstained on expected-abstention queries; did *not* abstain on answerable ones | Exact |
| **Unsupported-answer rate** | Non-abstaining answers containing ≥1 assertive sentence with no citation | Exact on citation presence; does not prove the claim is false |

**On LLM-as-judge:** a judge is implemented (`--judge`) but is **not** the primary
evidence. The only model available locally is the same 1.5B model that produced
the answers, so it would be grading its own work — a known bias, and a 1.5B model
is a weak judge regardless. The headline grounding numbers are the deterministic
ones above, supplemented by a manual review of a fixed sample recorded in
`GROUNDING_EVALUATION.md`.

Reproduce: `python3 scripts/evaluate_generation.py`

## 7. Latency protocol

- Measured after warmup, on an idle machine, reporting nearest-rank p50/p95/p99
  (no interpolation).
- Component breakdown recorded separately: embed, dense, BM25, fusion, rerank,
  hydrate, generation.
- Concurrency measured against the live HTTP service, not by calling Python
  functions in a loop.
- Reproduce: `python3 scripts/benchmark_latency.py`, `python3 scripts/load_test.py`

## 8. Environment recorded with every result

Python version, OS/architecture, torch version, compute device, git revision and
timestamp are written into every results file. The reference machine is:

| | |
|---|---|
| Machine | Apple M4, 10 cores, 16 GB unified memory |
| OS | macOS (Darwin 27.0.0), arm64 |
| Python | 3.13.9 |
| torch | 2.13.0, MPS backend |

Results on other hardware will differ, particularly latency. Quality metrics
should not.

## 9. What would invalidate these results

Stated up front, so the write-up can be checked against it:

- The evaluation set is small (52 scored queries). Gaps of ~1–2 points are noise.
- Gold evidence is single-annotator and may be incomplete, so recall is a lower
  bound.
- The evaluation set was written by the system's author.
- Keyword-based correctness under-counts correct answers phrased in other words.
- Lexical-overlap groundedness cannot detect a fluent sentence that contradicts
  its own cited source; only the manual sample addresses that.
