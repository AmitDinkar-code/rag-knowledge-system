# GENERATION (Phase 5) — grounded answers with citations

## Reproduce

```bash
python3 scripts/evaluate_generation.py --tag main
python3 scripts/verify/check_grounding.py
```

Outputs: `results/generation_main_raw.json` (full per-query records including
per-sentence support analysis), `results/generation_main_per_query.csv`.

## Setup

| | |
|---|---|
| Generator | `Qwen/Qwen2.5-1.5B-Instruct`, fp16 on MPS |
| Decoding | Greedy, `temperature = 0` — deterministic, reproducible |
| Retrieval | BGE-small + BM25, weighted fusion (w = 0.5), reranking off |
| Context | Top 5 passages, each truncated to 1,800 characters |
| Dataset | All **65** evaluation queries (52 answerable, 13 expected-abstention) |
| Environment | Apple M4, 16 GB, macOS Darwin 27.0.0 arm64, Python 3.13.9, torch 2.13.0, MPS |

## The architecture, and why it is not a normal RAG prompt

The model does **not** write the answer. It emits a JSON object of discrete
claims, each citing source labels:

```json
{"sufficient": true,
 "claims": [{"text": "The 429 status code indicates that the user has sent too many requests in a given amount of time.",
             "sources": ["S2"]}],
 "missing": ""}
```

Each claim is then **verified against the source it cites** before it is allowed
into the answer, on two tests:

1. **Content overlap ≥ 0.5** — at least half the claim's content tokens (stemmed,
   stop-words and framing verbs removed) must appear in the cited source.
2. **No unsupported distinctive term** — any token in the claim that is rare in
   the corpus (IDF ≥ 4.0, taken from the BM25 index) must appear in the cited
   source. A token the corpus has never seen is treated as maximally rare.

A claim failing against its cited source is re-scored against every other
retrieved source; if one supports it the citation is **repaired**, otherwise the
claim is dropped. If no claim survives, the system abstains.

The answer text is composed by the system from surviving claims. `PROMPT_DESIGN.md`
documents the two designs that failed before this one, and why.

## Results

### Citation quality

| Metric | Value | Meaning |
|---|---:|---|
| **Citation validity rate** | **1.0000** | Every `[S#]` in every answer resolves to a source that was actually retrieved. No invented labels, across 65 queries. |
| **Answers with zero citations** | **0** | Every non-abstaining answer cites something |
| Citation correctness (answered) | 0.7250 | Fraction of answers citing ≥1 *annotated gold* section |
| Citation completeness (answered) | 0.6458 | Fraction of gold sections actually cited |
| Mean citations per answer | 1.45 | |

Citation validity of 1.0 is a **structural** guarantee, not a lucky result: a
label that does not appear in the supplied sources cannot pass verification.

### Abstention

| Metric | Value |
|---|---:|
| Correct abstention rate (13 expected-abstention queries) | **0.7692** |
| — on `unanswerable` (8 queries) | **1.0000** |
| — on `ambiguous` (5 queries) | 0.4000 |
| Answered when abstention was expected | 0.2308 |
| Abstained on an answerable query (false abstention) | 0.2308 |

**All 8 unanswerable queries were correctly refused**, including the three
designed as hallucination traps:

- *"What does the SameSite cookie attribute do?"* — a term verified absent from
  RFC 6265, which the model answered confidently before verification existed.
- *"What is the recommended maximum number of concurrent TCP connections per
  origin in HTTP/1.1?"* — the widely known answer ("two") comes from the
  obsoleted RFC 2616 and is not in this corpus. The system refused rather than
  reciting it from pretraining.
- *"What does the HTTP 499 status code mean?"* — a plausible-looking code that is
  not standardised.

Ambiguous queries are the clear weakness and are analysed in `FAILURE_ANALYSIS.md`.

### Answer content

| Metric | Value |
|---|---:|
| Keyword recall, answered queries | 0.6917 |
| Keyword recall, all answerable (abstentions count as 0) | 0.5321 |
| Evidence hit rate (gold section in top 5) | 0.7885 |
| Uncited assertive-sentence rate | 0.0358 |
| Mean support ratio (lexical proxy) | 0.9599 |
| Supported-sentence rate (≥ 0.6 overlap) | 0.9750 |

Keyword recall is a **lower bound** on correctness: an answer that is right but
phrased differently scores low. The gap between 0.6917 and 0.5321 is entirely the
cost of false abstentions.

### By category

| Category | n | Abstention | Evidence hit | Keyword recall | Citation correctness |
|---|---:|---:|---:|---:|---:|
| `numerical` | 8 | 0.125 | **1.000** | **1.000** | 0.857 |
| `direct_lookup` | 15 | 0.067 | 0.867 | 0.738 | 0.786 |
| `exact_term` | 10 | 0.200 | 0.900 | 0.625 | **0.875** |
| `multi_hop` | 5 | 0.400 | **1.000** | 0.611 | 0.667 |
| `multi_document` | 6 | 0.167 | 0.667 | 0.533 | 0.400 |
| `semantic` | 8 | **0.625** | **0.250** | 0.278 | 0.333 |
| `ambiguous` | 5 | 0.400 | — | — | — |
| `unanswerable` | 8 | **1.000** | — | — | — |

Category counts are 5–15. These are indicative, not conclusive.

`numerical` is perfect on evidence and keyword recall — status-code questions are
exactly what section-bounded chunking and a citation-first design are good at.
`semantic` is the weakest on every axis, and its 0.625 abstention rate is mostly
*retrieval* failure (evidence hit 0.250) rather than verification failure.

### Latency

| Percentile | End-to-end | Generation only |
|---|---:|---:|
| p50 | 11,712 ms | 11,625 ms |
| p95 | 65,072 ms | 64,952 ms |
| p99 | 98,633 ms | 98,536 ms |

**Generation is ~99% of end-to-end latency.** Retrieval is ~13 ms; the model runs
at 14.6 tok/s on MPS. The p99 outliers are queries where the model emits many
claims before the JSON closes.

This is slow, and it is the honest cost of running a local model with no API key.
It is also precisely why paying 100 ms for a reranker whose benefit is
statistically indistinguishable from zero is a bad trade.

## The trade this design makes, stated plainly

Verification buys **precision at the cost of recall**:

- Citation validity 1.0, zero uncited answers, and 8/8 unanswerable queries
  refused.
- **12 of 52 answerable queries (23%) were refused despite having retrieved the
  correct evidence.**

For the users described in `REQUIREMENTS.md` — engineers who will paste the
answer into a design document — that is the right direction to err. A different
product would choose differently, and the threshold (0.5 overlap, 4.0 IDF) is a
single knob.

## Limitations

- **A 1.5B model is the binding constraint** on answer quality. The verification
  layer is model-independent; a larger model would raise keyword recall and cut
  false abstentions without changing the guarantee.
- **Keyword recall is a weak proxy** for correctness.
- **The support test is lexical, not entailment.** See `GROUNDING_EVALUATION.md`.
- **Thresholds were set by inspection** on a handful of probe queries, not tuned
  on a held-out split.
- **No conversation history.** Not implemented because no evaluated use case
  needs it, and it would add a second injection surface.
