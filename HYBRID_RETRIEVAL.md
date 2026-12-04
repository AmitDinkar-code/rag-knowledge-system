# HYBRID RETRIEVAL (Phase 3) — BM25, dense, and fusion

## Reproduce

```bash
python3 scripts/evaluate_retrieval.py --suite hybrid   # on the MiniLM index
python3 scripts/evaluate_retrieval.py --suite final    # on the chosen BGE index
python3 scripts/compare_runs.py results/retrieval_hybrid_per_query.jsonl \
    --baseline bm25_only --candidate hybrid_weighted_0.5
python3 scripts/compare_runs.py results/retrieval_final_per_query.jsonl \
    --baseline final_dense_bge --candidate final_weighted_0.7
```

## Fusion methods

**Reciprocal Rank Fusion** — `score(d) = Σᵣ 1/(k + rankᵣ(d))`. Uses only ranks,
so it needs no calibration between a cosine similarity in [−1, 1] and an
unbounded BM25 score. `k` damps the influence of top ranks; smaller `k` makes the
head of each list count for more.

**Weighted score fusion** — min–max normalise each retriever's scores over the
candidate pool, then take a convex combination with weight `w` on dense. More
expressive, but the normalisation is per-query over a truncated list, so a query
where one retriever returns a single weak candidate can see that candidate
normalised to 1.0.

## Results on the MiniLM index (52 queries)

![Change in Recall@5 with 95% bootstrap intervals](results/figures/significance_intervals.png)

The figure above is the summary of this whole phase: the encoder change and
fusion-over-BM25 clear zero; fusion-over-dense and reranking on the strong
stage do not.

| Run | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 | p50 |
|---|---:|---:|---:|---:|---:|---:|
| `bm25_only` | 0.5513 | 0.6378 | 0.5089 | 0.5113 | 0.6731 | **0.7 ms** |
| `dense_only` | 0.5769 | 0.6987 | 0.5007 | 0.5322 | 0.6731 | 18.0 ms |
| `hybrid_rrf_k60` | 0.5994 | 0.6955 | 0.5008 | 0.5213 | 0.6923 | 13.7 ms |
| `hybrid_rrf_k20` | 0.6090 | 0.6955 | 0.5053 | 0.5251 | 0.6923 | 7.8 ms |
| `hybrid_rrf_k10` | 0.6282 | 0.6763 | 0.5152 | 0.5280 | 0.7308 | 8.6 ms |
| `hybrid_weighted_0.3` | 0.6282 | 0.7051 | 0.5063 | 0.5312 | 0.7308 | 8.1 ms |
| **`hybrid_weighted_0.5`** | **0.6474** | 0.7051 | **0.5283** | **0.5510** | **0.7500** | 9.5 ms |
| `hybrid_weighted_0.7` | 0.6090 | **0.7115** | 0.5207 | 0.5444 | 0.6923 | 9.4 ms |

Paired bootstrap, `bm25_only` → `hybrid_weighted_0.5`
(`results/compare_bm25_vs_hybrid.json`):

| Metric | BM25 | Hybrid | Δ | Relative | 95% CI | Verdict |
|---|---:|---:|---:|---:|---|---|
| Recall@5 | 0.5513 | 0.6474 | +0.0962 | +17.4% | [+0.029, +0.173] | **significant** |
| Recall@10 | 0.6378 | 0.7051 | +0.0673 | +10.6% | [+0.010, +0.135] | **significant** |
| Hit@5 | 0.6731 | 0.7500 | +0.0769 | +11.4% | [+0.019, +0.154] | **significant** |
| Precision@5 | 0.1500 | 0.1923 | +0.0423 | +28.2% | [+0.012, +0.077] | **significant** |
| MRR | 0.5089 | 0.5283 | +0.0194 | +3.8% | [−0.055, +0.097] | not distinguishable |
| nDCG@10 | 0.5113 | 0.5510 | +0.0397 | +7.8% | [−0.018, +0.105] | not distinguishable |

With a mid-strength dense retriever, fusion is a clear win over either component.

## Results on the chosen BGE index — and the finding that matters

| Run | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 | p50 |
|---|---:|---:|---:|---:|---:|---:|
| `final_bm25` | 0.5513 | 0.6378 | 0.5089 | 0.5113 | 0.6731 | **0.6 ms** |
| **`final_dense_bge`** | **0.7115** | 0.7564 | 0.6117 | 0.6218 | **0.8077** | 13.7 ms |
| `final_rrf_k10` | 0.6378 | 0.7500 | 0.5480 | 0.5652 | 0.7308 | 12.0 ms |
| `final_rrf_k60` | 0.6378 | 0.6859 | 0.5340 | 0.5413 | 0.7308 | 12.0 ms |
| `final_weighted_0.3` | 0.6763 | 0.7051 | 0.5401 | 0.5522 | 0.7885 | 11.7 ms |
| `final_weighted_0.5` | 0.6827 | 0.7500 | 0.5912 | 0.6012 | 0.7885 | 14.7 ms |
| `final_weighted_0.7` | 0.6923 | **0.7853** | **0.6125** | **0.6243** | 0.7885 | 13.2 ms |

Paired bootstrap, `final_dense_bge` → `final_weighted_0.7`
(`results/compare_dense_vs_hybrid.json`):

| Metric | Dense | Hybrid | Δ | Relative | 95% CI | Verdict |
|---|---:|---:|---:|---:|---|---|
| Recall@5 | 0.7115 | 0.6923 | −0.0192 | −2.7% | [−0.096, +0.058] | not distinguishable |
| Recall@10 | 0.7564 | 0.7853 | +0.0288 | +3.8% | [+0.000, +0.067] | not distinguishable |
| MRR | 0.6117 | 0.6125 | +0.0008 | +0.1% | [−0.057, +0.059] | not distinguishable |
| nDCG@10 | 0.6218 | 0.6243 | +0.0025 | +0.4% | [−0.037, +0.044] | not distinguishable |
| Hit@5 | 0.8077 | 0.7885 | −0.0192 | −2.4% | [−0.096, +0.058] | not distinguishable |
| Precision@5 | 0.2192 | 0.2115 | −0.0077 | −3.5% | [−0.031, +0.015] | not distinguishable |

**0 of 6 metrics are distinguishable from noise.** Once the dense retriever is
strong enough, fusion stops paying on this evaluation set.

This is the opposite of the result the project expected, and it is the honest
one. Stating "hybrid retrieval improved recall by 17%" as a headline would be
true only of the *weaker* encoder — a real number describing a system that was
then replaced.

### Why hybrid is still the default

Not because it measured better. It did not. It is the default for two stated
reasons:

1. **It covers a known dense failure mode that 52 queries cannot resolve.** BM25
   is the component that handles an exact identifier, a rare token or a typo'd
   product name. The evaluation set has 10 `exact_term` queries, far too few to
   establish anything about the tail of identifier lookups a real user base
   would generate.
2. **It is nearly free.** BM25 adds ~1 ms to a ~13 ms retrieval.

The decision is therefore a judgement about unmeasured risk, not a measured
improvement, and it is labelled that way in the code (`config.py:HybridConfig`).
Switching to `method="dense"` is a per-request parameter.

## Where each method fails

Per-category Recall@5:

| Category | n | BM25 | Dense (BGE) | Hybrid 0.5 |
|---|---:|---:|---:|---:|
| `direct_lookup` | 15 | 0.6333 | **0.9333** | 0.8667 |
| `exact_term` | 10 | 0.8500 | 0.9000 | **0.9000** |
| `numerical` | 8 | 0.6250 | **1.0000** | **1.0000** |
| `multi_document` | 6 | **0.3889** | 0.2778 | 0.2778 |
| `multi_hop` | 5 | 0.3667 | 0.3667 | **0.4667** |
| `semantic` | 8 | 0.1875 | **0.3125** | 0.1875 |

**BM25 fails when** the user's words differ from the specification's. *"How do I
stop a browser from keeping a sensitive response?"* shares no content term with
"no-store", and BM25 scores 0.1875 on the semantic category.

A second, more interesting BM25 failure is visible in the raw records: for
`Cache-Control no-store`, BM25's top hit is RFC 9204 Appendix A — the QPACK
**static table**, which literally lists `cache-control` and `no-store` as header
names. Every query term is present, at high frequency, in a passage that answers
nothing. Term matching cannot tell a definition from an index entry.

**Dense fails when** the decisive signal is a literal token. `429`, `s-maxage`
and `jti` are near-meaningless to an embedding; BM25 scores 0.85 on
`exact_term` almost entirely on this. It also fails on multi-document questions
(0.2778, below BM25's 0.3889) because one query vector cannot sit near two
distinct documents at once.

**Both fail on `semantic` and `multi_hop`** — 0.19–0.47. These are the honest
weak spots of the system, and no amount of fusion fixes them: multi-hop needs
iterative retrieval (retrieve, read, re-query), which was not built because the
brief asks for agentic complexity only when an evaluated use case justifies it.
The measured case for building it is exactly this row of the table.

## Limitations

- 52 queries; per-category cells hold 5–15. Category numbers are indicative.
- Only two fusion families tested (RRF, weighted min–max). Learned fusion and
  score-distribution normalisation were not tried.
- The `w = 0.7` weight was selected on the same 52 queries it is reported on.
  With no held-out split, that value is mildly overfitted — which is a further
  reason not to treat the hybrid-vs-dense gap as real.
