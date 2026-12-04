# RERANKING (Phase 4) — cross-encoder

## Reproduce

```bash
python3 scripts/evaluate_retrieval.py --suite rerank   # weak first stage (MiniLM)
python3 scripts/evaluate_retrieval.py --suite final    # strong first stage (BGE)
python3 scripts/compare_runs.py results/retrieval_rerank_per_query.jsonl \
    --baseline rerank_off --candidate rerank_in30
python3 scripts/compare_runs.py results/retrieval_final_per_query.jsonl \
    --baseline final_weighted_0.5 --candidate final_weighted_0.5_rerank10
python3 scripts/verify/check_rerank_results.py
```

## What a cross-encoder does differently

A bi-encoder embeds the query and the passage **independently**, so it can never
model interaction between their terms; the whole passage is compressed to one
vector before the query is seen. A cross-encoder concatenates the pair and runs
full attention across both. It is far more accurate per pair and far more
expensive: one forward pass **per candidate**, rather than one per query.

Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (22.7M parameters), fp32 on MPS.

The interesting question is therefore not "does reranking help" but "does it help
enough, given this first stage, to justify the latency".

![Reranking quality and latency vs candidate depth](results/figures/reranking_tradeoff.png)

## Result 1 — over a weak first stage (MiniLM + RRF hybrid)

52 queries. Baseline `rerank_off` = `hybrid_rrf_k60` on the MiniLM index.

| Candidates scored | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 | p50 | p95 | rerank p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0 (off)** | 0.5994 | 0.6955 | 0.5008 | 0.5213 | 0.6923 | **27.2 ms** | 86.8 ms | — |
| 10 | 0.6571 | 0.6955 | 0.5627 | 0.5741 | 0.7500 | 404.6 ms | 1040.7 ms | 285.7 ms |
| 20 | 0.6667 | 0.6859 | 0.5804 | 0.5805 | **0.7692** | 260.2 ms | 648.3 ms | 218.7 ms |
| **30** | **0.6699** | 0.6955 | 0.5798 | **0.5830** | **0.7692** | 396.6 ms | 972.8 ms | 319.7 ms |
| 50 | 0.6699 | 0.6859 | 0.5774 | 0.5793 | **0.7692** | 576.4 ms | 1487.1 ms | 538.4 ms |

Also measured, reranking applied to each single-retriever first stage:

| First stage | Recall@5 | MRR | p50 |
|---|---:|---:|---:|
| Dense → rerank@30 | 0.6474 | 0.5427 | 320.8 ms |
| BM25 → rerank@30 | 0.6410 | 0.5661 | 312.8 ms |

Paired bootstrap, `rerank_off` → `rerank_in30`
(`results/compare_rerank_minilm.json`):

| Metric | Off | On | Δ | Relative | 95% CI | p | Verdict |
|---|---:|---:|---:|---:|---|---:|---|
| Recall@5 | 0.5994 | 0.6699 | +0.0705 | **+11.8%** | [+0.003, +0.147] | 0.040 | **significant** |
| MRR | 0.5008 | 0.5798 | +0.0790 | +15.8% | [−0.011, +0.171] | 0.086 | not distinguishable |
| nDCG@10 | 0.5213 | 0.5830 | +0.0617 | +11.8% | [−0.005, +0.130] | 0.073 | not distinguishable |
| Hit@5 | 0.6923 | 0.7692 | +0.0769 | +11.1% | [−0.019, +0.192] | 0.199 | not distinguishable |
| Recall@10 | 0.6955 | 0.6955 | 0.0000 | 0.0% | [−0.058, +0.058] | 1.000 | not distinguishable |

**Reading:** exactly one metric clears the significance bar. MRR and nDCG move by
a similar relative amount but their intervals include zero at this sample size.
The honest summary is "Recall@5 improved by 11.8% (95% CI [+0.003, +0.147]);
other metrics moved in the same direction but are not distinguishable from noise
on 52 queries" — not "reranking improved retrieval by 16%".

Note that **Recall@10 is unchanged at exactly 0.6955**. That is expected and is a
useful sanity check: a reranker reorders a fixed candidate pool, so it can move
evidence into the top 5 but cannot introduce evidence the first stage never
retrieved. Any reported gain in Recall@10 here would have indicated a bug.

## Result 2 — over the strong first stage (BGE + weighted fusion)

| Candidates scored | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 | p50 |
|---|---:|---:|---:|---:|---:|---:|
| **0 (off)** | 0.6827 | **0.7500** | 0.5912 | 0.6012 | 0.7885 | **14.7 ms** |
| 10 | 0.6859 | 0.7500 | 0.6066 | 0.6113 | 0.8077 | 113.7 ms |
| 20 | 0.6699 | 0.6859 | 0.5797 | 0.5788 | 0.7692 | 213.0 ms |
| 30 | 0.6603 | 0.6955 | 0.5782 | 0.5822 | 0.7500 | 295.3 ms |
| 50 | 0.6603 | 0.6859 | 0.5754 | 0.5782 | 0.7500 | 537.2 ms |

Paired bootstrap, `final_weighted_0.5` → `final_weighted_0.5_rerank10`
(`results/compare_rerank_bge.json`):

| Metric | Off | On | Δ | Relative | 95% CI | Verdict |
|---|---:|---:|---:|---:|---|---|
| Recall@5 | 0.6827 | 0.6859 | +0.0032 | +0.5% | [−0.039, +0.048] | not distinguishable |
| Recall@10 | 0.7500 | 0.7500 | 0.0000 | 0.0% | [0.000, 0.000] | not distinguishable |
| MRR | 0.5912 | 0.6066 | +0.0154 | +2.6% | [−0.054, +0.086] | not distinguishable |
| nDCG@10 | 0.6012 | 0.6113 | +0.0101 | +1.7% | [−0.033, +0.055] | not distinguishable |
| Hit@5 | 0.7885 | 0.8077 | +0.0192 | +2.4% | [−0.058, +0.096] | not distinguishable |

**0 of 6 metrics distinguishable from noise**, and every depth beyond 10
*degrades* quality while costing 14×–36× the latency.

## The decision

**Reranking is disabled by default** (`RerankConfig.enabled = False`). It remains
available per request (`{"rerank": true}` on `POST /query`).

The reasoning, in full: the reranker is a 22.7M-parameter model distilled on
MS MARCO web passages. The first-stage retriever it was meant to improve on has
been replaced by BGE-small, a 33M-parameter model trained on a large retrieval
mixture. On this corpus the reranker is simply **not a better relevance judge
than the retriever it is reranking**, so its reordering is as likely to demote a
correct passage as to promote one. Deeper candidate pools give it more
opportunities to make that mistake, which is exactly the monotone degradation
visible in the depth column.

Paying 8× latency for a change indistinguishable from zero is not a trade worth
making by default.

**When it would be worth re-enabling**, with the measurement that would justify it:

- If the first stage is weakened (a smaller encoder, or a much larger corpus
  where dense recall degrades) — Result 1 shows the gain returns.
- For `multi_hop` queries specifically: reranking at depth 10 lifted multi-hop
  MRR from 0.3833 to **0.5952** in the per-category breakdown. n = 5, so this is
  a hypothesis worth testing on more queries, not a result.
- With a stronger reranker (`bge-reranker-base`, or a large cross-encoder),
  which was not tested here.

## Cost

| | |
|---|---|
| Reranker load time | ~2 s (one-off, at startup) |
| Reranking 10 candidates | 97.4 ms (p50) |
| Reranking 30 candidates | 304.7 ms (p50) |
| Reranking 50 candidates | ~538 ms |

Two reranking latency figures appear in this repository and they measure
different things; neither contradicts the other:

* **113.7 ms** (`results/retrieval_final_summary.csv`) is the end-to-end p50 of a
  reranked query *during the evaluation sweep* — 52 answerable queries, single pass.
* **130.6 ms** (`LATENCY_RESULTS.csv`) is the p50 from the dedicated latency
  benchmark — all 65 queries, 3 repeats, run on an otherwise idle machine.

The evaluation figure is the one quoted when comparing configurations, because
it was measured in the same run as the quality numbers it is traded against.
| Scaling | Linear in candidate count, as expected: one forward pass per pair |
| Peak RSS contribution | see `results/latency_report.json` |

## Limitations

- One reranker tested. "Cross-encoder reranking does not help here" is a claim
  about `ms-marco-MiniLM-L-6-v2` on this corpus, not about reranking in general.
- 52 queries; per-category claims rest on 5–15 each.
- MPS fp32. A quantised or batched-optimised deployment would narrow the latency
  gap, though not by the order of magnitude that would change the decision.
