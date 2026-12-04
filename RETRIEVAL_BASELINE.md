# RETRIEVAL BASELINE (Phase 2) — dense retrieval

## Reproduce

```bash
python3 scripts/fetch_corpus.py
python3 scripts/build_index.py --rebuild
python3 scripts/evaluate_retrieval.py --suite dense
python3 scripts/compare_runs.py results/retrieval_dense_per_query.jsonl \
    --baseline dense_minilm_c220 --candidate dense_bge_c220
```

Outputs: `results/retrieval_dense_summary.csv`,
`results/retrieval_dense_per_query.jsonl`, `results/retrieval_dense_raw.json`.

## Setup

| | |
|---|---|
| Dataset | `eval/eval_queries.jsonl`, **52 answerable queries** (13 abstention queries excluded — they have no gold evidence) |
| Corpus | 34 RFCs, 2,779 chunks |
| Relevance unit | `(document, section)` — what a citation resolves to |
| Similarity | Cosine, via inner product on L2-normalised vectors |
| Top-k retrieved | 10 |
| Environment | Apple M4, 16 GB, macOS Darwin 27.0.0 arm64, Python 3.13.9, torch 2.13.0, MPS |
| Decoding | n/a (retrieval only) |

**Baseline:** `sentence-transformers/all-MiniLM-L6-v2`, 220/40 chunks — the
common default choice, and the thing every other configuration is measured
against.

## Results

![Retrieval quality by configuration](results/figures/retrieval_comparison.png)

| Run | Encoder | Chunk | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 | p50 latency |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `dense_minilm_c220` *(baseline)* | MiniLM-L6 | 220/40 | 0.5769 | 0.6987 | 0.5007 | 0.5322 | 0.6731 | 8.5 ms |
| **`dense_bge_c220`** | **BGE-small** | 220/40 | **0.7115** | **0.7564** | **0.6117** | **0.6218** | **0.8077** | 12.0 ms |
| `dense_minilm_c120` | MiniLM-L6 | 120/24 | 0.5481 | 0.7179 | 0.5009 | 0.5328 | 0.6538 | 7.7 ms |
| `dense_minilm_c350` | MiniLM-L6 | 350/60 | 0.5609 | 0.7019 | 0.4992 | 0.5282 | 0.6154 | 11.8 ms |
| `dense_minilm_c220_ov0` | MiniLM-L6 | 220/0 | 0.5962 | 0.6795 | 0.4915 | 0.5215 | 0.6923 | 10.3 ms |
| `dense_minilm_c220_ov80` | MiniLM-L6 | 220/80 | 0.5513 | 0.6795 | 0.4893 | 0.5215 | 0.6154 | 9.0 ms |

## The encoder decision, tested rather than eyeballed

Paired bootstrap over the 52 queries, 20,000 resamples
(`results/compare_minilm_vs_bge.json`):

| Metric | MiniLM | BGE-small | Δ | Relative | 95% CI | p | Verdict |
|---|---:|---:|---:|---:|---|---:|---|
| Recall@5 | 0.5769 | 0.7115 | +0.1346 | **+23.3%** | [+0.029, +0.240] | 0.012 | **significant** |
| Recall@10 | 0.6987 | 0.7564 | +0.0577 | +8.3% | [+0.000, +0.135] | 0.102 | not distinguishable |
| MRR | 0.5007 | 0.6117 | +0.1110 | **+22.2%** | [+0.018, +0.202] | 0.019 | **significant** |
| nDCG@10 | 0.5322 | 0.6218 | +0.0896 | **+16.8%** | [+0.024, +0.156] | 0.007 | **significant** |
| Hit@5 | 0.6731 | 0.8077 | +0.1346 | **+20.0%** | [+0.019, +0.250] | 0.035 | **significant** |
| Precision@5 | 0.1731 | 0.2192 | +0.0462 | **+26.7%** | [+0.012, +0.085] | 0.012 | **significant** |

**5 of 6 metrics are distinguishable from noise at 95%.** This is the single
largest quality change in the whole project, and it cost 3.5 ms of extra latency
and 46 MB more on disk.

Two plausible reasons, neither of which this evaluation separates: BGE-small is
a newer, better-trained retrieval model, and it is *asymmetric* — it applies an
instruction prefix to queries but not to passages, which suits a short-question /
long-passage workload. Attributing the gain to one or the other would require an
ablation that was not run.

## Chunking

220 target tokens beats both 120 and 350 on Recall@5. The overlap result is
**not** clean: zero overlap wins on Recall@5 and Hit@5 but loses on Recall@10,
and the whole spread (0.5481–0.5962 Recall@5) sits inside the noise band the
bootstrap shows at this sample size. 220/40 is kept because it is never worst on
any metric — a weaker justification than the encoder decision, and stated as such.

## Where dense retrieval is weak

Per-category Recall@5 for the chosen BGE configuration:

| Category | n | Recall@5 | Comment |
|---|---:|---:|---|
| `numerical` | 8 | **1.0000** | Status-code questions land exactly |
| `direct_lookup` | 15 | 0.9333 | The base case works |
| `exact_term` | 10 | 0.9000 | Better than expected for a bi-encoder |
| `multi_hop` | 5 | 0.3667 | Cannot chain: retrieves hop 1, misses hop 2 |
| `multi_document` | 6 | 0.2778 | **Worse than BM25 (0.3889)** |
| `semantic` | 8 | 0.3125 | Weakest overall, for every method |

Category counts are 5–15, so these are indicative, not conclusive.

Two failures are real and explain the rest of the project:

1. **Multi-document questions.** "Compare HPACK and QPACK" needs evidence from
   two RFCs. A single query embedding sits somewhere between the two documents
   and retrieves neither cleanly. BM25 does better here because the distinctive
   terms are literally present.
2. **Multi-hop questions.** "If I get a 429, which header should I honour and
   what values does it take?" requires finding §4 of RFC 6585, noticing it
   mentions `Retry-After`, then finding the `Retry-After` definition in RFC 9110.
   One-shot retrieval structurally cannot do this.

The worked example that motivated Phase 3: for *"What does the 429 status code
mean?"*, the MiniLM dense retriever ranked the correct section (RFC 6585 §4)
outside the top 5, while BM25 ranked it **2nd** — the digits `429` are a decisive
lexical signal that an embedding blurs.

## Limitations

- 52 queries. Differences under ~5 points are not resolvable; that is why the
  bootstrap is reported next to every headline claim.
- Gold evidence is single-annotator and may be incomplete, so these recall
  figures are a **lower bound**.
- Only two encoders were compared, both small. A larger encoder
  (`bge-base`, `e5-large`) was not tested, so "BGE-small is the best encoder" is
  **not** claimed — only that it beats MiniLM-L6 here.
