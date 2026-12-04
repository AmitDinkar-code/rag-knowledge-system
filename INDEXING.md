# INDEXING

The three persisted stores, why each is built the way it is, and the measurements
that justify the choices.

Reproduce: `python3 scripts/build_index.py --rebuild`
Verify:    `python3 scripts/verify/check_index.py`

## 1. What is persisted

| Store | File | Contents |
|---|---|---|
| Vectors | `data/index/vectors.npy` + `vector_meta.json` | 2,779 × 384 float32, L2-normalised, in store order |
| Lexical | `data/index/bm25.pkl` | Inverted index: postings, document lengths, IDF table |
| Metadata | `data/index/metadata.sqlite3` | Documents, chunks, chunk text, citations, index metadata |

## 2. Dense index

### 2.1 Similarity metric

Embeddings are L2-normalised at encode time, so **inner product is cosine
similarity**. Normalising once at index time rather than dividing at query time
turns every search into a single matrix multiply with no per-query normalisation.
Check G2 asserts that all stored vectors have unit norm — if a future encoder
change silently disabled normalisation, inner-product scores would stop being
cosine and the check would fail rather than the system quietly degrading.

### 2.2 Pooling is read from the model, not assumed

Each encoder declares its pooling in `1_Pooling/config.json` on the Hub, and
that declaration is honoured:

| Model | Pooling | Query prefix |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | mean | none |
| `BAAI/bge-small-en-v1.5` | **CLS** | `Represent this sentence for searching relevant passages: ` |

This is not a detail. Applying mean pooling to BGE — which is what a hardcoded
implementation would do — silently degrades it, and the degradation looks like
"BGE isn't better", which is the wrong conclusion from a broken measurement.

### 2.3 Backend choice, measured

ARCHITECTURE.md claims a flat exact index is correct at this scale. Measured on
2,779 vectors × 384 dims, 65 queries, top-k = 10, 5 repeats
(`python3 scripts/benchmark_vector_backends.py`):

| Backend | Build | p50 search | p95 search | Recall vs exact |
|---|---:|---:|---:|---:|
| `flat` (exact inner product) | 0.000 s | **0.076 ms** | 0.109 ms | **1.0000** |
| `faiss` (`IndexHNSWFlat`, M=32, efSearch=64) | 0.242 s | 0.094 ms | 0.116 ms | 0.9985 |

At this corpus size the approximate index is **both 23% slower and less
accurate**. The HNSW graph traversal costs more than a 4 MB BLAS matmul, and it
still loses recall. The flat backend is therefore the default, and FAISS is kept
as a selectable backend so the decision rests on this table rather than on taste.

This ordering would invert somewhere around 10⁵–10⁶ vectors, where the linear
scan stops fitting in cache. That crossover was not measured here and is not
claimed.

### 2.4 Chunk-size and overlap sweep

52 answerable queries, dense retrieval only, `all-MiniLM-L6-v2` held constant:

| Chunk tokens / overlap | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit@5 |
|---|---:|---:|---:|---:|---:|
| 120 / 24 | 0.5481 | 0.7179 | 0.5009 | 0.5328 | 0.6538 |
| **220 / 40** | **0.5769** | 0.6987 | 0.5007 | 0.5322 | 0.6731 |
| 350 / 60 | 0.5609 | 0.7019 | 0.4992 | 0.5282 | 0.6154 |
| 220 / 0 | 0.5962 | 0.6795 | 0.4915 | 0.5215 | 0.6923 |
| 220 / 80 | 0.5513 | 0.6795 | 0.4893 | 0.5215 | 0.6154 |

**Honest reading:** 220 tokens beats both 120 and 350, but the overlap result is
genuinely mixed — zero overlap scores best on Recall@5 and Hit@5 while scoring
worst on Recall@10, and the spread across all five rows (0.55–0.60 Recall@5) is
within the noise band that the paired bootstrap shows for this sample size.
220/40 is retained because it is never the worst on any metric, not because it
was shown to be the best. A larger evaluation set would be needed to settle this.

## 3. Lexical index

Okapi BM25, implemented in `src/ragkb/bm25.py`:

```
score(D,Q) = Σ IDF(qᵢ) · f(qᵢ,D)·(k₁+1) / (f(qᵢ,D) + k₁·(1 − b + b·|D|/avgdl))
IDF(qᵢ)    = ln(1 + (N − n(qᵢ) + 0.5) / (n(qᵢ) + 0.5))
```

`k₁ = 1.2`, `b = 0.75`. The `1 +` inside the logarithm is the non-negative IDF
variant: without it a term occurring in more than half the collection gets a
negative IDF and a document is *penalised* for containing a query term. Check G5
asserts `min(idf) >= 0`.

### 3.1 Correctness

Pinned against the independent `rank_bm25` package in
`tests/test_bm25_reference.py` (10 tests). Because `rank_bm25` uses a different
IDF variant, the comparison is split so it proves something:

1. Collection statistics (N, `avgdl`, per-document lengths) must match exactly.
2. Document frequencies must match an independently computed count.
3. IDF must match an independently written closed form to 1e-12.
4. With our IDF injected into the reference, **scores must match to 1e-5** —
   this pins the TF and length-normalisation core.
5. Top-10 rankings must match exactly on 8 real queries.

Writing these tests surfaced two real defects: a float32 `avgdl` that lost
precision on the collection mean, and non-deterministic tie-breaking at the
top-k boundary (`argpartition` selects an arbitrary member of a tied group, so
the same query could return different results between runs). Both are fixed;
selection now widens the candidate set to everything tied at the cut-off and
orders by `(-score, index)`.

### 3.2 Analyzer, measured

| Configuration | Recall@5 | Recall@10 | MRR | Hit@5 |
|---|---:|---:|---:|---:|
| **Stemming + compound expansion** | **0.5513** | **0.6378** | **0.5089** | **0.6731** |
| No stemming | 0.5064 | 0.6218 | 0.4632 | 0.5962 |
| No compound expansion | 0.5513 | 0.6186 | 0.4846 | 0.6538 |

Both are earning their place. Removing stemming costs 8% of Recall@5; removing
compound expansion costs nothing at Recall@5 but 4.8% of MRR, because
`content-type` stops being reachable from the query `content type`.

The tokeniser keeps protocol-shaped tokens whole — `http/1.1`, `content-type`,
`x-forwarded-for`, `utf-8` — and *also* emits their parts, so an exact query
matches the undiluted compound while a spaced query still matches.

The stop list is deliberately tiny. Aggressive stop-wording is actively harmful
here: `MUST`, `SHOULD`, `MAY` and `NOT` are RFC requirement vocabulary and are
exactly what users search for.

### 3.3 Statistics

| | |
|---|---|
| Documents (chunks) | 2,779 |
| Vocabulary | 11,790 terms |
| Postings entries | ~184,000 |
| Average document length | 112.3 tokens |
| Build time | 0.79 s |

## 4. Metadata store

SQLite, three tables (`documents`, `chunks`, `index_meta`), WAL mode, foreign
keys on. Indexes on `doc_id`, `content_sha256`, `body_sha256`,
`(rfc_number, section_number)` and `ordinal`.

`ordinal` is the load-bearing column: it is compacted to a dense `0..n-1`
sequence on every ingest so that **row *i* of the vector matrix is the chunk with
ordinal *i***. Check G2 asserts this alignment directly, because a drift here
would silently return the wrong passage for every query while every component
looked healthy in isolation.

## 5. Index invariants (asserted by check G2)

1. `store.chunk_count() == len(vector_index.ids) == bm25.n_docs`
2. `vector_index.ids == [chunk_id for chunk in store ordered by ordinal]`
3. `sorted(bm25.doc_ids) == sorted(store chunk ids)`
4. Ordinals form a dense `0..n-1` sequence
5. Every chunk has a non-empty citation
6. All vectors are unit-normalised (atol 1e-3)
7. `results/indexing_report.json` exists and its `chunks_total` matches the store

## 6. Limitations

- Rebuilding the full vector matrix on each ingest is O(corpus), not O(change).
  Fine at 2,779 chunks (sub-second); it would need an incremental design with a
  tombstone/compaction scheme at millions.
- The BM25 index is a Python pickle — convenient and inspectable, but neither a
  stable serialisation format nor safe to load from an untrusted source.
- The flat index holds all vectors in RAM. At 384 dims that is ~1.5 KB per
  chunk, so a million chunks would be ~1.5 GB — the point at which the backend
  decision in §2.3 should be re-measured rather than re-assumed.
