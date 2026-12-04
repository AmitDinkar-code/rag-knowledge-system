# REPRODUCIBILITY

Every number in this repository should be reproducible by someone else on their
own machine. This document says exactly how, and is honest about which numbers
will differ and why.

## 0. What is and is not committed

The corpus and the index are **not** in the repository, by design. They are
fully determined by two committed files:

| Artefact | Size | Recreated by | Verified by |
|---|---:|---|---|
| `data/corpus/` (34 RFCs) | 2.9 MB | `scripts/fetch_corpus.py` | SHA-256 per document in `data/corpus_manifest.json` |
| `data/index/` | 12.17 MB | `scripts/build_index.py --rebuild` (~55 s) | `scripts/verify/check_index.py` |
| `data/index_variants/` | 84 MB | `scripts/evaluate_retrieval.py --suite dense` | rebuilt on demand |

Everything needed to *check* the results is committed: the evaluation set, the
per-query evaluation records, the aggregate tables, the significance tests, and
the claims registry. So a reader can audit every number without running a single
model, and can reproduce every number by running the two commands above first.

## 1. Reference environment

All quoted measurements were taken here:

| | |
|---|---|
| Machine | Apple M4, 10 cores, 16 GB unified memory |
| OS | macOS, Darwin 27.0.0, arm64 |
| Python | 3.13.9 (Anaconda distribution) |
| torch | 2.13.0, **MPS** backend |
| transformers | 5.16.1 |
| numpy | 2.3.5 |
| faiss-cpu | 1.15.0 (optional, benchmark only) |
| rank_bm25 | 0.2.2 (test only) |

This block is written into every results file under `"environment"`, so a result
can never be separated from the machine that produced it.

## 2. Models

All open-weights, all fetched from Hugging Face on first use. **There is no API
key anywhere in this system and no per-query cost.**

| Role | Model | Download | Notes |
|---|---|---:|---|
| Dense encoder (default) | `BAAI/bge-small-en-v1.5` | 133 MB | CLS pooling, query instruction prefix |
| Dense encoder (baseline) | `sentence-transformers/all-MiniLM-L6-v2` | 87 MB | Mean pooling |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 90 MB | Off by default |
| Generator | `Qwen/Qwen2.5-1.5B-Instruct` | ~2.9 GB | fp16 on MPS, greedy |

Total ≈ 3.2 GB. First run downloads them; later runs use the cache
(`HF_HOME`, default `~/.cache/huggingface`).

**Known gap:** model downloads are not pinned to a revision hash. If an upstream
repository is updated, results could drift. This is a real reproducibility
weakness and is listed in `SECURITY.md` §7 rather than hidden.

## 3. Full reproduction, in order

```bash
# 0. Dependencies (torch is picked for your platform automatically)
pip install torch
pip install -r requirements-dev.txt

# 1. Corpus — 34 RFCs, each verified against a recorded SHA-256      (~30 s)
python3 scripts/fetch_corpus.py
python3 scripts/verify/check_corpus.py                     # expects VERIFY_G1_PASS

# 2. Index — parse, chunk, embed, build both indexes         (~55 s on M4/MPS)
python3 scripts/build_index.py --rebuild
python3 scripts/verify/check_index.py                      # expects VERIFY_G2_PASS

# 3. Tests                                                             (~5 s)
python3 -m pytest tests/ -q                               # 86 tests

# 4. Evaluation-set validation                                         (~2 s)
python3 scripts/verify/check_evalset.py                    # expects VERIFY_G4_PASS

# 5. Retrieval evaluation, Phases 2–4                              (~15 min;
#    builds five index variants for the encoder and chunking sweeps)
python3 scripts/evaluate_retrieval.py --suite dense
python3 scripts/evaluate_retrieval.py --suite hybrid
python3 scripts/evaluate_retrieval.py --suite rerank
python3 scripts/evaluate_retrieval.py --suite final

# 6. Significance tests                                               (~10 s)
python3 scripts/compare_runs.py results/retrieval_dense_per_query.jsonl \
    --baseline dense_minilm_c220 --candidate dense_bge_c220 \
    --out results/compare_minilm_vs_bge.json
python3 scripts/compare_runs.py results/retrieval_hybrid_per_query.jsonl \
    --baseline bm25_only --candidate hybrid_weighted_0.5 \
    --out results/compare_bm25_vs_hybrid.json
python3 scripts/compare_runs.py results/retrieval_rerank_per_query.jsonl \
    --baseline rerank_off --candidate rerank_in30 \
    --out results/compare_rerank_minilm.json
python3 scripts/compare_runs.py results/retrieval_final_per_query.jsonl \
    --baseline final_weighted_0.5 --candidate final_weighted_0.5_rerank10 \
    --out results/compare_rerank_bge.json
python3 scripts/compare_runs.py results/retrieval_final_per_query.jsonl \
    --baseline final_dense_bge --candidate final_weighted_0.7 \
    --out results/compare_dense_vs_hybrid.json

# 7. Generation and grounding, Phase 5                             (~25 min —
#    65 queries through a 1.5B model at ~15 tok/s)
python3 scripts/evaluate_generation.py --tag main

# 8. Vector backend comparison                                        (~20 s)
python3 scripts/benchmark_vector_backends.py

# 8b. Figures (regenerated from the committed results files)           (~5 s)
python3 scripts/make_plots.py

# 9. Latency                                                          (~5 min)
python3 scripts/benchmark_latency.py --repeats 3

# 10. Concurrency (service must be running in another shell)          (~5 min)
uvicorn ragkb.api:app --port 8000
python3 scripts/load_test.py --sweep 1,2,4,8 --requests 120

# 11. Aggregate results and verify every CV claim
python3 scripts/build_results_tables.py
python3 scripts/verify/check_cv_claims.py                  # expects VERIFY_G12_PASS
```

Total ≈ 50–60 minutes on the reference machine, dominated by step 7.

## 4. Determinism

| Component | Deterministic? | Why |
|---|---|---|
| Parsing / chunking | Yes | Pure functions of the input bytes |
| Embeddings | Yes to float tolerance | Fixed weights, `torch.inference_mode`, no dropout |
| BM25 | Yes | Integer counts and a closed-form IDF |
| Top-k selection | **Yes, deliberately** | Ties broken by `(-score, index)`; see below |
| Fusion | Yes | Deterministic sort |
| Reranking | Yes | Greedy scoring, stable sort with original rank as tiebreak |
| Generation | Yes | `temperature = 0`, greedy decoding |
| Bootstrap tests | Yes | Seeded RNG (`seed = 20240911`) |

Check G14 (`scripts/verify/check_reproducibility.py`) asserts this rather than
assuming it: it builds the index twice into separate directories and requires
identical chunk hashes, identical ordering, and identical rankings from both.

**Tie-breaking was a real bug.** `np.argpartition` selects an arbitrary member of
a tied group at the k-th position, so two runs of the same query could legitimately
disagree on the last result. It was caught by the BM25-vs-`rank_bm25` ranking
comparison and fixed by widening the candidate set to everything tied at the
cut-off before ordering.

## 5. What will differ on your machine

| Number | Varies? | Why |
|---|---|---|
| Retrieval quality (Recall, MRR, nDCG) | **No** (to float tolerance) | Deterministic given the same models and corpus |
| Generation text | **No**, on the same model and dtype | Greedy decoding |
| **All latency figures** | **Yes, substantially** | MPS vs CUDA vs CPU differ by an order of magnitude |
| Index build time | Yes | Dominated by embedding throughput |
| Storage sizes | No | Fixed by chunk count and dimension |

Measured on this machine: the generator runs at **14.6 tok/s on MPS** versus
**3.3 tok/s on CPU** — 4.4× — which is why MPS is the default device and why the
CPU-only Docker image will be much slower than any latency figure quoted here.
That is stated in the `Dockerfile` itself.

## 6. Running without a GPU

Everything works on CPU; set `RAGKB_DEVICE`-equivalent config or run in Docker.
Expect index building to take several minutes and generation to take ~1 minute
per query. Retrieval-only mode (`{"generate": false}`) stays fast on CPU and is
the sensible way to explore the system without a GPU.

## 7. Configuration

Defaults live in `src/ragkb/config.py`, each annotated with the measurement that
chose it. Environment overrides:

| Variable | Effect |
|---|---|
| `RAGKB_EMBED_MODEL` | Dense encoder |
| `RAGKB_LLM_MODEL` | Generator |
| `RAGKB_CHUNK_TOKENS`, `RAGKB_CHUNK_OVERLAP` | Chunking (requires a rebuild) |
| `RAGKB_RERANK` | Enable the cross-encoder |
| `RAGKB_TOP_K` | Default retrieval depth |
| `RAGKB_LOG_LEVEL` | Log verbosity |
| `RAGKB_SKIP_WARMUP` | Skip model warmup (tests only) |

## 8. Known reproducibility risks

1. **Unpinned model revisions** (§2). The most likely source of future drift.
2. **Unpinned `transformers` minor version.** The generation API surface has
   changed across major versions; `requirements.txt` pins `>=4.44,<6`.
3. **The corpus is fetched live.** If the RFC Editor changes a file, the
   SHA-256 check in `scripts/verify/check_corpus.py` **fails loudly** rather than
   silently changing the results — which is the intended behaviour.
4. **Evaluation set size.** Reproducing the *ranking* of configurations is
   reliable; reproducing a 1–2 point gap is not, because that gap is inside the
   noise band the bootstrap reports.
