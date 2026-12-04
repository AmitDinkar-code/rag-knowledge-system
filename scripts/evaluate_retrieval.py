#!/usr/bin/env python3
"""Retrieval evaluation harness (Phases 2-4).

Runs a named suite of retrieval configurations over the fixed evaluation set and
writes both raw per-query records and aggregate metrics. Nothing here selects a
configuration; it only measures them.

  python3 scripts/evaluate_retrieval.py --suite dense      # Phase 2
  python3 scripts/evaluate_retrieval.py --suite hybrid     # Phase 3
  python3 scripts/evaluate_retrieval.py --suite rerank     # Phase 4
  python3 scripts/evaluate_retrieval.py --suite all
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.config import Config, resolve_device        # noqa: E402
from ragkb.evalset import load_eval_queries            # noqa: E402
from ragkb.metrics import aggregate, evaluate_ranking, percentiles  # noqa: E402
from ragkb.retrieval import Retriever, RetrievalTiming  # noqa: E402

KS = (1, 3, 5, 10)
DEFAULT_EMBED = "sentence-transformers/all-MiniLM-L6-v2"
VARIANT_ROOT = ROOT / "data" / "index_variants"


@dataclasses.dataclass
class RunConfig:
    name: str
    phase: str
    method: str = "hybrid"               # dense | bm25 | hybrid
    embed_model: str = DEFAULT_EMBED
    chunk_tokens: int = 220
    chunk_overlap: int = 40
    fusion: str = "rrf"                  # rrf | weighted
    rrf_k: int = 60
    dense_weight: float = 0.5
    rerank: bool = False
    rerank_input_k: int = 30
    rerank_output_n: int = 5
    candidate_depth: int = 50
    top_k: int = 10
    stemming: bool = True
    expand_compounds: bool = True

    @property
    def index_key(self) -> str:
        """Configurations sharing this key can share one built index."""
        raw = f"{self.embed_model}|{self.chunk_tokens}|{self.chunk_overlap}|" \
              f"{self.stemming}|{self.expand_compounds}"
        return hashlib.sha1(raw.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def environment() -> dict:
    import torch
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip() or "n/a"
    except Exception:
        rev = "n/a"
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "torch": torch.__version__,
        "device": resolve_device("auto"),
        "git_revision": rev,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def ensure_index(rc: RunConfig, verbose: bool = True) -> pathlib.Path:
    """Build the index this configuration needs, unless it already exists."""
    is_default = (rc.embed_model == DEFAULT_EMBED and rc.chunk_tokens == 220
                  and rc.chunk_overlap == 40 and rc.stemming and rc.expand_compounds)
    if is_default:
        d = ROOT / "data" / "index"
        if (d / "vector_meta.json").exists():
            return d
        target = d
    else:
        target = VARIANT_ROOT / rc.index_key
        if (target / "vector_meta.json").exists():
            return target
    if verbose:
        print(f"    building index {target.name} "
              f"(model={rc.embed_model.split('/')[-1]}, "
              f"chunk={rc.chunk_tokens}/{rc.chunk_overlap}) ...", flush=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "build_index.py"),
           "--index-dir", str(target), "--embed-model", rc.embed_model,
           "--chunk-tokens", str(rc.chunk_tokens),
           "--chunk-overlap", str(rc.chunk_overlap), "--rebuild",
           "--report", str(target / "indexing_report.json")]
    if not rc.stemming:
        cmd.append("--no-stemming")
    if not rc.expand_compounds:
        cmd.append("--no-compound-expansion")
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"index build failed for {rc.name}:\n{proc.stdout}\n{proc.stderr}")
    return target


def build_config(rc: RunConfig, index_dir: pathlib.Path) -> Config:
    cfg = Config()
    cfg.paths.index_dir = index_dir
    cfg.paths.db_path = index_dir / "metadata.sqlite3"
    cfg.embedding.model_name = rc.embed_model
    cfg.chunk.target_tokens = rc.chunk_tokens
    cfg.chunk.overlap_tokens = rc.chunk_overlap
    cfg.hybrid.method = rc.fusion
    cfg.hybrid.rrf_k = rc.rrf_k
    cfg.hybrid.dense_weight = rc.dense_weight
    cfg.hybrid.candidate_depth = rc.candidate_depth
    cfg.rerank.enabled = rc.rerank
    cfg.rerank.input_top_k = rc.rerank_input_k
    cfg.rerank.output_top_n = rc.rerank_output_n
    cfg.bm25.use_stemming = rc.stemming
    cfg.bm25.expand_compounds = rc.expand_compounds
    cfg.top_k = rc.top_k
    return cfg


_RETRIEVER_CACHE: dict[tuple, Retriever] = {}


def get_retriever(rc: RunConfig, index_dir: pathlib.Path) -> Retriever:
    key = (str(index_dir), rc.fusion, rc.rrf_k, rc.dense_weight, rc.rerank,
           rc.rerank_input_k, rc.candidate_depth, rc.top_k)
    if key not in _RETRIEVER_CACHE:
        cfg = build_config(rc, index_dir)
        r = Retriever(cfg)
        r.warmup()
        _RETRIEVER_CACHE[key] = r
    return _RETRIEVER_CACHE[key]


def run_one(rc: RunConfig, queries, repeats: int = 1, verbose: bool = True) -> dict:
    index_dir = ensure_index(rc, verbose)
    r = get_retriever(rc, index_dir)
    answerable = [q for q in queries if q.is_answerable]

    per_query: list[dict] = []
    metric_rows: list[dict] = []
    latencies: list[float] = []
    comp = {"embed_ms": [], "dense_ms": [], "bm25_ms": [], "fuse_ms": [],
            "rerank_ms": [], "hydrate_ms": []}

    for q in answerable:
        timing = RetrievalTiming()
        t0 = time.perf_counter()
        hits = r.retrieve(q.query, method=rc.method, top_k=rc.top_k,
                          rerank=rc.rerank, candidate_depth=rc.candidate_depth,
                          rerank_top_n=rc.rerank_output_n, timing=timing)
        elapsed = (time.perf_counter() - t0) * 1000
        for _ in range(repeats - 1):                    # extra timed repeats only
            t1 = time.perf_counter()
            r.retrieve(q.query, method=rc.method, top_k=rc.top_k, rerank=rc.rerank,
                       candidate_depth=rc.candidate_depth,
                       rerank_top_n=rc.rerank_output_n)
            latencies.append((time.perf_counter() - t1) * 1000)
        latencies.append(elapsed)
        for k in comp:
            comp[k].append(getattr(timing, k))

        retrieved = [(h.doc_id, h.section_number) for h in hits]
        m = evaluate_ranking(retrieved, q.evidence_keys, ks=KS)
        metric_rows.append(m)
        per_query.append({
            "run": rc.name, "qid": q.qid, "category": q.category, "query": q.query,
            "gold": sorted(f"{d} §{s}" for d, s in q.evidence_keys),
            "retrieved": [{"rank": h.rank, "citation": h.citation, "score": round(h.score, 6),
                           "dense_rank": h.dense_rank, "bm25_rank": h.bm25_rank,
                           "rerank_score": (round(h.rerank_score, 4)
                                            if h.rerank_score is not None else None),
                           "relevant": (h.doc_id, h.section_number) in q.evidence_keys}
                          for h in hits],
            "metrics": {k: (None if v != v else round(v, 6)) for k, v in m.items()},
            "latency_ms": round(elapsed, 3),
            "timing": timing.to_dict(),
        })

    agg = aggregate(metric_rows)
    by_cat: dict[str, dict] = {}
    for cat in sorted({q.category for q in answerable}):
        rows = [metric_rows[i] for i, q in enumerate(answerable) if q.category == cat]
        by_cat[cat] = aggregate(rows)

    return {
        "config": rc.to_dict(),
        "index_dir": str(index_dir),
        "aggregate": agg,
        "by_category": by_cat,
        "latency_ms": percentiles(latencies),
        "component_latency_ms": {k: percentiles(v) for k, v in comp.items()},
        "per_query": per_query,
    }


# --------------------------------------------------------------------------
def suite_dense() -> list[RunConfig]:
    """Phase 2: dense-only baseline, sweeping encoder, chunking and top-k."""
    out = [
        RunConfig("dense_minilm_c220", "2", method="dense"),
        RunConfig("dense_bge_c220", "2", method="dense",
                  embed_model="BAAI/bge-small-en-v1.5"),
        RunConfig("dense_minilm_c120", "2", method="dense",
                  chunk_tokens=120, chunk_overlap=24),
        RunConfig("dense_minilm_c350", "2", method="dense",
                  chunk_tokens=350, chunk_overlap=60),
        RunConfig("dense_minilm_c220_ov0", "2", method="dense", chunk_overlap=0),
        RunConfig("dense_minilm_c220_ov80", "2", method="dense", chunk_overlap=80),
    ]
    return out


def suite_hybrid() -> list[RunConfig]:
    """Phase 3: lexical, dense and fusion compared on one index."""
    out = [
        RunConfig("bm25_only", "3", method="bm25"),
        RunConfig("dense_only", "3", method="dense"),
        RunConfig("hybrid_rrf_k60", "3", method="hybrid", fusion="rrf", rrf_k=60),
        RunConfig("hybrid_rrf_k10", "3", method="hybrid", fusion="rrf", rrf_k=10),
        RunConfig("hybrid_rrf_k20", "3", method="hybrid", fusion="rrf", rrf_k=20),
        RunConfig("hybrid_weighted_0.3", "3", method="hybrid",
                  fusion="weighted", dense_weight=0.3),
        RunConfig("hybrid_weighted_0.5", "3", method="hybrid",
                  fusion="weighted", dense_weight=0.5),
        RunConfig("hybrid_weighted_0.7", "3", method="hybrid",
                  fusion="weighted", dense_weight=0.7),
        RunConfig("bm25_nostem", "3", method="bm25", stemming=False),
        RunConfig("bm25_nocompound", "3", method="bm25", expand_compounds=False),
    ]
    return out


def suite_rerank() -> list[RunConfig]:
    """Phase 4: cross-encoder reranking at several candidate depths."""
    out = [RunConfig("rerank_off", "4", method="hybrid", rerank=False)]
    for k in (10, 20, 30, 50):
        out.append(RunConfig(f"rerank_in{k}", "4", method="hybrid", rerank=True,
                             rerank_input_k=k, candidate_depth=max(k, 50)))
    out.append(RunConfig("rerank_in30_dense", "4", method="dense", rerank=True,
                         rerank_input_k=30))
    out.append(RunConfig("rerank_in30_bm25", "4", method="bm25", rerank=True,
                         rerank_input_k=30))
    return out


def suite_final() -> list[RunConfig]:
    """Final configuration selection on the encoder chosen in Phase 2.

    Phase 2 measured BGE-small as clearly the stronger encoder, so the fusion and
    reranking decisions are re-made on top of it rather than inherited from the
    weaker MiniLM sweep. Re-running matters: the best fusion for a weak dense
    retriever is not necessarily the best fusion for a strong one.
    """
    B = "BAAI/bge-small-en-v1.5"
    out = [
        RunConfig("final_bm25", "5", method="bm25", embed_model=B),
        RunConfig("final_dense_bge", "5", method="dense", embed_model=B),
        RunConfig("final_rrf_k10", "5", method="hybrid", embed_model=B,
                  fusion="rrf", rrf_k=10),
        RunConfig("final_rrf_k60", "5", method="hybrid", embed_model=B,
                  fusion="rrf", rrf_k=60),
        RunConfig("final_weighted_0.3", "5", method="hybrid", embed_model=B,
                  fusion="weighted", dense_weight=0.3),
        RunConfig("final_weighted_0.5", "5", method="hybrid", embed_model=B,
                  fusion="weighted", dense_weight=0.5),
        RunConfig("final_weighted_0.7", "5", method="hybrid", embed_model=B,
                  fusion="weighted", dense_weight=0.7),
    ]
    # Reranking applied on top of the strongest fusion candidates.
    for depth in (10, 20, 30, 50):
        out.append(RunConfig(f"final_weighted_0.5_rerank{depth}", "5", method="hybrid",
                             embed_model=B, fusion="weighted", dense_weight=0.5,
                             rerank=True, rerank_input_k=depth,
                             candidate_depth=max(depth, 50)))
    out.append(RunConfig("final_dense_rerank30", "5", method="dense", embed_model=B,
                         rerank=True, rerank_input_k=30))
    out.append(RunConfig("final_bm25_rerank30", "5", method="bm25", embed_model=B,
                         rerank=True, rerank_input_k=30))
    return out


SUITES = {"dense": suite_dense, "hybrid": suite_hybrid, "rerank": suite_rerank,
          "final": suite_final}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=[*SUITES, "all"])
    ap.add_argument("--repeats", type=int, default=1,
                    help="extra timed repeats per query for latency stability")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    queries = load_eval_queries(ROOT / "eval" / "eval_queries.jsonl")
    names = list(SUITES) if a.suite == "all" else [a.suite]
    configs = [rc for n in names for rc in SUITES[n]()]

    env = environment()
    print(f"environment: {env['platform']} python={env['python']} "
          f"torch={env['torch']} device={env['device']}")
    print(f"evaluating {len(configs)} configuration(s) over "
          f"{sum(1 for q in queries if q.is_answerable)} answerable queries\n")

    runs = []
    for i, rc in enumerate(configs, start=1):
        print(f"[{i}/{len(configs)}] {rc.name} (phase {rc.phase})", flush=True)
        t0 = time.perf_counter()
        res = run_one(rc, queries, repeats=a.repeats)
        res["wall_seconds"] = round(time.perf_counter() - t0, 2)
        runs.append(res)
        agg = res["aggregate"]
        print(f"      recall@5={agg.get('recall@5', 0):.4f} "
              f"recall@10={agg.get('recall@10', 0):.4f} "
              f"mrr={agg.get('mrr', 0):.4f} "
              f"ndcg@10={agg.get('ndcg@10', 0):.4f} "
              f"hit@5={agg.get('hit@5', 0):.4f} "
              f"p50={res['latency_ms']['p50']:.1f}ms "
              f"p95={res['latency_ms']['p95']:.1f}ms  ({res['wall_seconds']}s)",
              flush=True)

    outdir = pathlib.Path(a.out) if a.out else ROOT / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    tag = a.suite

    (outdir / f"retrieval_{tag}_raw.json").write_text(json.dumps(
        {"environment": env, "runs": runs}, indent=2))

    per_query_path = outdir / f"retrieval_{tag}_per_query.jsonl"
    with open(per_query_path, "w") as f:
        for r in runs:
            for row in r["per_query"]:
                f.write(json.dumps(row) + "\n")

    csv_path = outdir / f"retrieval_{tag}_summary.csv"
    fields = ["run", "phase", "method", "embed_model", "chunk_tokens", "chunk_overlap",
              "fusion", "rrf_k", "dense_weight", "rerank", "rerank_input_k", "top_k",
              "n_queries", "recall@1", "recall@3", "recall@5", "recall@10",
              "precision@5", "precision@10", "hit@1", "hit@3", "hit@5", "hit@10",
              "mrr", "ndcg@5", "ndcg@10",
              "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "latency_mean_ms",
              "rerank_p50_ms", "wall_seconds"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            c, agg, lat = r["config"], r["aggregate"], r["latency_ms"]
            row = {"run": c["name"], "phase": c["phase"], "method": c["method"],
                   "embed_model": c["embed_model"], "chunk_tokens": c["chunk_tokens"],
                   "chunk_overlap": c["chunk_overlap"], "fusion": c["fusion"],
                   "rrf_k": c["rrf_k"], "dense_weight": c["dense_weight"],
                   "rerank": c["rerank"], "rerank_input_k": c["rerank_input_k"],
                   "top_k": c["top_k"], "n_queries": agg.get("n_queries", 0),
                   "latency_p50_ms": round(lat["p50"], 3),
                   "latency_p95_ms": round(lat["p95"], 3),
                   "latency_p99_ms": round(lat["p99"], 3),
                   "latency_mean_ms": round(lat["mean"], 3),
                   "rerank_p50_ms": round(r["component_latency_ms"]["rerank_ms"]["p50"], 3),
                   "wall_seconds": r["wall_seconds"]}
            for m in ["recall@1", "recall@3", "recall@5", "recall@10", "precision@5",
                      "precision@10", "hit@1", "hit@3", "hit@5", "hit@10", "mrr",
                      "ndcg@5", "ndcg@10"]:
                row[m] = round(agg.get(m, float("nan")), 6)
            w.writerow(row)

    print(f"\nwrote {csv_path}")
    print(f"wrote {per_query_path}")
    print(f"wrote {outdir / f'retrieval_{tag}_raw.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
