#!/usr/bin/env python3
"""In-process latency benchmark for each pipeline stage (Phase 4/6).

Measures the cost of each stage separately so the latency budget can be
attributed rather than guessed. Every model is warmed first: a cold first call
costs tens of seconds of model loading and would otherwise dominate every figure.

  python3 scripts/benchmark_latency.py --repeats 5
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.config import Config, resolve_device      # noqa: E402
from ragkb.evalset import load_eval_queries          # noqa: E402
from ragkb.metrics import percentiles                # noqa: E402
from ragkb.pipeline import RAGPipeline               # noqa: E402
from ragkb.retrieval import RetrievalTiming          # noqa: E402


def environment() -> dict:
    import torch
    return {"python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "processor": platform.processor(), "torch": torch.__version__,
            "device": resolve_device("auto"),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}


def memory_mb() -> float:
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports kilobytes.
        return rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024
    except Exception:
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = Config.from_env()
    queries = [q.query for q in load_eval_queries(ROOT / "eval" / "eval_queries.jsonl")]
    if a.limit:
        queries = queries[: a.limit]

    print("loading and warming models ...", flush=True)
    t0 = time.perf_counter()
    pipe = RAGPipeline(cfg)
    pipe.retriever.warmup()
    load_retrieval_s = time.perf_counter() - t0
    mem_after_retrieval = memory_mb()

    t1 = time.perf_counter()
    pipe.generator.warmup()
    load_generator_s = time.perf_counter() - t1
    mem_after_generator = memory_mb()
    print(f"retrieval stack warm in {load_retrieval_s:.1f}s, "
          f"generator warm in {load_generator_s:.1f}s\n", flush=True)

    # Reranker is off by default but is benchmarked so its cost is on record.
    from ragkb.rerank import CrossEncoderReranker
    reranker = CrossEncoderReranker(cfg.rerank)
    t2 = time.perf_counter()
    reranker.load()
    reranker.score_pairs("warm", ["warm passage"])
    load_reranker_s = time.perf_counter() - t2

    scenarios: dict[str, dict] = {}

    def record(name: str, samples: dict[str, list[float]]) -> None:
        scenarios[name] = {k: percentiles(v) for k, v in samples.items() if v}

    # --- retrieval only, per method -------------------------------------
    for method in ("bm25", "dense", "hybrid"):
        samples: dict[str, list[float]] = {"total": [], "embed": [], "search": [],
                                           "fuse": [], "hydrate": []}
        for _ in range(a.repeats):
            for q in queries:
                t = RetrievalTiming()
                s = time.perf_counter()
                pipe.retriever.retrieve(q, method=method, top_k=10, rerank=False,
                                        timing=t)
                samples["total"].append((time.perf_counter() - s) * 1000)
                samples["embed"].append(t.embed_ms)
                samples["search"].append(t.dense_ms + t.bm25_ms)
                samples["fuse"].append(t.fuse_ms)
                samples["hydrate"].append(t.hydrate_ms)
        record(f"retrieval_{method}", samples)
        print(f"retrieval/{method:6s} p50={scenarios[f'retrieval_{method}']['total']['p50']:7.2f}ms "
              f"p95={scenarios[f'retrieval_{method}']['total']['p95']:7.2f}ms", flush=True)

    # --- retrieval + reranking -------------------------------------------
    for depth in (10, 30):
        # input_top_k governs how many pairs the cross-encoder scores, so it must
        # be set before the timed loop, not after it.
        cfg.rerank.input_top_k = depth
        pipe.retriever._reranker = reranker
        reranker.cfg.input_top_k = depth
        samples = {"total": [], "rerank": []}
        for _ in range(a.repeats):
            for q in queries:
                t = RetrievalTiming()
                s = time.perf_counter()
                pipe.retriever.retrieve(q, method="hybrid", top_k=5, rerank=True,
                                        candidate_depth=max(depth, 50),
                                        rerank_top_n=5, timing=t)
                samples["total"].append((time.perf_counter() - s) * 1000)
                samples["rerank"].append(t.rerank_ms)
        record(f"retrieval_hybrid_rerank{depth}", samples)
        print(f"rerank@{depth:<3d}      p50={scenarios[f'retrieval_hybrid_rerank{depth}']['total']['p50']:7.2f}ms "
              f"p95={scenarios[f'retrieval_hybrid_rerank{depth}']['total']['p95']:7.2f}ms", flush=True)

    # --- end to end, with generation --------------------------------------
    samples = {"total": [], "retrieval": [], "generation": []}
    e2e_queries = queries[: min(len(queries), 20)]
    for q in e2e_queries:
        r = pipe.answer(q, method="hybrid", top_k=5, rerank=False)
        samples["total"].append(r.timing["total_ms"])
        samples["generation"].append(r.timing["generation_ms"])
        samples["retrieval"].append(r.timing["total_ms"] - r.timing["generation_ms"])
    record("end_to_end_with_generation", samples)
    e = scenarios["end_to_end_with_generation"]
    print(f"end-to-end     p50={e['total']['p50']:7.1f}ms p95={e['total']['p95']:7.1f}ms "
          f"(n={len(e2e_queries)})", flush=True)

    report = {
        "environment": environment(),
        "config": {"embedding": cfg.embedding.model_name,
                   "reranker": cfg.rerank.model_name,
                   "generator": cfg.generation.model_name,
                   "fusion": cfg.hybrid.method,
                   "rerank_default_enabled": cfg.rerank.enabled},
        "n_queries": len(queries), "repeats": a.repeats,
        "model_load_seconds": {"retrieval_stack": round(load_retrieval_s, 2),
                               "generator": round(load_generator_s, 2),
                               "reranker": round(load_reranker_s, 2)},
        "peak_rss_mb": {"after_retrieval": round(mem_after_retrieval, 1),
                        "after_generator": round(mem_after_generator, 1),
                        "final": round(memory_mb(), 1)},
        "scenarios": scenarios,
    }
    out = pathlib.Path(a.out) if a.out else ROOT / "results" / "latency_report.json"
    out.write_text(json.dumps(report, indent=2))

    csv_path = ROOT / "LATENCY_RESULTS.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "stage", "n_samples", "mean_ms", "p50_ms",
                    "p95_ms", "p99_ms", "min_ms", "max_ms"])
        for name, stages in scenarios.items():
            for stage, p in stages.items():
                w.writerow([name, stage, len(queries) * a.repeats,
                            round(p["mean"], 3), round(p["p50"], 3),
                            round(p["p95"], 3), round(p["p99"], 3),
                            round(p["min"], 3), round(p["max"], 3)])
    print(f"\nwrote {out}\nwrote {csv_path}")
    print("LATENCY_BENCH_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
