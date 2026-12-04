#!/usr/bin/env python3
"""Measure the exact (flat) vs approximate (FAISS HNSW) vector backends.

The architecture claims a flat index is the right choice at this corpus size.
That claim is only worth making if it was measured, so this benchmark reports
both search latency and the recall the approximate index gives up relative to
exact search.

Implementation note: FAISS and PyTorch each bundle their own OpenMP runtime, and
loading both into one process segfaults on macOS (observed: SIGSEGV, exit 139).
The benchmark therefore runs in two phases -- query vectors are encoded with
torch and cached to disk, then the backend comparison runs in a torch-free
process. Run this script twice, or use --phase to drive it explicitly; the
default does both by re-executing itself.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.config import Config              # noqa: E402
from ragkb.evalset import load_eval_queries  # noqa: E402
from ragkb.metrics import percentiles        # noqa: E402
from ragkb.vectorindex import VectorIndex    # noqa: E402


QV_CACHE = ROOT / "results" / "_benchmark_query_vectors.npy"


def encode_phase() -> int:
    """Phase 1: encode the evaluation queries with torch and cache them."""
    from ragkb.embeddings import DenseEncoder
    cfg = Config.from_env()
    enc = DenseEncoder(cfg.embedding).load()
    queries = [q.query for q in load_eval_queries(ROOT / "eval" / "eval_queries.jsonl")]
    QV_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.save(QV_CACHE, enc.encode_queries(queries))
    print(f"encoded {len(queries)} query vectors -> {QV_CACHE.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--phase", choices=["encode", "benchmark", "both"], default="both")
    a = ap.parse_args()

    if a.phase == "encode":
        return encode_phase()
    if a.phase == "both":
        import subprocess
        for phase in ("encode", "benchmark"):
            r = subprocess.run([sys.executable, __file__, "--phase", phase,
                                "--top-k", str(a.top_k), "--repeats", str(a.repeats)],
                               cwd=ROOT)
            if r.returncode != 0:
                return r.returncode
        return 0

    # --- benchmark phase: no torch import in this process ------------------
    cfg = Config.from_env()
    base = VectorIndex.load(cfg.paths.index_dir)
    vectors, ids = base.vectors, base.ids
    print(f"index: {len(ids)} vectors x {base.dim} dims "
          f"({vectors.nbytes / 1e6:.2f} MB)")
    if not QV_CACHE.exists():
        print("FAIL: query vectors not cached; run with --phase encode first")
        return 1
    qv = np.load(QV_CACHE)
    queries = [q.query for q in load_eval_queries(ROOT / "eval" / "eval_queries.jsonl")]

    results: dict[str, dict] = {}
    truth: list[list[str]] = []

    for backend in ("flat", "faiss"):
        try:
            ix = VectorIndex(base.dim, backend).add(ids, vectors)
            t_build = time.perf_counter()
            ix.build()
            build_s = time.perf_counter() - t_build
            ix.search(qv[0], a.top_k)                      # warm
        except ImportError:
            print(f"{backend}: not installed, skipped")
            continue

        lat: list[float] = []
        out: list[list[str]] = []
        for _ in range(a.repeats):
            per_run = []
            for v in qv:
                t = time.perf_counter()
                hits = ix.search(v, a.top_k)
                lat.append((time.perf_counter() - t) * 1000)
                per_run.append([h for h, _ in hits])
            out = per_run
        if backend == "flat":
            truth = out
            recall = 1.0
        else:
            recall = float(np.mean([
                len(set(o) & set(t)) / max(1, len(t)) for o, t in zip(out, truth)]))
        p = percentiles(lat)
        results[backend] = {
            "build_seconds": round(build_s, 4),
            "latency_ms": {k: round(v, 4) for k, v in p.items()},
            "recall_vs_exact": round(recall, 4),
            "index_bytes": int(vectors.nbytes),
        }
        print(f"{backend:6s} build={build_s:6.3f}s  p50={p['p50']:.4f}ms  "
              f"p95={p['p95']:.4f}ms  recall_vs_exact={recall:.4f}")

    out_p = ROOT / "results" / "vector_backend_benchmark.json"
    out_p.write_text(json.dumps({
        "n_vectors": len(ids), "dim": base.dim, "top_k": a.top_k,
        "n_queries": len(queries), "repeats": a.repeats,
        "backends": results}, indent=2))
    print(f"\nwrote {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
