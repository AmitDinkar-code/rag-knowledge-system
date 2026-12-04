#!/usr/bin/env python3
"""Paired bootstrap comparison between two evaluation runs.

With 52 scored queries, a one- or two-point gap between configurations is well
inside sampling noise. Reporting such a gap as an improvement would be exactly
the kind of unsupported claim this project is meant to avoid, so differences are
tested rather than eyeballed.

Method: paired bootstrap over queries. Both runs answered the *same* queries, so
resampling query indices with replacement and recomputing the difference of the
macro-averages preserves the pairing and gives a distribution of the difference.
The 95% interval is the 2.5th to 97.5th percentile of that distribution. If it
contains zero, the difference is not distinguishable from noise at this sample
size. A two-sided bootstrap p-value is also reported.

This is a statement about *this evaluation set's* sampling variability. It is not
a claim about a wider population of questions.

  python3 scripts/compare_runs.py results/retrieval_final_per_query.jsonl \
      --baseline final_dense_bge --candidate final_weighted_0.7
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
METRICS = ["recall@5", "recall@10", "mrr", "ndcg@10", "hit@5", "precision@5"]


def load(path: pathlib.Path) -> dict[str, dict[str, dict]]:
    runs: dict[str, dict[str, dict]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        runs.setdefault(row["run"], {})[row["qid"]] = row
    return runs


def bootstrap(base: np.ndarray, cand: np.ndarray, n: int = 20000,
              seed: int = 20240911) -> dict:
    rng = np.random.default_rng(seed)
    k = len(base)
    idx = rng.integers(0, k, size=(n, k))
    diffs = cand[idx].mean(axis=1) - base[idx].mean(axis=1)
    observed = float(cand.mean() - base.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value: how often the resampled difference lands on
    # the opposite side of zero from the observed one.
    if observed >= 0:
        p = 2 * float((diffs <= 0).mean())
    else:
        p = 2 * float((diffs >= 0).mean())
    return {"baseline_mean": float(base.mean()), "candidate_mean": float(cand.mean()),
            "difference": observed, "ci95_low": float(lo), "ci95_high": float(hi),
            "p_value": min(1.0, p),
            "significant": bool(lo > 0 or hi < 0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("per_query", help="a retrieval_*_per_query.jsonl file")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--iterations", type=int, default=20000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    runs = load(pathlib.Path(a.per_query))
    for name in (a.baseline, a.candidate):
        if name not in runs:
            print(f"FAIL: run {name!r} not found. Available: {sorted(runs)}")
            return 1

    base_rows, cand_rows = runs[a.baseline], runs[a.candidate]
    qids = sorted(set(base_rows) & set(cand_rows))
    if len(qids) < 20:
        print(f"FAIL: only {len(qids)} paired queries; refusing to bootstrap")
        return 1

    print(f"paired queries: {len(qids)}")
    print(f"baseline : {a.baseline}")
    print(f"candidate: {a.candidate}")
    print(f"bootstrap iterations: {a.iterations}\n")
    header = (f"{'metric':12s} {'baseline':>9s} {'candidate':>10s} {'diff':>9s} "
              f"{'rel':>8s} {'95% CI':>20s} {'p':>7s}  verdict")
    print(header)
    print("-" * len(header))

    out = {"baseline": a.baseline, "candidate": a.candidate,
           "n_queries": len(qids), "iterations": a.iterations, "metrics": {}}
    for m in METRICS:
        b = np.array([base_rows[q]["metrics"].get(m) for q in qids], dtype=float)
        c = np.array([cand_rows[q]["metrics"].get(m) for q in qids], dtype=float)
        mask = ~(np.isnan(b) | np.isnan(c))
        b, c = b[mask], c[mask]
        if len(b) == 0:
            continue
        r = bootstrap(b, c, a.iterations)
        out["metrics"][m] = r
        rel = (r["difference"] / r["baseline_mean"] * 100
               if r["baseline_mean"] else float("nan"))
        verdict = "SIGNIFICANT" if r["significant"] else "not distinguishable"
        print(f"{m:12s} {r['baseline_mean']:9.4f} {r['candidate_mean']:10.4f} "
              f"{r['difference']:+9.4f} {rel:+7.1f}% "
              f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] {r['p_value']:7.4f}  {verdict}")

    n_sig = sum(1 for r in out["metrics"].values() if r["significant"])
    print(f"\n{n_sig} of {len(out['metrics'])} metrics show a difference "
          f"distinguishable from noise at 95%.")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=2))
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
