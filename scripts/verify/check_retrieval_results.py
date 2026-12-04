#!/usr/bin/env python3
"""G6: retrieval evaluation has actually been run and the results are complete.

This gate verifies that measurements exist for the dense, lexical, hybrid and
final suites, that each run covers the whole answerable evaluation set, and that
the aggregate metrics in the summary CSV are recomputable from the raw per-query
records. The last point matters: a summary table that cannot be regenerated from
raw data is not evidence.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.evalset import load_eval_queries   # noqa: E402
from ragkb.metrics import aggregate           # noqa: E402

REQUIRED_SUITES = ["dense", "hybrid", "rerank", "final"]
REQUIRED_RUNS = {
    "dense": {"dense_minilm_c220", "dense_bge_c220"},
    "hybrid": {"bm25_only", "dense_only", "hybrid_rrf_k60", "hybrid_weighted_0.5"},
    "rerank": {"rerank_off", "rerank_in30"},
    "final": {"final_bm25", "final_dense_bge", "final_weighted_0.5"},
}
CHECKED = ["recall@5", "recall@10", "mrr", "ndcg@10", "hit@5"]


def main() -> int:
    problems: list[str] = []
    n_answerable = sum(1 for q in load_eval_queries(
        ROOT / "eval" / "eval_queries.jsonl") if q.is_answerable)

    total_runs = 0
    for suite in REQUIRED_SUITES:
        raw_p = ROOT / "results" / f"retrieval_{suite}_raw.json"
        csv_p = ROOT / "results" / f"retrieval_{suite}_summary.csv"
        pq_p = ROOT / "results" / f"retrieval_{suite}_per_query.jsonl"
        for p in (raw_p, csv_p, pq_p):
            if not p.exists():
                problems.append(f"missing {p.relative_to(ROOT)}")
        if problems and not raw_p.exists():
            continue

        raw = json.loads(raw_p.read_text())
        if "environment" not in raw:
            problems.append(f"{suite}: no environment block recorded")
        runs = {r["config"]["name"]: r for r in raw["runs"]}
        total_runs += len(runs)
        missing = REQUIRED_RUNS[suite] - set(runs)
        if missing:
            problems.append(f"{suite}: missing required run(s) {sorted(missing)}")

        # Per-query records must exist for every run and cover the whole set.
        by_run: dict[str, list[dict]] = {}
        for line in pq_p.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                by_run.setdefault(row["run"], []).append(row)

        for name, run in runs.items():
            rows = by_run.get(name, [])
            if len(rows) != n_answerable:
                problems.append(f"{suite}/{name}: {len(rows)} per-query records, "
                                f"expected {n_answerable}")
                continue
            # Recompute the aggregate from raw records and compare.
            recomputed = aggregate([
                {k: (float("nan") if v is None else v)
                 for k, v in r["metrics"].items()} for r in rows])
            for m in CHECKED:
                a, b = run["aggregate"].get(m), recomputed.get(m)
                if a is None or b is None:
                    problems.append(f"{suite}/{name}: metric {m} missing")
                elif not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9):
                    problems.append(f"{suite}/{name}: {m} reported {a} but raw "
                                    f"records give {b}")
            if not run.get("latency_ms"):
                problems.append(f"{suite}/{name}: no latency recorded")
            # Each run must have actually retrieved something.
            if all(not r["retrieved"] for r in rows):
                problems.append(f"{suite}/{name}: every query returned zero results")

        with open(csv_p) as f:
            csv_rows = list(csv.DictReader(f))
        if len(csv_rows) != len(runs):
            problems.append(f"{suite}: CSV has {len(csv_rows)} rows for {len(runs)} runs")

    print(f"suites={len(REQUIRED_SUITES)} runs={total_runs} "
          f"answerable_queries={n_answerable}")
    if problems:
        print(f"FAIL: {len(problems)} problem(s):")
        for p in problems[:25]:
            print(f"  - {p}")
        return 1
    print("every run covers the full evaluation set and its aggregates are "
          "recomputable from the raw per-query records")
    print("VERIFY_G6_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
