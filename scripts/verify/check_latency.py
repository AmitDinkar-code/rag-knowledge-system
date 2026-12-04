#!/usr/bin/env python3
"""G11: latency measured after warmup, with percentiles and a concurrency run."""
from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REQUIRED_SCENARIOS = ["retrieval_bm25", "retrieval_dense", "retrieval_hybrid",
                      "end_to_end_with_generation"]


def main() -> int:
    problems: list[str] = []
    rep_p = ROOT / "results" / "latency_report.json"
    csv_p = ROOT / "LATENCY_RESULTS.csv"
    if not rep_p.exists():
        print("FAIL: results/latency_report.json missing; "
              "run scripts/benchmark_latency.py")
        return 1
    rep = json.loads(rep_p.read_text())

    for block in ("environment", "config", "model_load_seconds", "scenarios"):
        if block not in rep:
            problems.append(f"latency report missing {block!r}")

    scenarios = rep.get("scenarios", {})
    for name in REQUIRED_SCENARIOS:
        if name not in scenarios:
            problems.append(f"missing scenario {name!r}")
            continue
        p = scenarios[name].get("total")
        if not p:
            problems.append(f"{name}: no total-latency percentiles")
            continue
        for q in ("p50", "p95", "p99", "mean", "min", "max"):
            if q not in p:
                problems.append(f"{name}: percentile {q} missing")
        if p.get("p95", 0) < p.get("p50", 0):
            problems.append(f"{name}: p95 below p50 — percentiles are wrong")

    # Warmup must have happened: model load time is recorded separately, and a
    # p50 anywhere near the load time would mean loading leaked into the timings.
    load = rep.get("model_load_seconds", {})
    total_load_ms = sum(load.values()) * 1000 if load else 0
    for name in ("retrieval_bm25", "retrieval_dense", "retrieval_hybrid"):
        if name in scenarios:
            p50 = scenarios[name]["total"]["p50"]
            if total_load_ms and p50 > total_load_ms * 0.25:
                problems.append(f"{name}: p50 {p50:.0f}ms is implausibly close to "
                                f"model load time — benchmark was not warmed")

    if not csv_p.exists():
        problems.append("LATENCY_RESULTS.csv missing")
    else:
        with open(csv_p) as f:
            rows = list(csv.DictReader(f))
        if len(rows) < len(REQUIRED_SCENARIOS):
            problems.append(f"LATENCY_RESULTS.csv has only {len(rows)} rows")

    load_p = ROOT / "results" / "load_test_report.json"
    if not load_p.exists():
        problems.append("results/load_test_report.json missing; "
                        "run scripts/load_test.py against the service")
    else:
        lt = json.loads(load_p.read_text())
        if not lt.get("runs"):
            problems.append("load test report contains no runs")
        else:
            levels = {r["concurrency"] for r in lt["runs"]}
            if len(levels) < 2:
                problems.append("load test measured only one concurrency level")
            for r in lt["runs"]:
                for k in ("throughput_rps", "p50_ms", "p95_ms", "p99_ms",
                          "error_rate"):
                    if k not in r:
                        problems.append(f"load run c={r.get('concurrency')} missing {k}")

    print(f"scenarios={len(scenarios)}")
    for name in REQUIRED_SCENARIOS:
        if name in scenarios:
            p = scenarios[name]["total"]
            print(f"  {name:32s} p50={p['p50']:9.2f}ms p95={p['p95']:9.2f}ms "
                  f"p99={p['p99']:9.2f}ms")
    if load_p.exists():
        for r in json.loads(load_p.read_text())["runs"]:
            print(f"  load c={r['concurrency']:<3d} rps={r['throughput_rps']:7.2f} "
                  f"p95={r['p95_ms']:9.2f}ms errors={r['errors']}")

    if problems:
        print(f"\nFAIL: {len(problems)} problem(s):")
        for p_ in problems:
            print(f"  - {p_}")
        return 1
    print("VERIFY_G11_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
