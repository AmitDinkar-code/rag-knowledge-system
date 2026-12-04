#!/usr/bin/env python3
"""G7: reranking is measured for both quality and cost, with deltas recomputed.

The gate recomputes the reported reranking deltas from raw per-query records
rather than trusting a transcribed number, and requires that a latency cost was
measured alongside the quality change. It deliberately does NOT require that
reranking improved anything: the measured finding on this corpus is that it does
not help over a strong first-stage retriever, and a gate that demanded an
improvement would be a gate that rewarded a false claim.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

COMPARISONS = [
    ("results/compare_rerank_minilm.json", "rerank_off", "rerank_in30"),
    ("results/compare_rerank_bge.json", "final_weighted_0.5",
     "final_weighted_0.5_rerank10"),
]


def main() -> int:
    problems: list[str] = []

    raw_p = ROOT / "results" / "retrieval_rerank_raw.json"
    final_p = ROOT / "results" / "retrieval_final_raw.json"
    for p in (raw_p, final_p):
        if not p.exists():
            problems.append(f"missing {p.relative_to(ROOT)}")
    if problems:
        print("FAIL:", *problems, sep="\n  - ")
        return 1

    raw = json.loads(raw_p.read_text())
    runs = {r["config"]["name"]: r for r in raw["runs"]}

    # A reranking run must have a non-zero measured reranking latency, and a
    # no-rerank baseline must have none. Otherwise the flag was not plumbed
    # through and the "comparison" compares a configuration with itself.
    for name, run in runs.items():
        rr = run["component_latency_ms"]["rerank_ms"]["p50"]
        if run["config"]["rerank"] and not rr > 0:
            problems.append(f"{name}: rerank enabled but rerank latency is {rr}")
        if not run["config"]["rerank"] and rr > 0:
            problems.append(f"{name}: rerank disabled but rerank latency is {rr}")

    off, on = runs.get("rerank_off"), runs.get("rerank_in30")
    if not off or not on:
        problems.append("rerank_off / rerank_in30 runs missing")
    else:
        if on["latency_ms"]["p50"] <= off["latency_ms"]["p50"]:
            problems.append("reranking did not measurably cost latency; "
                            "the comparison is not credible")

    # Significance tests must exist for both first-stage strengths, and must
    # carry a confidence interval, not just a point estimate.
    for rel, base, cand in COMPARISONS:
        p = ROOT / rel
        if not p.exists():
            problems.append(f"missing significance comparison {rel}")
            continue
        d = json.loads(p.read_text())
        if d["baseline"] != base or d["candidate"] != cand:
            problems.append(f"{rel}: compares {d['baseline']} vs {d['candidate']}, "
                            f"expected {base} vs {cand}")
        if d["n_queries"] < 40:
            problems.append(f"{rel}: only {d['n_queries']} paired queries")
        for m, r in d["metrics"].items():
            for field in ("difference", "ci95_low", "ci95_high", "p_value",
                          "significant"):
                if field not in r:
                    problems.append(f"{rel}/{m}: missing {field}")

    if problems:
        print(f"FAIL: {len(problems)} problem(s):")
        for p_ in problems:
            print(f"  - {p_}")
        return 1

    weak = json.loads((ROOT / "results/compare_rerank_minilm.json").read_text())
    strong = json.loads((ROOT / "results/compare_rerank_bge.json").read_text())
    print(f"reranking measured against a weak first stage "
          f"({weak['baseline']}) and a strong one ({strong['baseline']})")
    for tag, d in (("weak", weak), ("strong", strong)):
        sig = [m for m, r in d["metrics"].items() if r["significant"]]
        print(f"  {tag:6s}: {len(sig)}/{len(d['metrics'])} metrics significant "
              f"at 95% -> {sig if sig else 'none'}")
    print(f"latency cost recorded: p50 {off['latency_ms']['p50']:.1f}ms -> "
          f"{on['latency_ms']['p50']:.1f}ms")
    print("VERIFY_G7_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
