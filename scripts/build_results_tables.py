#!/usr/bin/env python3
"""Aggregate every measurement into the two top-level CSV deliverables.

EVALUATION_RESULTS.csv is a single flat table of every measured configuration
across all phases, so a reader can see the whole experiment without opening five
files. Each row carries its phase, dataset, query count, baseline and
reproduction command, which is the minimum needed for a metric to mean anything.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

SUITES = {
    "dense": ("2", "dense_minilm_c220",
              "python3 scripts/evaluate_retrieval.py --suite dense"),
    "hybrid": ("3", "bm25_only",
               "python3 scripts/evaluate_retrieval.py --suite hybrid"),
    "rerank": ("4", "rerank_off",
               "python3 scripts/evaluate_retrieval.py --suite rerank"),
    "final": ("5", "final_dense_bge",
              "python3 scripts/evaluate_retrieval.py --suite final"),
}

FIELDS = ["phase", "suite", "run", "is_baseline", "baseline_run", "method",
          "embed_model", "chunk_tokens", "chunk_overlap", "fusion", "dense_weight",
          "rrf_k", "rerank", "rerank_input_k", "dataset", "n_queries",
          "recall@1", "recall@5", "recall@10", "precision@5", "hit@5", "hit@10",
          "mrr", "ndcg@5", "ndcg@10",
          "latency_p50_ms", "latency_p95_ms", "latency_p99_ms", "rerank_p50_ms",
          "environment", "reproduce"]


def main() -> int:
    rows: list[dict] = []
    env_str = ""

    for suite, (phase, baseline, cmd) in SUITES.items():
        p = ROOT / "results" / f"retrieval_{suite}_raw.json"
        if not p.exists():
            print(f"WARNING: {p.name} missing; skipping suite {suite}")
            continue
        data = json.loads(p.read_text())
        env = data["environment"]
        env_str = (f"{env['platform']}; python {env['python']}; "
                   f"torch {env['torch']}; device {env['device']}")
        for run in data["runs"]:
            c, agg, lat = run["config"], run["aggregate"], run["latency_ms"]
            row = {
                "phase": phase, "suite": suite, "run": c["name"],
                "is_baseline": c["name"] == baseline, "baseline_run": baseline,
                "method": c["method"], "embed_model": c["embed_model"],
                "chunk_tokens": c["chunk_tokens"], "chunk_overlap": c["chunk_overlap"],
                "fusion": c["fusion"], "dense_weight": c["dense_weight"],
                "rrf_k": c["rrf_k"], "rerank": c["rerank"],
                "rerank_input_k": c["rerank_input_k"],
                "dataset": "eval/eval_queries.jsonl (answerable subset)",
                "n_queries": agg.get("n_queries", 0),
                "latency_p50_ms": round(lat["p50"], 3),
                "latency_p95_ms": round(lat["p95"], 3),
                "latency_p99_ms": round(lat["p99"], 3),
                "rerank_p50_ms": round(
                    run["component_latency_ms"]["rerank_ms"]["p50"], 3),
                "environment": env_str, "reproduce": cmd,
            }
            for m in ("recall@1", "recall@5", "recall@10", "precision@5",
                      "hit@5", "hit@10", "mrr", "ndcg@5", "ndcg@10"):
                v = agg.get(m)
                row[m] = round(v, 6) if isinstance(v, float) else ""
            rows.append(row)

    # Generation results are appended as their own rows so the CSV is the single
    # table of every measurement, not only the retrieval ones.
    gen_p = ROOT / "results" / "generation_main_raw.json"
    if gen_p.exists():
        g = json.loads(gen_p.read_text())
        s, cfg = g["summary"], g["config"]
        rows.append({
            "phase": "5-generation", "suite": "generation", "run": "grounded_answers",
            "is_baseline": False, "baseline_run": "retrieval_only(final_weighted_0.5)",
            "method": cfg["method"], "embed_model": cfg["embed_model"],
            "chunk_tokens": "", "chunk_overlap": "", "fusion": cfg["fusion"],
            "dense_weight": cfg["dense_weight"], "rrf_k": "",
            "rerank": cfg["rerank"], "rerank_input_k": "",
            "dataset": "eval/eval_queries.jsonl (all 65)",
            "n_queries": s["n_queries"],
            "recall@1": "", "recall@5": "", "recall@10": "", "precision@5": "",
            "hit@5": s.get("evidence_hit_rate", ""), "hit@10": "",
            "mrr": "", "ndcg@5": "", "ndcg@10": "",
            "latency_p50_ms": round(s["latency_ms"]["p50"], 3),
            "latency_p95_ms": round(s["latency_ms"]["p95"], 3),
            "latency_p99_ms": round(s["latency_ms"]["p99"], 3),
            "rerank_p50_ms": 0.0,
            "environment": env_str,
            "reproduce": "python3 scripts/evaluate_generation.py --tag main",
        })

    out = ROOT / "EVALUATION_RESULTS.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out.name} with {len(rows)} rows")

    # A companion table of the significance tests: a difference without an
    # interval is not a finding.
    comp_rows = []
    for p in sorted((ROOT / "results").glob("compare_*.json")):
        d = json.loads(p.read_text())
        for metric, r in d["metrics"].items():
            comp_rows.append({
                "comparison": p.stem.replace("compare_", ""),
                "baseline": d["baseline"], "candidate": d["candidate"],
                "n_queries": d["n_queries"], "metric": metric,
                "baseline_value": round(r["baseline_mean"], 6),
                "candidate_value": round(r["candidate_mean"], 6),
                "absolute_difference": round(r["difference"], 6),
                "relative_percent": (round(r["difference"] / r["baseline_mean"] * 100, 2)
                                     if r["baseline_mean"] else ""),
                "ci95_low": round(r["ci95_low"], 6),
                "ci95_high": round(r["ci95_high"], 6),
                "p_value": round(r["p_value"], 4),
                "significant_at_95": r["significant"],
                "reproduce": (f"python3 scripts/compare_runs.py <per_query.jsonl> "
                              f"--baseline {d['baseline']} --candidate {d['candidate']}"),
            })
    if comp_rows:
        cp = ROOT / "results" / "significance_tests.csv"
        with open(cp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(comp_rows[0]))
            w.writeheader()
            w.writerows(comp_rows)
        print(f"wrote {cp.relative_to(ROOT)} with {len(comp_rows)} rows")

    print("RESULTS_TABLES_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
