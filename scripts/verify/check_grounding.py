#!/usr/bin/env python3
"""G8: generation is grounded — citations resolve, and abstention actually fires.

The gate asserts structural guarantees the system is supposed to provide, not a
quality threshold. Specifically:

  * every non-abstaining answer carries at least one citation;
  * every citation label resolves to a source that was actually retrieved;
  * abstention fires on at least some expected-abstention queries, and the
    system does not abstain on everything (which would trivially satisfy the
    other checks while being useless).

It deliberately does not require a particular accuracy score. Thresholds that
encode a hoped-for number turn a gate into a way of certifying a claim rather
than testing one.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.evalset import load_eval_queries  # noqa: E402


def main() -> int:
    path = ROOT / "results" / "generation_main_raw.json"
    if not path.exists():
        print("FAIL: results/generation_main_raw.json missing; "
              "run scripts/evaluate_generation.py")
        return 1
    data = json.loads(path.read_text())
    rows = data["per_query"]
    summary = data["summary"]
    problems: list[str] = []

    expected = len(load_eval_queries(ROOT / "eval" / "eval_queries.jsonl"))
    if len(rows) != expected:
        problems.append(f"{len(rows)} results for {expected} evaluation queries")

    for block in ("environment", "config", "summary", "by_category"):
        if block not in data:
            problems.append(f"missing {block!r} block")

    answered = [r for r in rows if not r["abstained"]]
    abstained = [r for r in rows if r["abstained"]]

    # Structural guarantee 1: an answer always cites something.
    uncited = [r["qid"] for r in answered if r["n_citations"] == 0]
    if uncited:
        problems.append(f"{len(uncited)} answered quer(y/ies) carry no citation: "
                        f"{uncited[:5]}")

    # Structural guarantee 2: every citation label is valid.
    invalid = [r["qid"] for r in rows if not r["citation_valid"]]
    if invalid:
        problems.append(f"{len(invalid)} quer(y/ies) cite an unknown source label: "
                        f"{invalid[:5]}")

    # Structural guarantee 3: the system is not trivially abstaining on everything,
    # nor trivially answering everything.
    if not answered:
        problems.append("the system abstained on every query; nothing was measured")
    if not abstained:
        problems.append("the system never abstained; the abstention path is unexercised")

    abstain_expected = [r for r in rows if not r["answerable"]]
    correct_abstentions = [r for r in abstain_expected if r["abstained"]]
    if abstain_expected and not correct_abstentions:
        problems.append("abstention never fired on any expected-abstention query")

    for key in ("evidence_hit_rate", "citation_correctness_rate_answered",
                "citation_completeness_answered", "correct_abstention_rate",
                "keyword_recall_answered", "mean_support_ratio", "latency_ms"):
        if key not in summary:
            problems.append(f"summary missing {key!r}")

    print(f"queries={len(rows)} answered={len(answered)} abstained={len(abstained)}")
    print(f"  evidence hit rate (answerable)     {summary.get('evidence_hit_rate')}")
    print(f"  citation validity rate             {summary.get('citation_validity_rate')}")
    print(f"  citation correctness (answered)    {summary.get('citation_correctness_rate_answered')}")
    print(f"  citation completeness (answered)   {summary.get('citation_completeness_answered')}")
    print(f"  correct abstention rate            {summary.get('correct_abstention_rate')}")
    print(f"  answered when abstention expected  {summary.get('unsupported_answer_rate_on_abstain_queries')}")
    print(f"  keyword recall (answered)          {summary.get('keyword_recall_answered')}")
    print(f"  mean support ratio (lexical proxy) {summary.get('mean_support_ratio')}")

    if problems:
        print(f"\nFAIL: {len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nevery answer cites a retrieved source; abstention fires and is not universal")
    print("VERIFY_G8_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
