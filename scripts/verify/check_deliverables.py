#!/usr/bin/env python3
"""G13: every required deliverable exists and is non-trivial."""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

# (path, minimum non-blank lines)
REQUIRED = [
    ("REQUIREMENTS.md", 60), ("DATASET_CARD.md", 80), ("EVALUATION_PLAN.md", 60),
    ("ARCHITECTURE.md", 80), ("INGESTION.md", 80), ("INDEXING.md", 80),
    ("RETRIEVAL_BASELINE.md", 50), ("HYBRID_RETRIEVAL.md", 60),
    ("RERANKING.md", 60), ("GENERATION.md", 50), ("PROMPT_DESIGN.md", 60),
    ("GROUNDING_EVALUATION.md", 60), ("SECURITY.md", 60),
    ("FAILURE_ANALYSIS.md", 50), ("ROBUSTNESS_TESTS.md", 40),
    ("API.md", 60), ("LOAD_TESTING.md", 40), ("REPRODUCIBILITY.md", 50),
    ("FINAL_PROJECT_REPORT.md", 80), ("INTERVIEW_PREPARATION.md", 80),
    ("CV_POINTERS_PRODUCTION_RAG.md", 80), ("README.md", 30),
    ("Dockerfile", 15), ("docker-compose.yml", 15), ("requirements.txt", 5),
    ("pyproject.toml", 10),
    ("EVALUATION_RESULTS.csv", 5), ("LATENCY_RESULTS.csv", 5),
    ("eval/eval_queries.jsonl", 50), ("eval/cv_claims.json", 10),
    ("src/ragkb/api.py", 100), ("src/ragkb/pipeline.py", 60),
    ("src/ragkb/retrieval.py", 100), ("src/ragkb/generate.py", 100),
    ("tests/test_ingestion.py", 100), ("tests/test_api.py", 100),
    ("tests/test_robustness.py", 100), ("tests/test_bm25_reference.py", 80),
    ("scripts/fetch_corpus.py", 40), ("scripts/build_index.py", 40),
    ("scripts/evaluate_retrieval.py", 100), ("scripts/evaluate_generation.py", 80),
    ("scripts/compare_runs.py", 50), ("scripts/benchmark_latency.py", 50),
    ("scripts/load_test.py", 50),
]

PLACEHOLDERS = ("TODO", "TBD", "FIXME", "XXX", "<placeholder>", "Lorem ipsum",
                "coming soon", "to be written")


def main() -> int:
    problems: list[str] = []
    for rel, min_lines in REQUIRED:
        p = ROOT / rel
        if not p.exists():
            problems.append(f"missing {rel}")
            continue
        text = p.read_text(errors="replace")
        lines = [l for l in text.splitlines() if l.strip()]
        if len(lines) < min_lines:
            problems.append(f"{rel}: only {len(lines)} non-blank lines "
                            f"(expected at least {min_lines})")
        if rel.endswith(".md"):
            for token in PLACEHOLDERS:
                if token in text:
                    problems.append(f"{rel}: contains placeholder text {token!r}")

    print(f"checked {len(REQUIRED)} deliverables")
    if problems:
        print(f"FAIL: {len(problems)} problem(s):")
        for p_ in problems:
            print(f"  - {p_}")
        return 1
    print("all required deliverables present and non-trivial")
    print("VERIFY_G13_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
