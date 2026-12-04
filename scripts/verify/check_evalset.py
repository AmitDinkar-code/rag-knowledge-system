#!/usr/bin/env python3
"""G4: the evaluation set is schema-valid and every cited section really exists."""
from __future__ import annotations

import collections
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.config import Config                               # noqa: E402
from ragkb.evalset import REQUIRED_CATEGORIES, load_eval_queries, validate  # noqa: E402
from ragkb.store import MetadataStore                         # noqa: E402


def main() -> int:
    cfg = Config.from_env()
    path = ROOT / "eval" / "eval_queries.jsonl"
    if not path.exists():
        print(f"FAIL: {path} does not exist")
        return 1
    if not cfg.paths.db_path.exists():
        print("FAIL: index not built; run scripts/build_index.py")
        return 1

    store = MetadataStore(cfg.paths.db_path)
    known: set[tuple[str, str]] = set()
    text: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for r in store.iter_chunks_ordered():
        k = (r["doc_id"], r["section_number"] or "")
        known.add(k)
        text[k].append(r["text"])
    joined = {k: "\n".join(v) for k, v in text.items()}
    store.close()

    queries = load_eval_queries(path)
    problems = validate(queries, known, joined)

    counts = collections.Counter(q.category for q in queries)
    print(f"queries={len(queries)} categories={len(counts)}")
    for c in sorted(REQUIRED_CATEGORIES):
        print(f"  {c:16s} {counts.get(c, 0)}")

    if problems:
        print(f"\nFAIL: {len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    if len(queries) < 50:
        print(f"FAIL: evaluation set too small ({len(queries)} < 50)")
        return 1
    answerable = [q for q in queries if q.is_answerable]
    print(f"\nanswerable={len(answerable)} "
          f"abstain-expected={len(queries) - len(answerable)} "
          f"evidence_sections={len({k for q in answerable for k in q.evidence_keys})}")
    print("VERIFY_G4_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
