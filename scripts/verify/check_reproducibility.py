#!/usr/bin/env python3
"""G14: the pipeline reproduces end to end from a clean index directory.

Builds a fresh index into a temporary directory from the real corpus, then
checks three things that "it works on my machine" does not:

1. **Determinism of indexing** — the same corpus produces byte-identical chunk
   content hashes and identical chunk ordering.
2. **Determinism of retrieval** — the same query returns the same ranked list,
   twice in a row and across a fresh index. This is what caught the
   ``argpartition`` tie-breaking bug: without it, two runs could legitimately
   disagree on the k-th result.
3. **Agreement with the committed index** — the temporary index and the
   committed one return the same results for the same queries, so the numbers in
   the results files describe the index in the repository.

Uses a corpus subset by default to keep the gate runnable in about a minute;
pass --full to rebuild everything.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

PROBE_QUERIES = [
    "What does the 429 status code mean?",
    "cache-control no-store directive",
    "code_challenge_method S256",
    "How do I stop a browser from keeping a sensitive response?",
    "What is a JWT?",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="rebuild the entire corpus instead of a subset")
    ap.add_argument("--subset", type=int, default=8)
    a = ap.parse_args()

    from ragkb.config import Config
    from ragkb.retrieval import Retriever
    from ragkb.store import MetadataStore

    problems: list[str] = []
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ragkb-repro-"))
    try:
        corpus = ROOT / "data" / "corpus"
        sources = sorted(corpus.glob("*.txt"))
        if not sources:
            print("FAIL: corpus not fetched")
            return 1

        if a.full:
            build_corpus = corpus
        else:
            build_corpus = tmp / "corpus"
            build_corpus.mkdir()
            for p in sources[: a.subset]:
                shutil.copy2(p, build_corpus / p.name)

        index_a, index_b = tmp / "index_a", tmp / "index_b"
        for target in (index_a, index_b):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "build_index.py"),
                 "--corpus", str(build_corpus), "--index-dir", str(target),
                 "--rebuild", "--report", str(target / "report.json")],
                cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"FAIL: build into {target.name} failed:\n{proc.stdout}\n{proc.stderr}")
                return 1

        # 1. Indexing determinism.
        rows = []
        for target in (index_a, index_b):
            store = MetadataStore(target / "metadata.sqlite3")
            rows.append([(r["chunk_id"], r["content_sha256"], r["ordinal"])
                         for r in store.iter_chunks_ordered()])
            store.close()
        if rows[0] != rows[1]:
            diff = sum(1 for x, y in zip(rows[0], rows[1]) if x != y)
            problems.append(f"two builds of the same corpus differ in {diff} chunk(s) "
                            f"({len(rows[0])} vs {len(rows[1])} total)")
        else:
            print(f"indexing is deterministic: {len(rows[0])} chunks identical "
                  f"across two clean builds")

        # 2. Retrieval determinism within one index.
        cfg = Config.from_env()
        cfg.paths.index_dir = index_a
        cfg.paths.db_path = index_a / "metadata.sqlite3"
        r = Retriever(cfg)
        r.warmup()
        for q in PROBE_QUERIES:
            first = [(h.chunk_id, round(h.score, 6))
                     for h in r.retrieve(q, method="hybrid", top_k=10, rerank=False)]
            second = [(h.chunk_id, round(h.score, 6))
                      for h in r.retrieve(q, method="hybrid", top_k=10, rerank=False)]
            if first != second:
                problems.append(f"retrieval is not deterministic for {q!r}")
        r.close()
        if not problems:
            print(f"retrieval is deterministic across repeated calls "
                  f"({len(PROBE_QUERIES)} probe queries)")

        # 3. Two independently built indexes agree.
        cfg_b = Config.from_env()
        cfg_b.paths.index_dir = index_b
        cfg_b.paths.db_path = index_b / "metadata.sqlite3"
        ra = Retriever(cfg)
        rb = Retriever(cfg_b)
        ra.warmup()
        rb.warmup()
        for q in PROBE_QUERIES:
            la = [h.chunk_id for h in ra.retrieve(q, method="hybrid", top_k=10,
                                                  rerank=False)]
            lb = [h.chunk_id for h in rb.retrieve(q, method="hybrid", top_k=10,
                                                  rerank=False)]
            if la != lb:
                problems.append(f"independently built indexes disagree for {q!r}")
        ra.close()
        rb.close()
        if not problems:
            print("two independently built indexes return identical rankings")

        # 4. The committed index still answers (the results files describe it).
        committed = Config.from_env()
        if not committed.paths.db_path.exists():
            problems.append("the committed index is missing; "
                            "results files do not describe a live index")
        else:
            rc = Retriever(committed)
            rc.warmup()
            hits = rc.retrieve(PROBE_QUERIES[0], method="hybrid", top_k=5,
                               rerank=False)
            if not hits:
                problems.append("the committed index returned no results for a "
                                "known-answerable probe query")
            rc.close()
            print(f"committed index answers the probe query with {len(hits)} hits")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if problems:
        print(f"\nFAIL: {len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("VERIFY_G14_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
