#!/usr/bin/env python3
"""G1: the corpus is present and every document matches its recorded SHA-256."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIN_DOCUMENTS = 30


def main() -> int:
    manifest_path = ROOT / "data" / "corpus_manifest.json"
    if not manifest_path.exists():
        print("FAIL: data/corpus_manifest.json missing; run scripts/fetch_corpus.py")
        return 1
    manifest = json.loads(manifest_path.read_text())
    docs = manifest["documents"]

    problems: list[str] = []
    total = 0
    for d in docs:
        p = pathlib.Path(d["path"])
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            problems.append(f"missing file: {d['path']}")
            continue
        raw = p.read_bytes()
        total += len(raw)
        actual = hashlib.sha256(raw).hexdigest()
        if actual != d["sha256"]:
            problems.append(f"sha mismatch for RFC {d['rfc']}: "
                            f"expected {d['sha256'][:12]}, got {actual[:12]}")
        if len(raw) != d["bytes"]:
            problems.append(f"size mismatch for RFC {d['rfc']}")

    rfc_numbers = [d["rfc"] for d in docs]
    if len(set(rfc_numbers)) != len(rfc_numbers):
        problems.append("duplicate RFC numbers in the manifest")

    print(f"documents={len(docs)} verified_bytes={total}")
    if problems:
        print(f"FAIL: {len(problems)} problem(s):")
        for p_ in problems[:20]:
            print(f"  - {p_}")
        return 1
    if len(docs) < MIN_DOCUMENTS:
        print(f"FAIL: only {len(docs)} documents (expected at least {MIN_DOCUMENTS})")
        return 1
    print(f"all {len(docs)} documents match their recorded SHA-256")
    print("VERIFY_G1_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
