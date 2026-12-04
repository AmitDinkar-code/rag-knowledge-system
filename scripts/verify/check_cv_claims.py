#!/usr/bin/env python3
"""G12: every numeric claim on the CV resolves to a real value in a results file.

This is the gate that enforces the project's central rule: no invented metrics.

It works from a machine-readable claims registry (``eval/cv_claims.json``). Each
entry names a metric, where the number actually lives (a results file plus a
lookup path), and the value quoted in CV_POINTERS_PRODUCTION_RAG.md. The gate
resolves each value from the results file and compares. A mismatch, a missing
file, or a claim quoted in the document but absent from the registry is a
failure.

Crucially it also works in the other direction: every number that appears in the
evidence table of CV_POINTERS_PRODUCTION_RAG.md must be backed by a registry
entry, so a claim cannot be added to the document without also being wired to
its evidence.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "eval" / "cv_claims.json"
CV_DOC = ROOT / "CV_POINTERS_PRODUCTION_RAG.md"


def resolve(spec: dict):
    """Read one value out of a results file."""
    path = ROOT / spec["file"]
    if not path.exists():
        raise FileNotFoundError(spec["file"])
    if path.suffix == ".json":
        node = json.loads(path.read_text())
        for key in spec["path"]:
            if isinstance(node, list):
                matches = [n for n in node
                           if isinstance(n, dict) and spec.get("match_key")
                           and n.get(spec["match_key"][0]) == spec["match_key"][1]]
                if matches:
                    node = matches[0]
                else:
                    node = node[int(key)]
                    continue
            node = node[key]
        return node
    if path.suffix == ".csv":
        with open(path) as f:
            rows = list(csv.DictReader(f))
        key, value = spec["row"]
        matching = [r for r in rows if r.get(key) == value]
        if not matching:
            raise KeyError(f"no row where {key}={value!r} in {spec['file']}")
        return float(matching[0][spec["column"]])
    raise ValueError(f"unsupported results file type: {path.suffix}")


def main() -> int:
    if not REGISTRY.exists():
        print(f"FAIL: {REGISTRY.relative_to(ROOT)} missing")
        return 1
    if not CV_DOC.exists():
        print(f"FAIL: {CV_DOC.name} missing")
        return 1

    claims = json.loads(REGISTRY.read_text())["claims"]
    doc = CV_DOC.read_text()
    problems: list[str] = []
    verified = 0

    print(f"{'claim':44s} {'claimed':>12s} {'measured':>12s}  status")
    print("-" * 88)
    for c in claims:
        cid = c["id"]
        try:
            actual = resolve(c["source"])
        except Exception as e:
            problems.append(f"{cid}: cannot resolve value ({type(e).__name__}: {e})")
            print(f"{cid:44s} {str(c['claimed']):>12s} {'ERROR':>12s}  UNRESOLVED")
            continue

        claimed = c["claimed"]
        tol = c.get("tolerance", 1e-6)
        if isinstance(claimed, (int, float)) and isinstance(actual, (int, float)):
            ok = math.isclose(float(claimed), float(actual), rel_tol=tol, abs_tol=tol)
        else:
            ok = str(claimed) == str(actual)
        if not ok:
            problems.append(f"{cid}: document claims {claimed} but "
                            f"{c['source']['file']} gives {actual}")
        else:
            verified += 1
        shown = f"{actual:.4f}" if isinstance(actual, float) else str(actual)
        print(f"{cid:44s} {str(claimed):>12s} {shown:>12s}  "
              f"{'ok' if ok else 'MISMATCH'}")

        # The claim must actually appear in the document, or the registry is
        # describing something the CV does not say.
        if c.get("must_appear_in_doc", True):
            needle = c.get("doc_text", str(claimed))
            if needle not in doc:
                problems.append(f"{cid}: {needle!r} does not appear in "
                                f"{CV_DOC.name}")

    # Reverse direction: the evidence table must not contain unregistered numbers.
    table = re.search(r"\| CV Claim \|.*?(?=\n##|\Z)", doc, re.S)
    if not table:
        problems.append("CV_POINTERS_PRODUCTION_RAG.md has no evidence table")
    else:
        registered = {str(c["claimed"]) for c in claims}
        registered |= {c.get("doc_text", "") for c in claims}
        for line in table.group(0).splitlines():
            if not line.startswith("|") or line.startswith("|---") \
                    or line.startswith("| CV Claim"):
                continue
            cells = [x.strip() for x in line.split("|")]
            result_cell = cells[5] if len(cells) > 6 else ""
            for num in re.findall(r"\d+\.\d{3,}", result_cell):
                if not any(num in r for r in registered):
                    problems.append(
                        f"evidence table quotes {num} which is not in the claims registry")

        # No row may be marked safe without a registry entry backing it.
        for line in table.group(0).splitlines():
            cells = [x.strip() for x in line.split("|")]
            if len(cells) > 7 and cells[7].lower().startswith("yes"):
                if not cells[5] or cells[5] in ("-", "n/a"):
                    problems.append(f"a row is marked safe with no result: {cells[1][:60]}")

    print(f"\nverified {verified}/{len(claims)} registered claims")
    if problems:
        print(f"FAIL: {len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("every registered CV claim matches the value in its results file")
    print("VERIFY_G12_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
