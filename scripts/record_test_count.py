#!/usr/bin/env python3
"""Run the test suite and record the passing count as a verifiable result.

The CV states a number of tests. Like every other number in this project, that
one is resolved from a results file rather than typed from memory, so it cannot
drift as tests are added or removed.
"""
from __future__ import annotations

import json
import pathlib
import platform
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"],
                          cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", out)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", out)) else 0
    report = {
        "passed": passed, "failed": failed, "exit_code": proc.returncode,
        "suites": sorted(p.name for p in (ROOT / "tests").glob("test_*.py")),
        "environment": {"python": platform.python_version(),
                        "platform": f"{platform.system()} {platform.machine()}",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "reproduce": "python3 -m pytest tests/ -q",
    }
    (ROOT / "results" / "test_report.json").write_text(json.dumps(report, indent=2))
    print(f"tests passed={passed} failed={failed}")
    if failed or proc.returncode != 0:
        print(out[-2000:])
        return 1
    print("TEST_REPORT_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
