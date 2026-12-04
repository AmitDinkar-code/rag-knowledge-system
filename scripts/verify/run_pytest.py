#!/usr/bin/env python3
"""Run a pytest file and emit a success-only gate token.

The token is printed only when pytest exits 0 and reports at least one passing
test, so an empty or collection-error run cannot be mistaken for success.
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: run_pytest.py <test-path> <TOKEN> [extra pytest args]")
        return 2
    target, token, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", target, "-q", *extra],
        cwd=ROOT, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    print(out)
    if proc.returncode != 0:
        print(f"FAIL: pytest exited {proc.returncode}")
        return 1
    m = re.search(r"(\d+) passed", out)
    if not m or int(m.group(1)) == 0:
        print("FAIL: no passing tests were collected")
        return 1
    print(f"{m.group(1)} tests passed")
    print(token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
