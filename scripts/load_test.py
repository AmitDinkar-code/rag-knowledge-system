#!/usr/bin/env python3
"""Concurrent load test against the running HTTP service.

Locust and k6 were considered and rejected: both add a dependency (and k6 a
binary) to emit the same percentile data an asyncio client produces in ~150
lines. This driver measures the real service over HTTP, including FastAPI
validation and serialisation, not Python functions called in a loop.

Start the service first:
    uvicorn ragkb.api:app --port 8000
Then:
    python3 scripts/load_test.py --concurrency 8 --requests 200
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import csv
import json
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from ragkb.evalset import load_eval_queries  # noqa: E402
from ragkb.metrics import percentiles        # noqa: E402


async def worker(client: httpx.AsyncClient, url: str, queue: asyncio.Queue,
                 results: list, generate: bool, top_k: int) -> None:
    while True:
        try:
            query = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        payload = {"query": query, "top_k": top_k, "generate": generate}
        t0 = time.perf_counter()
        try:
            r = await client.post(url, json=payload)
            elapsed = (time.perf_counter() - t0) * 1000
            body = r.json() if r.headers.get("content-type", "").startswith(
                "application/json") else {}
            results.append({"status": r.status_code, "ms": elapsed,
                            "abstained": body.get("abstained"),
                            "timing": body.get("timing", {})})
        except Exception as e:
            results.append({"status": 0, "ms": (time.perf_counter() - t0) * 1000,
                            "error": f"{type(e).__name__}: {e}"})
        finally:
            queue.task_done()


async def run(base: str, queries: list[str], n: int, concurrency: int,
              generate: bool, top_k: int, timeout: float) -> tuple[list, float]:
    queue: asyncio.Queue = asyncio.Queue()
    for i in range(n):
        queue.put_nowait(queries[i % len(queries)])
    results: list = []
    limits = httpx.Limits(max_connections=concurrency + 4,
                          max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*[
            worker(client, f"{base}/query", queue, results, generate, top_k)
            for _ in range(concurrency)])
        wall = time.perf_counter() - t0
    return results, wall


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--generate", action="store_true",
                    help="include LLM generation (much slower)")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--sweep", default="1,2,4,8,16",
                    help="comma-separated concurrency levels; overrides --concurrency")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    queries = [q.query for q in load_eval_queries(ROOT / "eval" / "eval_queries.jsonl")]

    try:
        health = httpx.get(f"{a.base}/health", timeout=10).json()
    except Exception as e:
        print(f"FAIL: service not reachable at {a.base}: {type(e).__name__}: {e}")
        print("Start it with: uvicorn ragkb.api:app --port 8000")
        return 1
    if not health.get("ready"):
        print(f"FAIL: service is not ready: {health}")
        return 1
    print(f"service ready: {health['documents']} documents, {health['chunks']} chunks, "
          f"embedding={health['embedding_model']}\n")

    levels = [int(x) for x in a.sweep.split(",")] if a.sweep else [a.concurrency]
    rows = []
    for c in levels:
        n = a.requests
        results, wall = asyncio.run(run(a.base, queries, n, c, a.generate,
                                        a.top_k, a.timeout))
        ok = [r for r in results if r["status"] == 200]
        lat = [r["ms"] for r in ok]
        codes = collections.Counter(r["status"] for r in results)
        p = percentiles(lat) if lat else {}
        row = {
            "concurrency": c, "requests": n, "generate": a.generate,
            "wall_seconds": round(wall, 3),
            "throughput_rps": round(len(ok) / wall, 2) if wall else 0,
            "success": len(ok), "errors": len(results) - len(ok),
            "error_rate": round((len(results) - len(ok)) / max(1, len(results)), 4),
            "status_codes": dict(codes),
            "p50_ms": round(p.get("p50", float("nan")), 2),
            "p95_ms": round(p.get("p95", float("nan")), 2),
            "p99_ms": round(p.get("p99", float("nan")), 2),
            "mean_ms": round(p.get("mean", float("nan")), 2),
            "max_ms": round(p.get("max", float("nan")), 2),
        }
        rows.append(row)
        print(f"concurrency={c:3d}  rps={row['throughput_rps']:8.2f}  "
              f"p50={row['p50_ms']:8.2f}ms  p95={row['p95_ms']:9.2f}ms  "
              f"p99={row['p99_ms']:9.2f}ms  errors={row['errors']}", flush=True)

    report = {
        "environment": {"platform": f"{platform.system()} {platform.machine()}",
                        "python": platform.python_version(),
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")},
        "base_url": a.base, "generate": a.generate, "top_k": a.top_k,
        "service_health": health, "runs": rows,
    }
    out = pathlib.Path(a.out) if a.out else ROOT / "results" / "load_test_report.json"
    out.write_text(json.dumps(report, indent=2))

    csv_path = ROOT / "results" / "load_test_results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "status_codes"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out}\nwrote {csv_path}")
    print("LOAD_TEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
