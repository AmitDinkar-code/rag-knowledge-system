#!/usr/bin/env python3
"""Build the RAG index from the corpus. Reproducible and idempotent.

  python3 scripts/build_index.py                 # incremental (default)
  python3 scripts/build_index.py --rebuild       # wipe the index first
  python3 scripts/build_index.py --embed-model BAAI/bge-small-en-v1.5
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.config import Config, resolve_device          # noqa: E402
from ragkb.embeddings import DenseEncoder                # noqa: E402
from ragkb.ingest import Ingestor, index_storage_report  # noqa: E402


def environment() -> dict:
    import torch
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "processor": platform.processor(),
        "torch": torch.__version__,
        "device": resolve_device("auto"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--chunk-tokens", type=int, default=None)
    ap.add_argument("--chunk-overlap", type=int, default=None)
    ap.add_argument("--backend", default="flat", choices=["flat", "faiss"])
    ap.add_argument("--no-stemming", action="store_true",
                    help="build the BM25 index without Porter stemming")
    ap.add_argument("--no-compound-expansion", action="store_true",
                    help="index compound tokens whole, without emitting their parts")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-ingest unchanged documents")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    cfg = Config.from_env()
    if a.corpus:
        cfg.paths.corpus_dir = pathlib.Path(a.corpus)
    if a.index_dir:
        cfg.paths.index_dir = pathlib.Path(a.index_dir)
        cfg.paths.db_path = pathlib.Path(a.index_dir) / "metadata.sqlite3"
    if a.embed_model:
        cfg.embedding.model_name = a.embed_model
    if a.chunk_tokens:
        cfg.chunk.target_tokens = a.chunk_tokens
    if a.chunk_overlap is not None:
        cfg.chunk.overlap_tokens = a.chunk_overlap
    if a.no_stemming:
        cfg.bm25.use_stemming = False
    if a.no_compound_expansion:
        cfg.bm25.expand_compounds = False

    if a.rebuild and cfg.paths.index_dir.exists():
        shutil.rmtree(cfg.paths.index_dir)
    cfg.paths.index_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(cfg.paths.corpus_dir.glob("*.txt"))
    if not paths:
        print(f"ERROR: no documents in {cfg.paths.corpus_dir}. "
              f"Run scripts/fetch_corpus.py first.", file=sys.stderr)
        return 2

    manifest_path = ROOT / "data" / "corpus_manifest.json"
    source_urls = {}
    if manifest_path.exists():
        for d in json.loads(manifest_path.read_text())["documents"]:
            source_urls[f"rfc{d['rfc']}"] = d["source_url"]

    t0 = time.perf_counter()
    ing = Ingestor(cfg, DenseEncoder(cfg.embedding), backend=a.backend)
    try:
        report = ing.ingest_paths(paths, force=a.force, source_urls=source_urls)
        stats = report.to_dict()
        stats["environment"] = environment()
        stats["embedding"] = ing.encoder.describe()
        stats["chunking"] = {"target_tokens": cfg.chunk.target_tokens,
                             "overlap_tokens": cfg.chunk.overlap_tokens,
                             "max_tokens": cfg.chunk.max_tokens}
        stats["token_distribution"] = ing.store.token_distribution()
        stats["bm25"] = {"k1": cfg.bm25.k1, "b": cfg.bm25.b,
                         "stemming": cfg.bm25.use_stemming,
                         "expand_compounds": cfg.bm25.expand_compounds}
        stats["wall_seconds"] = round(time.perf_counter() - t0, 3)
    finally:
        ing.close()

    # Storage is measured *after* the store is closed. SQLite in WAL mode only
    # checkpoints the write-ahead log when the last connection closes, so a size
    # taken before that reports whatever fraction of the data happens to have
    # been checkpointed already -- which varies run to run (7 MB vs 17 MB was
    # observed). Measuring after close makes the figure the real on-disk size.
    stats["storage"] = index_storage_report(cfg)

    out = pathlib.Path(a.report) if a.report else (ROOT / "results" / "indexing_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))

    d = stats
    print(f"INDEX_OK documents_indexed={d['documents_indexed']} "
          f"unchanged={d['documents_unchanged']} rejected={d['documents_rejected']} "
          f"chunks_total={d['chunks_total']} deduped={d['chunks_deduped']} "
          f"embed_s={d['embed_seconds']} bm25_s={d['bm25_seconds']} "
          f"total_s={d['total_seconds']} storage_bytes={d['storage']['total_bytes']}")
    print(f"report -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
