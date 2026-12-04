#!/usr/bin/env python3
"""G2: the index exists, is internally consistent, and real statistics are recorded."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.bm25 import BM25Index            # noqa: E402
from ragkb.config import Config             # noqa: E402
from ragkb.store import MetadataStore       # noqa: E402
from ragkb.vectorindex import VectorIndex   # noqa: E402


def main() -> int:
    cfg = Config.from_env()
    problems: list[str] = []

    for required in (cfg.paths.db_path,
                     cfg.paths.index_dir / "vectors.npy",
                     cfg.paths.index_dir / "vector_meta.json",
                     cfg.paths.index_dir / "bm25.pkl"):
        if not required.exists():
            problems.append(f"missing index artefact: {required}")
    if problems:
        print("FAIL: index not built; run scripts/build_index.py --rebuild")
        for p in problems:
            print(f"  - {p}")
        return 1

    store = MetadataStore(cfg.paths.db_path)
    vectors = VectorIndex.load(cfg.paths.index_dir)
    bm25 = BM25Index.load(cfg.paths.index_dir / "bm25.pkl")

    chunk_rows = list(store.iter_chunks_ordered())
    n_chunks = len(chunk_rows)
    docs = store.list_documents()

    # Invariant 1: the three stores agree on how many chunks exist.
    if not (n_chunks == len(vectors.ids) == bm25.n_docs):
        problems.append(f"size mismatch: store={n_chunks} vectors={len(vectors.ids)} "
                        f"bm25={bm25.n_docs}")
    # Invariant 2: vector row i is the chunk with ordinal i.
    store_ids = [r["chunk_id"] for r in chunk_rows]
    if store_ids != vectors.ids:
        problems.append("vector index ids do not match store order (ordinal drift)")
    if sorted(store_ids) != sorted(bm25.doc_ids):
        problems.append("bm25 document ids do not match the store")
    # Invariant 3: ordinals are dense and zero-based.
    if [r["ordinal"] for r in chunk_rows] != list(range(n_chunks)):
        problems.append("chunk ordinals are not a dense 0..n-1 sequence")
    # Invariant 4: every chunk is citable.
    uncitable = [r["chunk_id"] for r in chunk_rows if not r["citation"]]
    if uncitable:
        problems.append(f"{len(uncitable)} chunk(s) have no citation")
    # Invariant 5: vectors are L2-normalised, so inner product is cosine.
    import numpy as np
    norms = np.linalg.norm(vectors.vectors, axis=1)
    if n_chunks and not np.allclose(norms, 1.0, atol=1e-3):
        problems.append(f"vectors are not unit-normalised "
                        f"(min={norms.min():.4f} max={norms.max():.4f})")

    meta = store.all_meta()
    for key in ("embedding_model", "embedding_dim", "chunk_target_tokens",
                "chunk_token_distribution", "built_at"):
        if key not in meta:
            problems.append(f"index metadata missing {key!r}")

    report_path = ROOT / "results" / "indexing_report.json"
    if not report_path.exists():
        problems.append("results/indexing_report.json missing")
    else:
        rep = json.loads(report_path.read_text())
        for key in ("chunks_total", "embed_seconds", "storage", "token_distribution",
                    "environment", "embedding"):
            if key not in rep:
                problems.append(f"indexing report missing {key!r}")
        if rep.get("chunks_total") != n_chunks:
            problems.append(f"indexing report says {rep.get('chunks_total')} chunks "
                            f"but the store holds {n_chunks}")

    dist = json.loads(meta.get("chunk_token_distribution", "{}"))
    print(f"documents={len(docs)} chunks={n_chunks} "
          f"vocabulary={len(bm25.postings)} dim={vectors.dim}")
    print(f"chunk tokens: mean={dist.get('mean')} median={dist.get('median')} "
          f"p95={dist.get('p95')} max={dist.get('max')}")
    print(f"embedding={meta.get('embedding_model')} pooling={meta.get('embedding_pooling')}")
    store.close()

    if problems:
        print(f"\nFAIL: {len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    if n_chunks < 1000:
        print(f"FAIL: only {n_chunks} chunks indexed; expected a realistic corpus")
        return 1
    print("VERIFY_G2_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
