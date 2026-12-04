"""Dense vector index with a pluggable backend.

Two backends are provided and both are benchmarked in INDEXING.md:

* ``flat``  -- exact inner-product search over a contiguous float32 matrix.
  With L2-normalised embeddings inner product *is* cosine similarity, so this
  is exact, has zero recall loss and needs no training or tuning.
* ``faiss`` -- an optional ``IndexHNSWFlat`` backend, present to show the
  approximate path and to quantify what approximation actually buys at this
  corpus size.

At ~3k chunks x 384 dims the whole matrix is roughly 4 MB and a brute-force
scan is a single BLAS call, so the flat backend is the default. The ANN backend
is retained because the choice should be justified by a measurement, not by
assertion -- see INDEXING.md for the numbers.
"""
from __future__ import annotations

import json
import pathlib
from typing import Literal, Sequence

import numpy as np

Backend = Literal["flat", "faiss"]


def _topk_stable(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top k scores, ties broken deterministically by index.

    Partition-based selection picks an arbitrary member of a tied group at the
    cut-off, which makes results non-reproducible across runs. The candidate set
    is widened to everything tied at the cut-off before the final ordering.
    """
    n = scores.shape[0]
    k = min(k, n)
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    part = np.argpartition(-scores, k - 1)[:k]
    cutoff = scores[part].min()
    cand = np.flatnonzero(scores >= cutoff)
    order = np.lexsort((cand, -scores[cand]))
    return cand[order][:k]


class VectorIndex:
    def __init__(self, dim: int, backend: Backend = "flat", metric: str = "ip",
                 hnsw_m: int = 32, hnsw_ef_search: int = 64):
        if metric != "ip":
            raise ValueError("only inner product ('ip') is supported; "
                             "normalise embeddings for cosine similarity")
        self.dim = dim
        self.backend = backend
        self.metric = metric
        self.hnsw_m = hnsw_m
        self.hnsw_ef_search = hnsw_ef_search
        self.ids: list[str] = []
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._faiss = None

    # -- build -------------------------------------------------------------
    def add(self, ids: Sequence[str], vectors: np.ndarray) -> "VectorIndex":
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(ids) != vectors.shape[0]:
            raise ValueError("ids and vectors length mismatch")
        self.ids.extend(ids)
        self._matrix = vectors if self._matrix.size == 0 else np.vstack([self._matrix, vectors])
        self._faiss = None  # invalidate any built ANN structure
        return self

    def build(self) -> "VectorIndex":
        if self.backend == "faiss" and len(self.ids):
            import faiss
            index = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = self.hnsw_ef_search
            index.add(self._matrix)
            self._faiss = index
        return self

    # -- search ------------------------------------------------------------
    def search(self, query: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        q = np.ascontiguousarray(query, dtype=np.float32).reshape(1, -1)
        k = min(top_k, len(self.ids))
        if self.backend == "faiss":
            if self._faiss is None:
                self.build()
            scores, idx = self._faiss.search(q, k)
            return [(self.ids[i], float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
        scores = (self._matrix @ q[0]).astype(np.float32)
        idx = _topk_stable(scores, k)
        return [(self.ids[i], float(scores[i])) for i in idx]

    def search_batch(self, queries: np.ndarray, top_k: int = 10) -> list[list[tuple[str, float]]]:
        """Batched search. One matmul for the whole query set on the flat backend."""
        if not self.ids:
            return [[] for _ in range(len(queries))]
        if self.backend == "faiss":
            return [self.search(q, top_k) for q in queries]
        q = np.ascontiguousarray(queries, dtype=np.float32)
        sims = q @ self._matrix.T                     # (nq, ndocs)
        k = min(top_k, len(self.ids))
        out: list[list[tuple[str, float]]] = []
        for r in range(sims.shape[0]):
            idx = _topk_stable(sims[r], k)
            out.append([(self.ids[i], float(sims[r, i])) for i in idx])
        return out

    # -- persistence -------------------------------------------------------
    def save(self, directory: pathlib.Path) -> None:
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self._matrix)
        (d / "vector_meta.json").write_text(json.dumps({
            "dim": self.dim, "backend": self.backend, "metric": self.metric,
            "count": len(self.ids), "hnsw_m": self.hnsw_m,
            "hnsw_ef_search": self.hnsw_ef_search, "ids": self.ids,
        }))

    @classmethod
    def load(cls, directory: pathlib.Path) -> "VectorIndex":
        d = pathlib.Path(directory)
        meta = json.loads((d / "vector_meta.json").read_text())
        ix = cls(meta["dim"], meta.get("backend", "flat"), meta.get("metric", "ip"),
                 meta.get("hnsw_m", 32), meta.get("hnsw_ef_search", 64))
        ix._matrix = np.load(d / "vectors.npy").astype(np.float32)
        ix.ids = meta["ids"]
        if len(ix.ids) != ix._matrix.shape[0]:
            raise ValueError("vector index is corrupt: id/vector count mismatch")
        return ix

    @property
    def vectors(self) -> np.ndarray:
        return self._matrix

    def stats(self) -> dict:
        return {
            "backend": self.backend, "metric": self.metric, "dim": self.dim,
            "vectors": len(self.ids),
            "bytes": int(self._matrix.nbytes),
        }
