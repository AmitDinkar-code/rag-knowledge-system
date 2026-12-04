"""Retrieval: dense, lexical, hybrid fusion and cross-encoder reranking.

Fusion
------
Two fusion methods are implemented because they fail differently:

``rrf`` (Reciprocal Rank Fusion, Cormack et al. 2009)
    score(d) = sum over retrievers r of  1 / (k + rank_r(d))
    Uses only ranks, so it needs no score calibration between a cosine
    similarity in [-1, 1] and an unbounded BM25 score. This is the default.

``weighted``
    Min-max normalises each retriever's scores over the candidate pool, then
    takes a convex combination. More expressive, but the normalisation is
    computed per query over a truncated candidate list, so a query where one
    retriever returns a single weak candidate can have that candidate promoted
    to a normalised score of 1.0. That instability is why RRF is the default,
    and the comparison is measured in HYBRID_RETRIEVAL.md.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from typing import Literal, Sequence

import numpy as np

from .bm25 import BM25Index
from .config import Config
from .embeddings import DenseEncoder
from .store import MetadataStore
from .vectorindex import VectorIndex

log = logging.getLogger(__name__)

Method = Literal["dense", "bm25", "hybrid"]


@dataclasses.dataclass
class Hit:
    chunk_id: str
    score: float
    rank: int
    citation: str = ""
    doc_id: str = ""
    rfc_number: int = 0
    section_number: str = ""
    section_title: str = ""
    doc_title: str = ""
    text: str = ""
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None

    @property
    def evidence_key(self) -> tuple[str, str]:
        """The (document, section) pair a citation resolves to."""
        return (self.doc_id, self.section_number)


@dataclasses.dataclass
class RetrievalTiming:
    embed_ms: float = 0.0
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    fuse_ms: float = 0.0
    rerank_ms: float = 0.0
    hydrate_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (self.embed_ms + self.dense_ms + self.bm25_ms
                + self.fuse_ms + self.rerank_ms + self.hydrate_ms)

    def to_dict(self) -> dict:
        d = {k: round(v, 3) for k, v in dataclasses.asdict(self).items()}
        d["total_ms"] = round(self.total_ms, 3)
        return d


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60,
                           weights: Sequence[float] | None = None) -> dict[str, float]:
    weights = weights or [1.0] * len(rankings)
    out: dict[str, float] = {}
    for w, ranking in zip(weights, rankings):
        for rank, doc in enumerate(ranking, start=1):
            out[doc] = out.get(doc, 0.0) + w / (k + rank)
    return out


def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {d: 1.0 for d in scores}
    return {d: (v - lo) / (hi - lo) for d, v in scores.items()}


def weighted_fusion(dense: dict[str, float], lexical: dict[str, float],
                    dense_weight: float = 0.5) -> dict[str, float]:
    dn, ln = _minmax(dense), _minmax(lexical)
    out: dict[str, float] = {}
    for d in set(dn) | set(ln):
        out[d] = dense_weight * dn.get(d, 0.0) + (1.0 - dense_weight) * ln.get(d, 0.0)
    return out


class Retriever:
    """Loads a persisted index and serves dense / BM25 / hybrid retrieval."""

    def __init__(self, cfg: Config, encoder: DenseEncoder | None = None,
                 reranker=None, store: MetadataStore | None = None):
        self.cfg = cfg
        self.encoder = encoder or DenseEncoder(cfg.embedding)
        self.store = store or MetadataStore(cfg.paths.db_path)
        self.vectors = VectorIndex.load(cfg.paths.index_dir)
        self.bm25 = BM25Index.load(cfg.paths.index_dir / "bm25.pkl")
        self._reranker = reranker
        if len(self.vectors.ids) != self.bm25.n_docs:
            log.warning("index size mismatch: %d vectors vs %d bm25 docs",
                        len(self.vectors.ids), self.bm25.n_docs)

    def warmup(self) -> "Retriever":
        """Force every lazy model load and one full pass through the pipeline.

        Model loading dominates the first query (tens of seconds on a cold
        process), so any latency measurement that does not warm up first is
        measuring the loader, not the system.
        """
        self.encoder.load()
        self.encoder.encode_queries(["warmup"])
        if self.cfg.rerank.enabled:
            rr = self._get_reranker()
            rr.load()
            rr.score_pairs("warmup", ["warmup passage"])
        self.bm25.search("warmup", 5)
        return self

    # -- component retrievers ---------------------------------------------
    def dense_search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        q = self.encoder.encode_queries([query])[0]
        return self.vectors.search(q, top_k)

    def bm25_search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        return self.bm25.search(query, top_k)

    # -- unified entry point ----------------------------------------------
    def retrieve(self, query: str, *, method: Method = "hybrid", top_k: int | None = None,
                 rerank: bool | None = None, candidate_depth: int | None = None,
                 rerank_top_n: int | None = None,
                 rfc_filter: Sequence[int] | None = None,
                 timing: RetrievalTiming | None = None) -> list[Hit]:
        top_k = top_k or self.cfg.top_k
        depth = candidate_depth or self.cfg.hybrid.candidate_depth
        do_rerank = self.cfg.rerank.enabled if rerank is None else rerank
        t = timing or RetrievalTiming()

        if not query or not query.strip():
            return []

        # A reranker can only reorder what it is given, so widen the candidate
        # pool when reranking is on.
        pool = max(depth, self.cfg.rerank.input_top_k) if do_rerank else max(depth, top_k)

        dense_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}
        dense_order: list[str] = []
        bm25_order: list[str] = []

        if method in ("dense", "hybrid"):
            t0 = time.perf_counter()
            qv = self.encoder.encode_queries([query])[0]
            t.embed_ms += (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            res = self.vectors.search(qv, pool)
            t.dense_ms += (time.perf_counter() - t0) * 1000
            dense_scores = dict(res)
            dense_order = [d for d, _ in res]

        if method in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            res = self.bm25.search(query, pool)
            t.bm25_ms += (time.perf_counter() - t0) * 1000
            bm25_scores = dict(res)
            bm25_order = [d for d, _ in res]

        t0 = time.perf_counter()
        if method == "dense":
            fused = dense_scores
        elif method == "bm25":
            fused = bm25_scores
        elif self.cfg.hybrid.method == "weighted":
            fused = weighted_fusion(dense_scores, bm25_scores, self.cfg.hybrid.dense_weight)
        else:
            fused = reciprocal_rank_fusion([dense_order, bm25_order],
                                           k=self.cfg.hybrid.rrf_k)
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        t.fuse_ms += (time.perf_counter() - t0) * 1000

        dense_rank = {d: i + 1 for i, d in enumerate(dense_order)}
        bm25_rank = {d: i + 1 for i, d in enumerate(bm25_order)}

        keep = ordered[: pool] if do_rerank else ordered[: top_k]
        hits = [Hit(chunk_id=cid, score=float(sc), rank=i + 1,
                    dense_rank=dense_rank.get(cid), bm25_rank=bm25_rank.get(cid),
                    dense_score=dense_scores.get(cid), bm25_score=bm25_scores.get(cid))
                for i, (cid, sc) in enumerate(keep)]

        t0 = time.perf_counter()
        self._hydrate(hits)
        t.hydrate_ms += (time.perf_counter() - t0) * 1000

        if rfc_filter:
            allowed = set(int(x) for x in rfc_filter)
            hits = [h for h in hits if h.rfc_number in allowed]

        if do_rerank and hits:
            reranker = self._get_reranker()
            if reranker is not None:
                t0 = time.perf_counter()
                n = rerank_top_n or self.cfg.rerank.output_top_n
                hits = reranker.rerank(query, hits, top_n=max(n, top_k))
                t.rerank_ms += (time.perf_counter() - t0) * 1000

        hits = hits[: top_k]
        for i, h in enumerate(hits, start=1):
            h.rank = i
        return hits

    # -- helpers -----------------------------------------------------------
    def _hydrate(self, hits: list[Hit]) -> None:
        rows = self.store.get_chunks([h.chunk_id for h in hits])
        for h in hits:
            r = rows.get(h.chunk_id)
            if not r:
                continue
            h.citation = r["citation"]
            h.doc_id = r["doc_id"]
            h.rfc_number = r["rfc_number"] or 0
            h.section_number = r["section_number"] or ""
            h.section_title = r["section_title"] or ""
            h.doc_title = r["doc_title"] or ""
            h.text = r["text"]

    def _get_reranker(self):
        """Lazily construct the cross-encoder.

        Note that this does NOT gate on ``cfg.rerank.enabled``. That flag is the
        *default* for a request, not a capability switch: callers can pass
        ``rerank=True`` per request even though reranking is off by default
        (which it is, per RERANKING.md). Gating construction on the default
        silently turned the per-request override into a no-op.
        """
        if self._reranker is None:
            from .rerank import CrossEncoderReranker
            self._reranker = CrossEncoderReranker(self.cfg.rerank)
        return self._reranker

    def close(self) -> None:
        self.store.close()

    def stats(self) -> dict:
        return {"vectors": self.vectors.stats(), "bm25": self.bm25.stats(),
                "chunks": self.store.chunk_count(),
                "documents": len(self.store.list_documents()),
                "index_meta": self.store.all_meta()}
