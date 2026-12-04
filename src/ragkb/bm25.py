"""Okapi BM25, implemented in-repo.

Scoring (Robertson & Walker), for query term q_i against document D:

    score(D, Q) = sum_i  IDF(q_i) * ( f(q_i,D) * (k1 + 1) ) /
                         ( f(q_i,D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(q_i) = ln( 1 + (N - n(q_i) + 0.5) / (n(q_i) + 0.5) )

The ``+1`` inside the logarithm is the standard non-negative IDF variant; it
prevents terms appearing in more than half the corpus from contributing a
negative score, which would otherwise let a document be penalised for
containing a query term. Correctness is pinned against the independent
``rank_bm25`` package in tests/test_bm25_reference.py.
"""
from __future__ import annotations

import math
import pathlib
import pickle
from collections import Counter
from typing import Sequence

import numpy as np

from .config import BM25Config
from .text import tokenize


class BM25Index:
    """An inverted index with BM25 scoring over a fixed document collection."""

    def __init__(self, cfg: BM25Config | None = None,
                 expand_compounds: bool | None = None):
        self.cfg = cfg or BM25Config()
        self.expand_compounds = (self.cfg.expand_compounds if expand_compounds is None
                                 else expand_compounds)
        self.doc_ids: list[str] = []
        self.doc_len = np.zeros(0, dtype=np.float32)
        self.avgdl = 0.0
        # term -> (doc index array, term frequency array)
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.idf: dict[str, float] = {}
        self.n_docs = 0

    # -- build -------------------------------------------------------------
    def _analyze(self, text: str) -> list[str]:
        return tokenize(text, stem=self.cfg.use_stemming,
                        min_length=self.cfg.min_token_length,
                        expand_compounds=self.expand_compounds)

    def fit(self, doc_ids: Sequence[str], texts: Sequence[str]) -> "BM25Index":
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts must be the same length")
        self.doc_ids = list(doc_ids)
        self.n_docs = len(texts)
        lengths = np.zeros(self.n_docs, dtype=np.float32)
        raw: dict[str, list[tuple[int, int]]] = {}
        for i, t in enumerate(texts):
            toks = self._analyze(t)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                raw.setdefault(term, []).append((i, tf))
        self.doc_len = lengths
        # Accumulate in float64: doc lengths are stored as float32 to keep the
        # array small, but a float32 mean loses precision on large collections.
        self.avgdl = float(lengths.astype(np.float64).mean()) if self.n_docs else 0.0
        self.postings = {
            term: (np.fromiter((d for d, _ in pl), dtype=np.int32, count=len(pl)),
                   np.fromiter((f for _, f in pl), dtype=np.float32, count=len(pl)))
            for term, pl in raw.items()
        }
        n = self.n_docs
        self.idf = {
            term: math.log(1.0 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, (docs, _) in self.postings.items()
        }
        return self

    # -- search ------------------------------------------------------------
    def score_all(self, query: str) -> np.ndarray:
        """Dense score vector over every document. Unmatched documents score 0."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        if self.n_docs == 0:
            return scores
        k1, b = self.cfg.k1, self.cfg.b
        denom_len = k1 * (1.0 - b + b * (self.doc_len.astype(np.float64) / (self.avgdl or 1.0)))
        for term in self._analyze(query):
            post = self.postings.get(term)
            if post is None:
                continue
            docs, tf = post
            scores[docs] += self.idf[term] * (tf * (k1 + 1.0)) / (tf + denom_len[docs])
        return scores

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        """Top-k by score, with ties broken deterministically by document index.

        ``argpartition`` alone is not enough: when several documents share the
        k-th score it selects an arbitrary member of that tied group, so the
        same query could return different results between runs or machines. The
        candidate set is therefore widened to include everything tied at the
        cut-off, then ordered by (-score, index) so the result is reproducible.
        """
        scores = self.score_all(query)
        if self.n_docs == 0:
            return []
        nonzero = np.flatnonzero(scores > 0.0)
        if nonzero.size == 0:
            return []
        k = min(top_k, nonzero.size)
        sub = scores[nonzero]
        part = nonzero[np.argpartition(-sub, k - 1)[:k]]
        cutoff = scores[part].min()
        cand = nonzero[scores[nonzero] >= cutoff]
        order = np.lexsort((cand, -scores[cand]))
        idx = cand[order][:k]
        return [(self.doc_ids[i], float(scores[i])) for i in idx]

    # -- persistence -------------------------------------------------------
    def save(self, path: pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "cfg": self.cfg, "expand_compounds": self.expand_compounds,
                "doc_ids": self.doc_ids, "doc_len": self.doc_len,
                "avgdl": self.avgdl, "postings": self.postings,
                "idf": self.idf, "n_docs": self.n_docs,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: pathlib.Path) -> "BM25Index":
        with open(path, "rb") as f:
            d = pickle.load(f)
        ix = cls(d["cfg"], d.get("expand_compounds", True))
        ix.doc_ids, ix.doc_len, ix.avgdl = d["doc_ids"], d["doc_len"], d["avgdl"]
        ix.postings, ix.idf, ix.n_docs = d["postings"], d["idf"], d["n_docs"]
        return ix

    def stats(self) -> dict:
        return {
            "documents": self.n_docs,
            "vocabulary": len(self.postings),
            "avg_doc_length_tokens": round(self.avgdl, 2),
            "postings_entries": int(sum(len(d) for d, _ in self.postings.values())),
            "k1": self.cfg.k1, "b": self.cfg.b,
            "stemming": self.cfg.use_stemming,
            "expand_compounds": self.expand_compounds,
        }
