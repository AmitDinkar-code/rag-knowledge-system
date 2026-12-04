"""Pin the in-repo BM25 against the independent ``rank_bm25`` package.

``rank_bm25.BM25Okapi`` uses a different IDF variant to ours: it computes
``log(N - n + 0.5) - log(n + 0.5)`` and floors negative values at
``epsilon * average_idf``, whereas we use the non-negative variant
``log(1 + (N - n + 0.5) / (n + 0.5))``. Comparing raw scores across the two
IDFs would prove nothing, so the comparison is split:

1. The term-frequency / length-normalisation core is compared exactly by
   injecting our IDF table into the reference implementation.
2. Our IDF is compared against an independently written closed form.
3. Top-k rankings are compared on the real RFC corpus.
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from ragkb.bm25 import BM25Index
from ragkb.config import BM25Config
from ragkb.text import tokenize

rank_bm25 = pytest.importorskip("rank_bm25", reason="reference implementation needed")

CORPUS_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "corpus"

QUERIES = [
    "what does the 429 status code mean",
    "cache-control no-store directive",
    "authorization code grant with PKCE",
    "JSON web token signature validation",
    "HTTP/2 HPACK dynamic table size",
    "MUST NOT requirement level key words",
    "cookie SameSite attribute",
    "origin server conditional request etag",
]


def _load_chunks(limit: int = 900) -> tuple[list[str], list[str]]:
    from ragkb.chunking import chunk_document
    from ragkb.config import ChunkConfig
    from ragkb.parsing import parse_rfc

    ids: list[str] = []
    texts: list[str] = []
    cfg = ChunkConfig()
    for path in sorted(CORPUS_DIR.glob("*.txt")):
        doc = parse_rfc(path.read_text(encoding="utf-8", errors="replace"), str(path))
        for c in chunk_document(doc, cfg):
            ids.append(c.chunk_id)
            texts.append(c.text)
            if len(ids) >= limit:
                return ids, texts
    return ids, texts


@pytest.fixture(scope="module")
def corpus():
    if not CORPUS_DIR.exists() or not any(CORPUS_DIR.glob("*.txt")):
        pytest.skip("corpus not fetched; run scripts/fetch_corpus.py")
    return _load_chunks()


@pytest.fixture(scope="module")
def indexes(corpus):
    ids, texts = corpus
    cfg = BM25Config(k1=1.2, b=0.75, use_stemming=True)
    mine = BM25Index(cfg, expand_compounds=True).fit(ids, texts)
    tokenized = [tokenize(t, stem=True, expand_compounds=True) for t in texts]
    ref = rank_bm25.BM25Okapi(tokenized, k1=cfg.k1, b=cfg.b)
    return mine, ref, ids, texts


def test_corpus_is_non_trivial(corpus):
    ids, texts = corpus
    assert len(ids) >= 500, "the comparison needs a realistic collection size"
    assert len(set(ids)) == len(ids), "chunk ids must be unique"


def test_collection_statistics_match_reference(indexes):
    mine, ref, ids, _ = indexes
    assert mine.n_docs == ref.corpus_size
    assert mine.avgdl == pytest.approx(ref.avgdl, rel=1e-9)
    np.testing.assert_allclose(mine.doc_len, np.array(ref.doc_len, dtype=np.float32),
                               rtol=0, atol=0)


def test_idf_matches_independent_closed_form(indexes):
    mine, ref, _, _ = indexes
    n = mine.n_docs
    checked = 0
    for term, (docs, _tf) in mine.postings.items():
        df = len(docs)
        expected = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
        assert mine.idf[term] == pytest.approx(expected, rel=1e-12), term
        checked += 1
    assert checked > 2000, "expected a substantial vocabulary"


def test_document_frequencies_match_reference(indexes):
    """Our postings lists must agree with the reference's own term counts."""
    mine, ref, _, texts = indexes
    from collections import Counter
    df = Counter()
    for t in texts:
        df.update(set(tokenize(t, stem=True, expand_compounds=True)))
    assert len(mine.postings) == len(df)
    for term, (docs, _tf) in mine.postings.items():
        assert len(docs) == df[term], term
        assert len(set(docs.tolist())) == len(docs), f"duplicate posting for {term}"


def test_idf_is_never_negative(indexes):
    """The non-negative variant must never penalise a document for a match."""
    mine, _, _, _ = indexes
    assert min(mine.idf.values()) >= 0.0


def test_scoring_core_matches_reference_exactly(indexes):
    """With IDF held equal, our TF and length normalisation must match exactly."""
    mine, ref, _ids, _ = indexes
    ref.idf = dict(mine.idf)  # inject our IDF table into the reference
    for q in QUERIES:
        toks = tokenize(q, stem=True, expand_compounds=True)
        expected = np.asarray(ref.get_scores(toks), dtype=np.float64)
        actual = mine.score_all(q).astype(np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5,
                                   err_msg=f"score mismatch for query {q!r}")


def test_topk_ranking_matches_reference(indexes):
    mine, ref, ids, _ = indexes
    ref.idf = dict(mine.idf)
    for q in QUERIES:
        toks = tokenize(q, stem=True, expand_compounds=True)
        ref_scores = np.asarray(ref.get_scores(toks))
        ref_top = [ids[i] for i in np.argsort(-ref_scores, kind="stable")[:10]
                   if ref_scores[i] > 0]
        mine_top = [d for d, _ in mine.search(q, 10)]
        assert mine_top == ref_top, f"ranking diverged for {q!r}"


def test_empty_and_unknown_queries_are_safe(indexes):
    mine, _, _, _ = indexes
    assert mine.search("", 5) == []
    assert mine.search("zzzqqxnonexistenttokenzzz", 5) == []
    assert mine.score_all("").shape == (mine.n_docs,)


def test_persistence_roundtrip(indexes, tmp_path):
    mine, _, _, _ = indexes
    p = tmp_path / "bm25.pkl"
    mine.save(p)
    loaded = BM25Index.load(p)
    assert loaded.n_docs == mine.n_docs
    assert loaded.stats() == mine.stats()
    for q in QUERIES[:3]:
        assert loaded.search(q, 10) == mine.search(q, 10)


def test_empty_collection_is_handled():
    ix = BM25Index().fit([], [])
    assert ix.search("anything", 5) == []
    assert ix.stats()["documents"] == 0
