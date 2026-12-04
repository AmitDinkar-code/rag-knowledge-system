"""Ingestion edge cases (check G3).

Each test corresponds to a documented failure mode in INGESTION.md. The tests
use a temporary index directory so they never touch the real corpus index.
"""
from __future__ import annotations

import pathlib
import shutil

import numpy as np
import pytest

from ragkb.chunking import chunk_document, count_tokens
from ragkb.config import ChunkConfig, Config
from ragkb.ingest import (MAX_DOCUMENT_BYTES, Ingestor, UnsupportedDocument,
                          _read_document)
from ragkb.parsing import parse_rfc, iter_content_sections

CORPUS = pathlib.Path(__file__).resolve().parents[1] / "data" / "corpus"


class FakeEncoder:
    """Deterministic stand-in for the real encoder.

    Ingestion tests are about parsing, chunking, dedup and persistence. Loading a
    real transformer would make them slow without testing anything extra, so the
    encoder contract (normalised float32 rows of a fixed width) is faked.
    """

    def __init__(self, dim: int = 16):
        self._dim = dim
        self.calls = 0
        self.total_texts = 0

    @property
    def dim(self) -> int:
        return self._dim

    def load(self):
        return self

    def encode_passages(self, texts):
        self.calls += 1
        self.total_texts += len(texts)
        rng = np.random.default_rng(abs(hash(tuple(texts))) % (2**32))
        v = rng.normal(size=(len(texts), self._dim)).astype(np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return (v / np.maximum(norms, 1e-9)).astype(np.float32)

    def encode_queries(self, texts):
        return self.encode_passages(texts)

    def describe(self):
        return {"model": "fake-encoder", "pooling": "mean", "normalized": True,
                "dim": self._dim, "max_seq_length": 128, "device": "cpu",
                "query_prefix": ""}


@pytest.fixture
def workspace(tmp_path):
    cfg = Config()
    cfg.paths.corpus_dir = tmp_path / "corpus"
    cfg.paths.index_dir = tmp_path / "index"
    cfg.paths.db_path = tmp_path / "index" / "metadata.sqlite3"
    cfg.paths.corpus_dir.mkdir(parents=True)
    cfg.paths.index_dir.mkdir(parents=True)
    return cfg


def write(cfg, name: str, text: str) -> pathlib.Path:
    p = cfg.paths.corpus_dir / name
    p.write_text(text, encoding="utf-8")
    return p


MINIMAL_RFC = """\
Network Working Group                                           A. Author
Request for Comments: 9999                                   Example Corp
Category: Standards Track                                    January 2024

                        A Minimal Example Document

Abstract

   This document exists to exercise the ingestion pipeline.

Status of This Memo

   This is an Internet Standards Track document.

Copyright Notice

   Copyright (c) 2024 IETF Trust.

1.  Introduction

   The first section introduces the subject matter of the document and
   provides enough prose to survive chunking without being merged away.

2.  Requirements

   The server MUST do the thing.  The client SHOULD do the other thing.
   These are separate requirements that appear in separate sentences.
"""


# -- unsupported and malformed inputs --------------------------------------
def test_empty_file_is_rejected(workspace):
    p = write(workspace, "empty.txt", "")
    with pytest.raises(UnsupportedDocument) as e:
        _read_document(p)
    assert "empty" in e.value.reason


def test_whitespace_only_file_is_rejected(workspace):
    p = write(workspace, "blank.txt", "   \n\n\t\n  ")
    with pytest.raises(UnsupportedDocument) as e:
        _read_document(p)
    assert "no textual content" in e.value.reason


def test_unsupported_extension_is_rejected(workspace):
    p = workspace.paths.corpus_dir / "image.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    with pytest.raises(UnsupportedDocument) as e:
        _read_document(p)
    assert "unsupported extension" in e.value.reason


def test_binary_content_with_text_extension_is_rejected(workspace):
    p = workspace.paths.corpus_dir / "fake.txt"
    p.write_bytes(b"PK\x03\x04\x00\x00binary\x00payload" + b"\x00" * 100)
    with pytest.raises(UnsupportedDocument) as e:
        _read_document(p)
    assert "binary" in e.value.reason


def test_missing_file_is_rejected(workspace):
    with pytest.raises(UnsupportedDocument):
        _read_document(workspace.paths.corpus_dir / "nope.txt")


def test_rejected_documents_do_not_abort_the_batch(workspace):
    good = write(workspace, "good.txt", MINIMAL_RFC)
    bad = write(workspace, "bad.txt", "")
    other = workspace.paths.corpus_dir / "x.bin"
    other.write_bytes(b"\x00\x01\x02")
    ing = Ingestor(workspace, FakeEncoder())
    try:
        report = ing.ingest_paths([good, bad, other])
    finally:
        ing.close()
    assert len(report.indexed) == 1
    assert len(report.rejected) == 2
    assert report.chunks_total > 0


def test_oversized_document_is_rejected(workspace, monkeypatch):
    p = write(workspace, "big.txt", "word " * 10)
    monkeypatch.setattr("ragkb.ingest.MAX_DOCUMENT_BYTES", 10)
    with pytest.raises(UnsupportedDocument) as e:
        _read_document(p)
    assert "exceeds" in e.value.reason


# -- content handling -------------------------------------------------------
def test_special_characters_survive_ingestion(workspace):
    text = MINIMAL_RFC + """
3.  Unicode Handling

   Values include em-dash, curly quotes, accents and symbols:
   naive cafe resume -- "quoted" 'single' 100% <tag> &amp; éèüñ
   Mathematical: ≤ ≥ ≠ ± ∞ and emoji \U0001f512 must not crash the tokeniser.
"""
    p = write(workspace, "uni.txt", text)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        ing.ingest_paths([p])
        rows = [r for r in ing.store.iter_chunks_ordered()
                if r["section_number"] == "3"]
        assert rows, "unicode section was not indexed"
        assert "∞" in rows[0]["text"]
        assert "\U0001f512" in rows[0]["text"]
    finally:
        ing.close()


def test_tables_and_indented_blocks_stay_intact(workspace):
    text = MINIMAL_RFC + """
4.  Parameter Table

   +----------------+---------+------------------------------+
   | Name           | Type    | Description                  |
   +----------------+---------+------------------------------+
   | max-age        | integer | Seconds a response is fresh  |
   | no-store       | flag    | Response must not be stored  |
   +----------------+---------+------------------------------+

   The table above defines the parameters used by this specification.
"""
    p = write(workspace, "table.txt", text)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        ing.ingest_paths([p])
        rows = [r for r in ing.store.iter_chunks_ordered()
                if r["section_number"] == "4"]
        assert rows
        body = "\n".join(r["text"] for r in rows)
        assert "max-age" in body and "no-store" in body
        # Row alignment must survive: the pipe layout is meaningful here.
        assert "|" in body and "+----" in body
    finally:
        ing.close()


def test_headers_and_metadata_are_preserved(workspace):
    p = write(workspace, "meta.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        ing.ingest_paths([p], source_urls={"rfc9999": "https://example.invalid/rfc9999"})
        doc = ing.store.get_document("rfc9999")
        assert doc is not None
        assert doc["rfc_number"] == 9999
        assert doc["title"] == "A Minimal Example Document"
        assert doc["category"] == "Standards Track"
        assert doc["source_url"] == "https://example.invalid/rfc9999"
        assert doc["raw_bytes"] == len(MINIMAL_RFC.encode("utf-8"))
        assert len(doc["raw_sha256"]) == 64
        rows = list(ing.store.iter_chunks_ordered())
        assert all(r["doc_title"] == "A Minimal Example Document" for r in rows)
        assert all(r["citation"].startswith("RFC 9999") for r in rows)
        assert all(r["section_path"] for r in rows)
    finally:
        ing.close()


def test_boilerplate_sections_are_not_indexed(workspace):
    p = write(workspace, "meta.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        ing.ingest_paths([p])
        titles = {r["section_title"] for r in ing.store.iter_chunks_ordered()}
        assert "Copyright Notice" not in titles
        assert "Status of This Memo" not in titles
        assert "Introduction" in titles
    finally:
        ing.close()


def test_very_long_document_is_chunked_within_limits(workspace):
    body = "\n\n".join(
        f"   Paragraph {i} contains enough words to be a meaningful unit of text "
        f"for the chunker to pack together with its neighbours in section one."
        for i in range(400))
    p = write(workspace, "long.txt", MINIMAL_RFC + "\n5.  Long Section\n\n" + body)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        report = ing.ingest_paths([p])
        rows = [r for r in ing.store.iter_chunks_ordered()
                if r["section_number"] == "5"]
        assert len(rows) > 20, "a very long section must be split into many chunks"
        cfg = ChunkConfig()
        assert max(r["token_count"] for r in rows) <= cfg.max_tokens
        assert report.chunks_total == len(list(ing.store.iter_chunks_ordered()))
    finally:
        ing.close()


def test_oversized_single_paragraph_is_split_on_line_boundaries(workspace):
    huge = "\n".join(f"   token{i} value{i} parameter{i} setting{i}" for i in range(400))
    p = write(workspace, "abnf.txt", MINIMAL_RFC + "\n6.  Grammar\n\n" + huge)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        ing.ingest_paths([p])
        rows = [r for r in ing.store.iter_chunks_ordered()
                if r["section_number"] == "6"]
        assert len(rows) > 1
        assert all(r["token_count"] <= ChunkConfig().max_tokens for r in rows)
    finally:
        ing.close()


# -- incremental behaviour --------------------------------------------------
def test_repeated_ingestion_is_a_noop(workspace):
    p = write(workspace, "meta.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        first = ing.ingest_paths([p])
        calls_after_first = ing.encoder.calls
        second = ing.ingest_paths([p])
        assert len(first.indexed) == 1
        assert len(second.indexed) == 0
        assert second.outcomes[0].status == "unchanged"
        assert second.chunks_total == first.chunks_total
        # Crucially, nothing was re-embedded.
        assert ing.encoder.calls == calls_after_first
        assert second.embed_seconds == 0.0
    finally:
        ing.close()


def test_changed_document_replaces_old_chunks(workspace):
    p = write(workspace, "meta.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        ing.ingest_paths([p])
        before = {r["chunk_id"] for r in ing.store.iter_chunks_ordered()}
        assert any("::2::" in c for c in before)

        p.write_text(MINIMAL_RFC.replace(
            "2.  Requirements\n\n   The server MUST do the thing.  The client SHOULD "
            "do the other thing.\n   These are separate requirements that appear in "
            "separate sentences.\n",
            "7.  Replacement Section\n\n   Entirely different prose replaces the "
            "requirements section so the old chunk identifiers must disappear.\n"),
            encoding="utf-8")
        report = ing.ingest_paths([p])
        after = {r["chunk_id"] for r in ing.store.iter_chunks_ordered()}
        assert report.outcomes[0].status == "replaced"
        assert not any("::2::" in c for c in after), "stale chunks survived a replace"
        assert any("::7::" in c for c in after)
        # The vector index must not retain orphaned rows either.
        from ragkb.vectorindex import VectorIndex
        ix = VectorIndex.load(workspace.paths.index_dir)
        assert set(ix.ids) == after
        assert ix.vectors.shape[0] == len(after)
    finally:
        ing.close()


def test_identical_documents_under_different_names_are_deduped(workspace):
    a = write(workspace, "a.txt", MINIMAL_RFC)
    b = write(workspace, "b.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        report = ing.ingest_paths([a, b])
        # Both files parse to the same doc_id (rfc9999); the second is a no-op.
        statuses = sorted(o.status for o in report.outcomes)
        assert statuses == ["indexed", "unchanged"]
        assert len(ing.store.list_documents()) == 1
    finally:
        ing.close()


def test_force_reingest_rebuilds_without_duplicating(workspace):
    p = write(workspace, "meta.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        first = ing.ingest_paths([p])
        forced = ing.ingest_paths([p], force=True)
        assert forced.outcomes[0].status == "replaced"
        assert forced.chunks_total == first.chunks_total
        ids = [r["chunk_id"] for r in ing.store.iter_chunks_ordered()]
        assert len(ids) == len(set(ids))
        from ragkb.vectorindex import VectorIndex
        ix = VectorIndex.load(workspace.paths.index_dir)
        assert len(ix.ids) == len(set(ix.ids)) == forced.chunks_total
    finally:
        ing.close()


def test_index_persists_and_reloads(workspace):
    p = write(workspace, "meta.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        report = ing.ingest_paths([p])
    finally:
        ing.close()
    from ragkb.bm25 import BM25Index
    from ragkb.store import MetadataStore
    from ragkb.vectorindex import VectorIndex
    ix = VectorIndex.load(workspace.paths.index_dir)
    bm = BM25Index.load(workspace.paths.index_dir / "bm25.pkl")
    store = MetadataStore(workspace.paths.db_path)
    try:
        assert len(ix.ids) == bm.n_docs == store.chunk_count() == report.chunks_total
        assert set(ix.ids) == set(bm.doc_ids)
        meta = store.all_meta()
        assert meta["embedding_model"] == "fake-encoder"
        assert int(meta["chunk_target_tokens"]) == ChunkConfig().target_tokens
    finally:
        store.close()


def test_ordinals_index_the_vector_matrix(workspace):
    p = write(workspace, "meta.txt", MINIMAL_RFC)
    ing = Ingestor(workspace, FakeEncoder())
    try:
        ing.ingest_paths([p])
        from ragkb.vectorindex import VectorIndex
        ix = VectorIndex.load(workspace.paths.index_dir)
        rows = list(ing.store.iter_chunks_ordered())
        assert [r["chunk_id"] for r in rows] == ix.ids
        assert [r["ordinal"] for r in rows] == list(range(len(rows)))
    finally:
        ing.close()


# -- parsing invariants on the real corpus ----------------------------------
@pytest.mark.skipif(not CORPUS.exists() or not any(CORPUS.glob("*.txt")),
                    reason="corpus not fetched")
def test_real_corpus_has_no_page_furniture():
    for path in sorted(CORPUS.glob("*.txt"))[:12]:
        doc = parse_rfc(path.read_text(encoding="utf-8", errors="replace"), str(path))
        assert "[Page " not in doc.clean_text, f"page footer survived in {path.name}"
        assert "\f" not in doc.clean_text, f"form feed survived in {path.name}"
        assert doc.rfc_number > 0, f"rfc number not parsed from {path.name}"
        assert doc.title, f"title not parsed from {path.name}"


@pytest.mark.skipif(not CORPUS.exists() or not (CORPUS / "rfc6585.txt").exists(),
                    reason="corpus not fetched")
def test_status_code_sections_are_detected():
    """Regression: digit-initial section titles were silently dropped."""
    doc = parse_rfc((CORPUS / "rfc6585.txt").read_text(encoding="utf-8"),
                    str(CORPUS / "rfc6585.txt"))
    numbers = {s.number for s in iter_content_sections(doc)}
    for expected in ("3", "4", "5", "6"):
        assert expected in numbers, f"section {expected} (a status code) was lost"
    titles = {s.number: s.title for s in iter_content_sections(doc)}
    assert titles["4"].startswith("429")


@pytest.mark.skipif(not CORPUS.exists() or not (CORPUS / "rfc9110.txt").exists(),
                    reason="corpus not fetched")
def test_chunks_never_cross_section_boundaries():
    doc = parse_rfc((CORPUS / "rfc9110.txt").read_text(encoding="utf-8"), "x")
    chunks = chunk_document(doc, ChunkConfig())
    by_section: dict[str, set] = {}
    for c in chunks:
        by_section.setdefault(c.chunk_id.rsplit("::", 1)[0], set()).add(c.section_number)
    assert all(len(v) == 1 for v in by_section.values())
    assert all(c.citation.startswith("RFC 9110") for c in chunks)
    assert all(count_tokens(c.text) == c.token_count for c in chunks)
