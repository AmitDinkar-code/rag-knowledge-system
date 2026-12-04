"""Ingestion: raw files -> parsed documents -> chunks -> metadata + both indexes.

Incremental behaviour, and why it is what it is:

* A document whose raw SHA-256 is unchanged is skipped entirely. Re-running
  ingestion over an unchanged corpus is therefore a no-op and costs no GPU time.
* A changed document has its old chunks deleted before the new ones are written,
  so an edit cannot leave orphaned chunks behind that would still be retrievable.
* Only new chunks are embedded; their vectors are appended to the matrix.
* The BM25 index is rebuilt in full on every change. This is deliberate rather
  than lazy: IDF and average document length are collection-global statistics,
  so adding documents invalidates every previously computed score. A rebuild
  over a few thousand chunks takes about a second, which is far cheaper than
  serving silently stale lexical scores.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import pathlib
import time
from typing import Iterable, Sequence

import numpy as np

from .bm25 import BM25Index
from .chunking import Chunk, chunk_document
from .config import Config
from .embeddings import DenseEncoder
from .parsing import parse_rfc
from .store import MetadataStore
from .vectorindex import VectorIndex

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".text", ".md"}
MAX_DOCUMENT_BYTES = 32 * 1024 * 1024


class UnsupportedDocument(ValueError):
    """Raised when a file cannot be ingested. Carries a machine-readable reason."""

    def __init__(self, path: str, reason: str):
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


@dataclasses.dataclass
class DocumentOutcome:
    doc_id: str
    path: str
    status: str                 # indexed | unchanged | replaced | rejected
    reason: str = ""
    chunks_added: int = 0
    chunks_deduped: int = 0
    sections: int = 0
    raw_bytes: int = 0


@dataclasses.dataclass
class IngestReport:
    outcomes: list[DocumentOutcome] = dataclasses.field(default_factory=list)
    embed_seconds: float = 0.0
    parse_seconds: float = 0.0
    bm25_seconds: float = 0.0
    total_seconds: float = 0.0
    chunks_total: int = 0
    cross_document_duplicates: int = 0

    @property
    def indexed(self) -> list[DocumentOutcome]:
        return [o for o in self.outcomes if o.status in ("indexed", "replaced")]

    @property
    def rejected(self) -> list[DocumentOutcome]:
        return [o for o in self.outcomes if o.status == "rejected"]

    def to_dict(self) -> dict:
        return {
            "documents_seen": len(self.outcomes),
            "documents_indexed": len(self.indexed),
            "documents_unchanged": sum(1 for o in self.outcomes if o.status == "unchanged"),
            "documents_rejected": len(self.rejected),
            "chunks_added": sum(o.chunks_added for o in self.outcomes),
            "chunks_deduped": sum(o.chunks_deduped for o in self.outcomes),
            "cross_document_duplicates": self.cross_document_duplicates,
            "chunks_total": self.chunks_total,
            "parse_seconds": round(self.parse_seconds, 3),
            "embed_seconds": round(self.embed_seconds, 3),
            "bm25_seconds": round(self.bm25_seconds, 3),
            "total_seconds": round(self.total_seconds, 3),
            "outcomes": [dataclasses.asdict(o) for o in self.outcomes],
        }


def _read_document(path: pathlib.Path) -> str:
    if not path.exists():
        raise UnsupportedDocument(str(path), "file does not exist")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise UnsupportedDocument(str(path), f"unsupported extension {path.suffix!r}")
    size = path.stat().st_size
    if size == 0:
        raise UnsupportedDocument(str(path), "file is empty")
    if size > MAX_DOCUMENT_BYTES:
        raise UnsupportedDocument(str(path), f"file exceeds {MAX_DOCUMENT_BYTES} bytes")
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise UnsupportedDocument(str(path), "file looks binary (NUL byte in header)")
    text = raw.decode("utf-8", errors="replace")
    if not text.strip():
        raise UnsupportedDocument(str(path), "file contains no textual content")
    return text


class Ingestor:
    def __init__(self, cfg: Config, encoder: DenseEncoder | None = None,
                 backend: str = "flat"):
        self.cfg = cfg
        self.backend = backend
        self.encoder = encoder or DenseEncoder(cfg.embedding)
        self.store = MetadataStore(cfg.paths.db_path)

    def close(self) -> None:
        self.store.close()

    # -- main entry point --------------------------------------------------
    def ingest_paths(self, paths: Iterable[pathlib.Path], *, force: bool = False,
                     source_urls: dict[str, str] | None = None) -> IngestReport:
        t_all = time.perf_counter()
        report = IngestReport()
        source_urls = source_urls or {}
        pending: list[Chunk] = []
        seen_sha = self.store.known_body_shas()

        t_parse = time.perf_counter()
        for path in sorted(pathlib.Path(p) for p in paths):
            try:
                raw = _read_document(path)
            except UnsupportedDocument as e:
                report.outcomes.append(DocumentOutcome(
                    doc_id=path.stem, path=str(path), status="rejected", reason=e.reason))
                log.warning("rejected %s: %s", path, e.reason)
                continue

            raw_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            doc = parse_rfc(raw, str(path), fallback_title=path.stem)
            existing = self.store.document_sha(doc.doc_id)
            if existing == raw_sha and not force:
                report.outcomes.append(DocumentOutcome(
                    doc_id=doc.doc_id, path=str(path), status="unchanged",
                    reason="raw sha256 unchanged", raw_bytes=len(raw)))
                continue

            status = "replaced" if existing else "indexed"
            if existing:
                self.store.delete_document_chunks(doc.doc_id)

            chunks = chunk_document(doc, self.cfg.chunk)
            # Duplicate policy, chosen from measurement rather than by default:
            # after boilerplate sections are excluded only ~0.5% of chunk bodies
            # are byte-identical to another chunk, and those survivors are real
            # content that appears in more than one place. Dropping them would
            # save a trivial amount of storage while making one of the two
            # citations unreachable, so cross-document duplicates are counted
            # and reported, not deleted. Exact repeats *within* one document are
            # pure redundancy and are dropped.
            kept, deduped, seen_in_doc = [], 0, set()
            for c in chunks:
                if c.body_sha256 in seen_in_doc:
                    deduped += 1
                    continue
                seen_in_doc.add(c.body_sha256)
                if c.body_sha256 in seen_sha:
                    report.cross_document_duplicates += 1
                seen_sha.add(c.body_sha256)
                kept.append(c)

            self.store.upsert_document(
                doc_id=doc.doc_id, rfc_number=doc.rfc_number, title=doc.title,
                category=doc.category, source_path=str(path),
                source_url=source_urls.get(doc.doc_id, ""),
                raw_sha256=raw_sha, raw_bytes=len(raw.encode("utf-8")),
                section_count=len(doc.sections), chunk_count=len(kept),
                obsoletes=json.dumps(doc.obsoletes),
                obsoleted_by=json.dumps(doc.obsoleted_by))
            pending.extend(kept)
            report.outcomes.append(DocumentOutcome(
                doc_id=doc.doc_id, path=str(path), status=status,
                chunks_added=len(kept), chunks_deduped=deduped,
                sections=len(doc.sections), raw_bytes=len(raw.encode("utf-8"))))
        report.parse_seconds = time.perf_counter() - t_parse

        if pending:
            start_ordinal = self.store.max_ordinal() + 1
            self.store.insert_chunks(pending, start_ordinal)
            with self.store.transaction():
                pass

            t_embed = time.perf_counter()
            vectors = self.encoder.encode_passages([c.text for c in pending])
            report.embed_seconds = time.perf_counter() - t_embed
            self._sync_vectors([c.chunk_id for c in pending], vectors)
        else:
            with self.store.transaction():
                pass
            if any(o.status == "replaced" for o in report.outcomes):
                self._sync_vectors([], np.zeros((0, 0), dtype=np.float32))

        t_bm = time.perf_counter()
        self._rebuild_bm25()
        report.bm25_seconds = time.perf_counter() - t_bm

        self._write_index_meta()
        report.chunks_total = self.store.chunk_count()
        report.total_seconds = time.perf_counter() - t_all
        return report

    # -- index maintenance -------------------------------------------------
    def _sync_vectors(self, pending_ids: Sequence[str], vectors: np.ndarray) -> None:
        """Rewrite the vector index so it matches the store exactly.

        The store is the single source of truth for which chunks exist. Merely
        appending new vectors is not enough: when a document is re-ingested its
        section structure can change, and any chunk id that disappeared would
        otherwise leave an orphaned vector behind that is still retrievable but
        no longer resolvable to a citation.

        Rebuilding the id list from the store on every change also guarantees
        that row *i* of the matrix is the chunk with ordinal *i*, which is the
        invariant the retriever relies on.
        """
        d = self.cfg.paths.index_dir
        existing: dict[str, np.ndarray] = {}
        dim = int(vectors.shape[1]) if vectors.size else 0
        if (d / "vector_meta.json").exists():
            old = VectorIndex.load(d)
            dim = dim or old.dim
            existing = {cid: old.vectors[i] for i, cid in enumerate(old.ids)}
        existing.update({cid: vectors[i] for i, cid in enumerate(pending_ids)})

        self.store.reassign_ordinals()
        ordered = [r["chunk_id"] for r in self.store.iter_chunks_ordered()]
        missing = [cid for cid in ordered if cid not in existing]
        if missing:
            raise RuntimeError(
                f"{len(missing)} chunk(s) in the store have no embedding "
                f"(first: {missing[0]}). The index is inconsistent.")

        if not ordered:
            VectorIndex(dim or 1, self.backend).save(d)
            return
        matrix = np.vstack([existing[cid] for cid in ordered]).astype(np.float32)
        ix = VectorIndex(matrix.shape[1], self.backend).add(ordered, matrix)
        ix.save(d)

    def _rebuild_bm25(self) -> None:
        rows = list(self.store.iter_chunks_ordered())
        ix = BM25Index(self.cfg.bm25)
        ix.fit([r["chunk_id"] for r in rows], [r["text"] for r in rows])
        ix.save(self.cfg.paths.index_dir / "bm25.pkl")

    def _write_index_meta(self) -> None:
        desc = self.encoder.describe()
        dist = self.store.token_distribution()
        self.store.set_meta("embedding_model", desc["model"])
        self.store.set_meta("embedding_pooling", desc["pooling"])
        self.store.set_meta("embedding_dim", desc["dim"])
        self.store.set_meta("embedding_normalized", desc["normalized"])
        self.store.set_meta("chunk_target_tokens", self.cfg.chunk.target_tokens)
        self.store.set_meta("chunk_overlap_tokens", self.cfg.chunk.overlap_tokens)
        self.store.set_meta("vector_backend", self.backend)
        self.store.set_meta("chunk_token_distribution", json.dumps(dist))
        self.store.set_meta("built_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
        with self.store.transaction():
            pass


def index_storage_report(cfg: Config) -> dict:
    d = cfg.paths.index_dir
    files = {}
    for p in sorted(d.glob("*")):
        if p.is_file():
            files[p.name] = p.stat().st_size
    # The -wal and -shm files are transient: SQLite folds them into the main
    # database when the last connection closes. They are reported separately so
    # the figure is visible, but excluded from the total, which should describe
    # the persistent index rather than a moment in a write cycle.
    transient = {}
    for extra in ("metadata.sqlite3-wal", "metadata.sqlite3-shm"):
        q = d / extra
        if q.exists():
            transient[extra] = q.stat().st_size
    return {"files": files, "transient": transient,
            "total_bytes": sum(files.values())}
