"""SQLite metadata store for documents and chunks.

SQLite rather than PostgreSQL: the metadata is a few thousand rows, the access
pattern is single-writer / many-reader, and an embedded database keeps the
whole system reproducible with one command and no running service. The schema
and queries are ordinary SQL, so the move to PostgreSQL is a connection-string
change plus the ``ON CONFLICT`` syntax, not a redesign.

Duplicate detection works at two levels:
  * document level -- the SHA-256 of the raw bytes, so re-ingesting an
    unchanged file is a no-op;
  * chunk level    -- the SHA-256 of the chunk text, so boilerplate repeated
    across RFCs (licence headers, IETF front matter) is stored once and
    embedded once.
"""
from __future__ import annotations

import contextlib
import pathlib
import sqlite3
import threading
from typing import Iterable, Iterator, Sequence

from .chunking import Chunk

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    rfc_number      INTEGER,
    title           TEXT NOT NULL,
    category        TEXT,
    source_path     TEXT NOT NULL,
    source_url      TEXT,
    raw_sha256      TEXT NOT NULL,
    raw_bytes       INTEGER NOT NULL,
    section_count   INTEGER NOT NULL,
    chunk_count     INTEGER NOT NULL,
    obsoletes       TEXT,
    obsoleted_by    TEXT,
    ingested_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    rfc_number      INTEGER,
    doc_title       TEXT,
    section_number  TEXT,
    section_title   TEXT,
    section_path    TEXT,
    chunk_index     INTEGER NOT NULL,
    text            TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    char_count      INTEGER NOT NULL,
    content_sha256  TEXT NOT NULL,
    body_sha256     TEXT NOT NULL,
    citation        TEXT NOT NULL,
    ordinal         INTEGER
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc      ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_sha      ON chunks(content_sha256);
CREATE INDEX IF NOT EXISTS idx_chunks_body     ON chunks(body_sha256);
CREATE INDEX IF NOT EXISTS idx_chunks_section  ON chunks(rfc_number, section_number);
CREATE INDEX IF NOT EXISTS idx_chunks_ordinal  ON chunks(ordinal);

CREATE TABLE IF NOT EXISTS index_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class MetadataStore:
    """Thread-safe SQLite access via one connection per thread.

    A single ``sqlite3.Connection`` opened with ``check_same_thread=False`` is
    *shareable* between threads but is **not** thread-safe: concurrent
    ``execute()`` calls interleave on the same cursor state. FastAPI runs sync
    endpoints in a threadpool, so under concurrent load that produced sporadic
    ``IndexError: tuple index out of range`` when two requests hydrated chunks at
    the same time. It appeared once in 480 requests during load testing — the
    kind of defect that never shows up in single-threaded tests.

    Each thread therefore gets its own connection to the same file. SQLite in WAL
    mode supports concurrent readers, so this is faster than serialising every
    query behind one lock, and correct.
    """

    def __init__(self, db_path: pathlib.Path):
        self.db_path = pathlib.Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._all_conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._connect()          # fail fast if the database is unusable

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # PRAGMA foreign_keys is per-connection, so the schema script (which is
        # idempotent) runs on every new connection.
        conn.executescript(SCHEMA)
        conn.commit()
        self._local.conn = conn
        with self._conns_lock:
            self._all_conns.append(conn)
        return conn

    @property
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        return conn if conn is not None else self._connect()

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        with self._conns_lock:
            conns, self._all_conns = self._all_conns, []
        for c in conns:
            with contextlib.suppress(Exception):
                c.close()
        self._local.conn = None

    def __enter__(self) -> "MetadataStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- documents ---------------------------------------------------------
    def document_sha(self, doc_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT raw_sha256 FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return row["raw_sha256"] if row else None

    def upsert_document(self, **kw) -> None:
        cols = ("doc_id", "rfc_number", "title", "category", "source_path", "source_url",
                "raw_sha256", "raw_bytes", "section_count", "chunk_count",
                "obsoletes", "obsoleted_by")
        placeholders = ", ".join("?" for _ in cols)
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c != "doc_id")
        self._conn.execute(
            f"INSERT INTO documents ({', '.join(cols)}) VALUES ({placeholders}) "
            f"ON CONFLICT(doc_id) DO UPDATE SET {updates}, ingested_at=datetime('now')",
            tuple(kw.get(c) for c in cols))

    def delete_document_chunks(self, doc_id: str) -> int:
        cur = self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        return cur.rowcount

    def get_document(self, doc_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict]:
        return [dict(r) for r in self._conn.execute(
            "SELECT * FROM documents ORDER BY rfc_number")]

    # -- chunks ------------------------------------------------------------
    def known_chunk_shas(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT DISTINCT content_sha256 FROM chunks")}

    def known_body_shas(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT DISTINCT body_sha256 FROM chunks")}

    def duplicate_body_groups(self) -> list[dict]:
        """Chunks whose body text is byte-identical to another chunk's."""
        rows = self._conn.execute(
            "SELECT body_sha256, COUNT(*) n, GROUP_CONCAT(citation, ' | ') cites "
            "FROM chunks GROUP BY body_sha256 HAVING n > 1 ORDER BY n DESC")
        return [{"body_sha256": r[0], "copies": r[1], "citations": r[2]} for r in rows]

    def insert_chunks(self, chunks: Sequence[Chunk], start_ordinal: int) -> int:
        rows = []
        for i, c in enumerate(chunks):
            rows.append((c.chunk_id, c.doc_id, c.rfc_number, c.doc_title,
                         c.section_number, c.section_title, c.section_path,
                         c.chunk_index, c.text, c.token_count, c.char_count,
                         c.content_sha256, c.body_sha256, c.citation, start_ordinal + i))
        self._conn.executemany(
            "INSERT OR REPLACE INTO chunks (chunk_id, doc_id, rfc_number, doc_title, "
            "section_number, section_title, section_path, chunk_index, text, "
            "token_count, char_count, content_sha256, body_sha256, citation, ordinal) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        return len(rows)

    def get_chunk(self, chunk_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return dict(row) if row else None

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, dict]:
        ids = list(chunk_ids)
        if not ids:
            return {}
        out: dict[str, dict] = {}
        for i in range(0, len(ids), 500):          # respect SQLite's parameter limit
            batch = ids[i: i + 500]
            q = f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(batch))})"
            for r in self._conn.execute(q, batch):
                out[r["chunk_id"]] = dict(r)
        return out

    def iter_chunks_ordered(self) -> Iterator[dict]:
        for r in self._conn.execute("SELECT * FROM chunks ORDER BY ordinal"):
            yield dict(r)

    def chunk_count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def max_ordinal(self) -> int:
        v = self._conn.execute("SELECT MAX(ordinal) FROM chunks").fetchone()[0]
        return -1 if v is None else int(v)

    def reassign_ordinals(self) -> None:
        """Compact ordinals to 0..n-1 so they index the vector matrix directly."""
        rows = self._conn.execute("SELECT chunk_id FROM chunks ORDER BY ordinal").fetchall()
        self._conn.executemany("UPDATE chunks SET ordinal = ? WHERE chunk_id = ?",
                               [(i, r["chunk_id"]) for i, r in enumerate(rows)])

    # -- index metadata ----------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO index_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def all_meta(self) -> dict:
        return {r["key"]: r["value"] for r in self._conn.execute("SELECT * FROM index_meta")}

    def token_distribution(self) -> dict:
        rows = [r[0] for r in self._conn.execute(
            "SELECT token_count FROM chunks ORDER BY token_count")]
        if not rows:
            return {"count": 0}
        def pct(p): return rows[min(len(rows) - 1, int(p * (len(rows) - 1)))]
        return {"count": len(rows), "mean": round(sum(rows) / len(rows), 2),
                "min": rows[0], "p25": pct(.25), "median": pct(.5),
                "p75": pct(.75), "p95": pct(.95), "max": rows[-1]}
