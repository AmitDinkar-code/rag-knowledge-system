"""Section-aware chunking.

Design decision: chunks never cross a section boundary. Retrieval is only
useful here if a citation points at exactly one RFC section, and a chunk that
straddles "9.3.1. GET" and "9.3.2. HEAD" cannot be cited honestly. The cost is
a tail of short chunks, which we mitigate by merging runts forward within the
same section only.

Token counting uses whitespace tokens, not model sub-word tokens, because the
chunker must stay model-independent: the same chunk store is embedded by two
different encoders during the Phase 2 sweep. ``max_tokens`` is set well below
the 512 sub-word encoder window so the conversion factor (~1.3 sub-word tokens
per whitespace token on RFC prose) never truncates a chunk silently.
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
from typing import Iterable, Iterator

from .config import ChunkConfig
from .parsing import ParsedDocument, Section, iter_content_sections

_PARA_SPLIT_RE = re.compile(r"\n\s*\n")
_WS_RE = re.compile(r"\s+")


@dataclasses.dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    rfc_number: int
    doc_title: str
    section_number: str
    section_title: str
    section_path: str
    chunk_index: int          # position within its section
    text: str
    token_count: int
    char_count: int
    content_sha256: str
    body_sha256: str
    citation: str             # "RFC 9110 §9.3.1"

    def to_row(self) -> dict:
        return dataclasses.asdict(self)


def count_tokens(text: str) -> int:
    return len([t for t in _WS_RE.split(text.strip()) if t])


def _split_paragraphs(text: str) -> list[str]:
    """Split into paragraphs, keeping indented blocks (ABNF, tables) intact."""
    parts = [p.rstrip() for p in _PARA_SPLIT_RE.split(text) if p.strip()]
    return parts


def _pack(paragraphs: list[str], cfg: ChunkConfig) -> list[str]:
    """Greedily pack paragraphs up to the target size, then overlap backwards."""
    units: list[str] = []
    for para in paragraphs:
        if count_tokens(para) <= cfg.max_tokens:
            units.append(para)
            continue
        # An oversized paragraph (long ABNF block or a wide table) is split on
        # line boundaries so we never cut through the middle of a line.
        buf: list[str] = []
        n = 0
        for line in para.split("\n"):
            lt = count_tokens(line)
            if n + lt > cfg.target_tokens and buf:
                units.append("\n".join(buf))
                buf, n = [], 0
            buf.append(line)
            n += lt
        if buf:
            units.append("\n".join(buf))

    chunks: list[str] = []
    buf: list[str] = []
    n = 0
    for unit in units:
        ut = count_tokens(unit)
        if n + ut > cfg.target_tokens and buf:
            chunks.append("\n\n".join(buf))
            # Build the overlap tail from the end of the emitted chunk.
            tail: list[str] = []
            tn = 0
            for prev in reversed(buf):
                pt = count_tokens(prev)
                if tn + pt > cfg.overlap_tokens:
                    break
                tail.insert(0, prev)
                tn += pt
            buf, n = list(tail), tn
        buf.append(unit)
        n += ut
    if buf:
        chunks.append("\n\n".join(buf))

    # Merge a trailing runt into its predecessor rather than emitting a chunk
    # too small to carry meaning.
    if len(chunks) > 1 and count_tokens(chunks[-1]) < cfg.min_tokens:
        chunks[-2] = chunks[-2] + "\n\n" + chunks[-1]
        chunks.pop()
    return chunks


def chunk_section(doc: ParsedDocument, sec: Section, cfg: ChunkConfig) -> Iterator[Chunk]:
    body = sec.text.strip()
    if not body:
        return
    # The section heading is prepended to every chunk of that section. This is
    # cheap context that measurably helps both BM25 (the heading terms are the
    # user's vocabulary) and the cross-encoder (it sees what the passage is about).
    heading = f"{doc.citation_prefix} - {sec.label}"
    for i, piece in enumerate(_pack(_split_paragraphs(body), cfg)):
        text = f"{heading}\n\n{piece}"
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        body_sha = hashlib.sha256(piece.encode("utf-8")).hexdigest()
        cite = (f"{doc.citation_prefix} §{sec.number}"
                if sec.number else f"{doc.citation_prefix} ({sec.title})")
        yield Chunk(
            chunk_id=f"{doc.doc_id}::{sec.number or sec.title.replace(' ', '_')}::{i}",
            doc_id=doc.doc_id,
            rfc_number=doc.rfc_number,
            doc_title=doc.title,
            section_number=sec.number,
            section_title=sec.title,
            section_path=sec.path,
            chunk_index=i,
            text=text,
            token_count=count_tokens(text),
            char_count=len(text),
            content_sha256=sha,
            body_sha256=body_sha,
            citation=cite,
        )


def chunk_document(doc: ParsedDocument, cfg: ChunkConfig) -> list[Chunk]:
    out: list[Chunk] = []
    for sec in iter_content_sections(doc):
        out.extend(chunk_section(doc, sec, cfg))
    return out


def chunk_stats(chunks: Iterable[Chunk]) -> dict:
    toks = sorted(c.token_count for c in chunks)
    if not toks:
        return {"count": 0}
    def pct(p: float) -> int:
        return toks[min(len(toks) - 1, int(p * (len(toks) - 1)))]
    return {
        "count": len(toks),
        "tokens_mean": round(sum(toks) / len(toks), 2),
        "tokens_min": toks[0],
        "tokens_p25": pct(0.25),
        "tokens_median": pct(0.5),
        "tokens_p75": pct(0.75),
        "tokens_p95": pct(0.95),
        "tokens_max": toks[-1],
        "tokens_total": sum(toks),
    }
