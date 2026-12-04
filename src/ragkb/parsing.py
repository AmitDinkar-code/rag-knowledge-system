"""RFC parsing: turn raw RFC text into a clean, section-addressable document.

Two RFC text layouts exist in the corpus and both must be handled:

* Paginated (pre-2019, e.g. RFC 6749) -- form feeds, a running header line
  ``RFC 6749   OAuth 2.0   October 2012`` and a footer ``Hardt   Standards
  Track   [Page 7]``. These artefacts must be deleted or they pollute chunks
  and BM25 term statistics.
* Unpaginated (RFC 9110 and other v3-rendered documents) -- a UTF-8 BOM, no
  page furniture.

Section numbers are the citation unit for the whole system, so header detection
is deliberately conservative: a false positive splits a section and produces a
wrong citation, which is worse than a missed split.
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
from typing import Iterator

# "9.3.1.  GET" / "9.3.1 GET"  (numbered section heading at column 0)
_SECTION_RE = re.compile(r"^(?P<num>\d+(?:\.\d+)*)\.?[ \t]+(?P<title>\S.*?)[ \t]*$")
# "Appendix B.2.  Changes" / "Appendix A. ..."
_APPENDIX_RE = re.compile(
    r"^(?P<num>(?:Appendix[ \t]+)?[A-Z](?:\.\d+)*)\.[ \t]+(?P<title>\S.*?)[ \t]*$")
# Unnumbered front/back matter that still deserves to be its own section.
_NAMED_SECTIONS = (
    "Abstract", "Status of This Memo", "Status of this Memo",
    "Copyright Notice", "Table of Contents", "Acknowledgements",
    "Acknowledgments", "Author's Address", "Authors' Addresses",
    "Contributors", "Index",
)
_PAGE_FOOTER_RE = re.compile(r"^.*\[Page[ \t]+\d+\][ \t]*$")
_RUNNING_HEADER_RE = re.compile(r"^RFC[ \t]+\d+[ \t]{2,}.*\d{4}[ \t]*$")
_TOC_LINE_RE = re.compile(r"\.{4,}\s*\d+\s*$")   # dot leaders in a table of contents
_NUMERIC_ONLY_RE = re.compile(r"^\d+(?:\.\d+)*\.?$")
_RFC_NUM_RE = re.compile(r"^Request for Comments:[ \t]*(\d+)", re.M)
_OBSOLETES_RE = re.compile(r"^Obsoletes:[ \t]*([\d,\s]+)", re.M)
_OBSOLETED_BY_RE = re.compile(r"^Obsoleted by:[ \t]*([\d,\s]+)", re.M)
# The RFC header is a two-column layout; stop before the right-hand column.
_CATEGORY_RE = re.compile(r"^Category:[ \t]*(.+?)(?:[ \t]{2,}\S.*)?[ \t]*$", re.M)


@dataclasses.dataclass
class Section:
    """One addressable region of an RFC. The citation target."""

    number: str            # "9.3.1", "Appendix B", or "" for front matter
    title: str             # "GET"
    path: str              # "9. Methods > 9.3. Method Definitions > 9.3.1. GET"
    text: str
    start_line: int
    end_line: int
    is_toc: bool = False

    @property
    def label(self) -> str:
        return f"{self.number}. {self.title}" if self.number else self.title


@dataclasses.dataclass
class ParsedDocument:
    doc_id: str            # "rfc9110"
    rfc_number: int
    title: str
    category: str
    obsoletes: list[int]
    obsoleted_by: list[int]
    source_path: str
    raw_sha256: str
    clean_text: str
    sections: list[Section]

    @property
    def citation_prefix(self) -> str:
        return f"RFC {self.rfc_number}"


def _strip_page_furniture(text: str) -> list[str]:
    """Remove BOM, form feeds, page footers and running headers.

    Returns the surviving lines. Line numbers after this point refer to the
    cleaned document, which is what chunk offsets are recorded against.
    """
    text = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if "\f" in line:
            # The form feed ends a page. Drop the feed, the blank run that
            # follows and the running header that reopens the next page.
            line = line.replace("\f", "").strip()
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and _RUNNING_HEADER_RE.match(lines[j]):
                j += 1
            i = j
            if line:
                out.append(line)
            # Preserve the paragraph boundary the page break represented. Without
            # this, a heading that happens to start a new page follows a
            # non-blank line and fails the blank-line test in _looks_like_heading.
            out.append("")
            continue
        if _PAGE_FOOTER_RE.match(line) and line.strip():
            i += 1
            continue
        out.append(line.rstrip())
        i += 1
    return out


def _collapse_blank_runs(lines: list[str]) -> list[str]:
    out: list[str] = []
    blanks = 0
    for ln in lines:
        if ln.strip():
            blanks = 0
            out.append(ln)
        else:
            blanks += 1
            if blanks <= 1:
                out.append("")
    return out


def _looks_like_heading(line: str, prev_blank: bool) -> re.Match | None:
    """A heading starts at column 0, follows a blank line and is short.

    The blank-line requirement is what keeps numbered list items inside
    indented body text from being promoted to sections.
    """
    if not line or line[0].isspace() or not prev_blank:
        return None
    if _TOC_LINE_RE.search(line):
        return None
    if len(line) > 120:
        return None
    m = _SECTION_RE.match(line)
    if m:
        # Reject only a *purely* numeric title such as a stray version string.
        # A digit-initial title is legitimate and common: RFC 6585 numbers its
        # sections "4.  429 Too Many Requests", and rejecting those silently
        # loses every status-code definition in the document.
        if not _NUMERIC_ONLY_RE.match(m.group("title")):
            return m
        return None
    return _APPENDIX_RE.match(line)


def _extract_title(lines: list[str]) -> str:
    """Extract the centred RFC title.

    The header block is a two-column layout whose ``Obsoletes:``/``Updates:``
    lines may wrap, so scanning forwards for the first indented line is not
    reliable. The title is instead the centred block immediately preceding the
    first front-matter heading, so we anchor on that heading and walk back.
    """
    anchor = None
    for i, ln in enumerate(lines[:120]):
        if ln.strip() in ("Abstract", "Status of This Memo", "Status of this Memo"):
            anchor = i
            break
    if anchor is None:
        return ""
    j = anchor - 1
    while j >= 0 and not lines[j].strip():
        j -= 1
    parts: list[str] = []
    while j >= 0 and lines[j].strip() and lines[j].startswith(" " * 4):
        parts.append(lines[j].strip())
        j -= 1
    return " ".join(reversed(parts))


def parse_rfc(raw: str, source_path: str, fallback_title: str = "") -> ParsedDocument:
    """Parse one RFC into cleaned text plus an ordered list of sections."""
    raw_sha = hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()
    lines = _collapse_blank_runs(_strip_page_furniture(raw))

    head = "\n".join(lines[:80])
    m = _RFC_NUM_RE.search(head)
    rfc_number = int(m.group(1)) if m else -1
    cat = _CATEGORY_RE.search(head)
    category = cat.group(1).strip() if cat else "Unknown"

    def _nums(pattern) -> list[int]:
        mm = pattern.search(head)
        if not mm:
            return []
        return [int(x) for x in re.findall(r"\d+", mm.group(1))]

    title = _extract_title(lines) or fallback_title

    # --- section segmentation -------------------------------------------------
    boundaries: list[tuple[int, str, str]] = []
    prev_blank = True
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if not ln.startswith(" ") and stripped in _NAMED_SECTIONS and prev_blank:
            boundaries.append((i, "", stripped))
        else:
            hm = _looks_like_heading(ln, prev_blank)
            if hm:
                num = hm.group("num").replace("Appendix ", "Appendix ")
                boundaries.append((i, num, hm.group("title").strip()))
        prev_blank = not stripped

    sections: list[Section] = []
    if not boundaries:
        boundaries = [(0, "", "Document")]

    # Front matter before the first heading is still retrievable content.
    if boundaries[0][0] > 0:
        sections.append(Section("", "Front Matter", "Front Matter",
                                "\n".join(lines[: boundaries[0][0]]).strip(),
                                0, boundaries[0][0]))

    stack: list[tuple[str, str]] = []   # (number, title) of open ancestors
    for idx, (start, num, sec_title) in enumerate(boundaries):
        end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(lines)
        body = "\n".join(lines[start + 1: end]).strip("\n")
        # Some RFCs (notably RFC 2119) put the definition on the heading line
        # itself, separated by a column gap. Keep the short label as the title
        # and push the remainder into the body rather than losing it.
        gap = re.search(r"[ \t]{3,}", sec_title)
        if gap:
            body = (sec_title[gap.end():].strip() + "\n" + body).strip("\n")
            sec_title = sec_title[: gap.start()].strip()
        depth = num.count(".") + 1 if num and num[0].isdigit() else 1
        while len(stack) >= depth:
            stack.pop()
        stack.append((num, sec_title))
        path = " > ".join(f"{n}. {t}" if n else t for n, t in stack)
        is_toc = sec_title.lower().startswith("table of contents")
        sections.append(Section(num, sec_title, path, body, start, end, is_toc))

    clean_text = "\n".join(lines)
    doc_id = f"rfc{rfc_number}" if rfc_number > 0 else \
        source_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]

    return ParsedDocument(
        doc_id=doc_id,
        rfc_number=rfc_number,
        title=title,
        category=category,
        obsoletes=_nums(_OBSOLETES_RE),
        obsoleted_by=_nums(_OBSOLETED_BY_RE),
        source_path=source_path,
        raw_sha256=raw_sha,
        clean_text=clean_text,
        sections=sections,
    )


# Front/back matter that is legal or editorial boilerplate rather than
# technical content. Indexing it adds no answerable material, inflates the BM25
# collection statistics with text repeated verbatim across every RFC, and lets
# a retriever return a copyright notice as evidence. The RFC header block
# ("Front Matter") is deliberately *not* excluded: it carries the title,
# category and Obsoletes/Updates relationships, which are answerable facts.
BOILERPLATE_SECTIONS = frozenset({
    "table of contents", "copyright notice",
    "status of this memo", "status of this memo.",
    "author's address", "authors' addresses", "author's addresses",
    "authors' address", "contributors' addresses", "index",
})


def is_boilerplate(sec: Section) -> bool:
    return sec.is_toc or (not sec.number and sec.title.strip().lower() in BOILERPLATE_SECTIONS)


def iter_content_sections(doc: ParsedDocument) -> Iterator[Section]:
    """Sections worth indexing: skip boilerplate, the ToC and empty bodies."""
    for s in doc.sections:
        if is_boilerplate(s) or not s.text.strip():
            continue
        yield s
