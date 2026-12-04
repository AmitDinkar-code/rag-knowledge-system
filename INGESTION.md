# INGESTION

How raw RFC text becomes citable, retrievable chunks — and what happens at each
of the edges that ingestion pipelines usually get wrong.

Reproduce everything below with:

```bash
python3 scripts/fetch_corpus.py
python3 scripts/build_index.py --rebuild
python3 scripts/verify/run_pytest.py tests/test_ingestion.py VERIFY_G3_PASS
```

## 1. Pipeline

```
file → read/validate → parse → section split → boilerplate filter
     → chunk (section-bounded) → dedup policy → SQLite → embed → vector + BM25
```

### 1.1 Read and validate

A file is rejected, with a machine-readable reason, when it is missing, empty,
whitespace-only, larger than 32 MB, has an unsupported extension, or contains a
NUL byte in its first 8 KB (a `.txt` file that is really a ZIP or a PNG). A
rejected file does **not** abort the batch: the remaining documents still index,
and the rejection is reported per document.

### 1.2 Parse

The corpus contains two RFC layouts and both must be handled:

| Layout | Example | Artefacts to remove |
|---|---|---|
| Paginated (pre-2019) | RFC 6749 | form feeds, `Hardt  Standards Track  [Page 7]` footers, `RFC 6749  OAuth 2.0  October 2012` running headers |
| Unpaginated (v3) | RFC 9110 | UTF-8 BOM |

Leaving page furniture in place would put a footer in the middle of a chunk and
add hundreds of spurious `page` tokens to the BM25 collection statistics.

Two parsing bugs were found and fixed during development; both are now
regression-tested:

1. **Digit-initial section titles were silently dropped.** A guard intended to
   reject numeric noise also rejected `4.  429 Too Many Requests`, so RFC 6585
   lost the definitions of 428, 429, 431 and 511 entirely — they were absorbed
   into the preceding section. The corpus-wide section count rose once fixed.
   Regression: `test_status_code_sections_are_detected`.
2. **Headings starting a new page were missed.** Heading detection requires a
   preceding blank line; stripping a page break removed that blank, so any
   heading that happened to open a page failed the test. The page break now
   emits a paragraph boundary in its place.

### 1.3 Section splitting and the citation contract

Sections are detected from numbered headings (`9.3.1.  GET`), appendix headings
(`Appendix B.  ...`) and a list of named front-matter headings. A parent heading
with no prose of its own (immediately followed by a subsection) is skipped;
its children carry the content and the full hierarchy is preserved in
`section_path`.

RFC 2119 puts the definition on the heading line itself
(`1.  MUST   This word, or the terms "REQUIRED"...`). A run of three or more
spaces in a heading title is treated as a column gap: the label becomes the
title and the remainder is pushed into the body, so nothing is lost.

### 1.4 Boilerplate exclusion

Copyright Notice, Status of This Memo, Author's Addresses, Table of Contents and
Index are excluded from the index. They are identical across documents, they
inflate the lexical collection statistics, and a retriever that returns a
copyright notice as evidence is returning noise. Excluding them removed 125
chunks and most exact duplicates.

The RFC header block ("Front Matter") is deliberately **kept**: it carries the
title, category and `Obsoletes`/`Updates` relationships, which are answerable
facts.

### 1.5 Chunking

Chunks never cross a section boundary. Paragraphs are packed greedily to a
target of 220 whitespace tokens with 40 tokens of backwards overlap; an
oversized paragraph (a long ABNF block or a wide table) is split on line
boundaries so a line is never cut in half; a trailing runt below 24 tokens is
merged into its predecessor.

Every chunk is prefixed with `RFC 9110 - 15.5.5. 404 Not Found`. This helps both
BM25 (heading terms are the user's vocabulary) and the cross-encoder, and is
stripped again before the text reaches the generator.

Token counts are whitespace tokens, not sub-word tokens, so the chunk store is
independent of which encoder embeds it — the same chunks were embedded by two
different models during the Phase 2 sweep.

### 1.6 Duplicate policy — decided by measurement

| Level | Behaviour |
|---|---|
| Document | A file whose raw SHA-256 is unchanged is skipped entirely. Nothing is re-embedded. |
| Chunk, same document | Byte-identical bodies are dropped (pure redundancy). **4 dropped** on this corpus. |
| Chunk, across documents | Counted and reported, **not** deleted. **11 found**. |

Cross-document duplicates are kept because deleting them saves a negligible
amount of storage while making one of the two citations unreachable. Citation
completeness is the product; storage is not the constraint.

### 1.7 Incremental behaviour

- Unchanged document → skipped, `embed_seconds == 0.0`.
- Changed document → old chunks deleted first, so no stale chunk survives.
- The vector matrix is **rebuilt from the store** on every change, not appended
  to. An earlier append-only implementation left orphaned vectors behind when a
  re-ingested document's section structure changed: still retrievable, no longer
  resolvable to a citation. A test caught it (`test_changed_document_replaces_old_chunks`).
- BM25 is rebuilt in full on every change, because IDF and average document
  length are collection-global and an append would serve stale scores. Cost:
  **0.79 s**.

## 2. Measured results

Environment: Apple M4, 16 GB, macOS (Darwin 27.0.0) arm64, Python 3.13.9,
torch 2.13.0, MPS.

| Statistic | Value |
|---|---|
| Documents indexed | 34 |
| Content sections | 1,924 |
| Chunks | 2,779 |
| Chunks dropped (intra-document duplicates) | 4 |
| Cross-document duplicates reported | 11 |
| Chunk tokens — mean / median | 135.5 / 139 |
| Chunk tokens — min / p25 / p75 / p95 / max | 8 / 77 / 196 / 223 / 466 |
| Chunks exceeding the 512-token ceiling | 0 |
| Parse time | 0.29 s |
| Embedding time (2,779 chunks, BGE-small, MPS) | 53.6 s |
| BM25 build time | 0.35 s |
| **Total index build** | **54.2 s** (54-74 s observed; wall time depends on machine load) |
| Re-run with no changes | 0 s embedding, ~8 s total |

### Storage

| Artefact | Size |
|---|---|
| `vectors.npy` (2,779 × 384 float32) | 4.27 MB |
| `metadata.sqlite3` | 5.17 MB |
| `bm25.pkl` | 2.68 MB |
| `vector_meta.json` | 0.06 MB |
| **Total (persistent)** | **12.17 MB** |

Raw corpus is 2.95 MB, so the index is roughly 4× the source text — dominated by
storing chunk text a second time in SQLite for citation rendering.

These sizes are measured **after** the store is closed. SQLite in WAL mode folds
the write-ahead log into the main database only when the last connection closes,
so a size taken before that reports whatever fraction happens to have been
checkpointed — 7 MB and 17 MB were both observed for the same index during
development. The `-wal` and `-shm` files are reported separately in
`results/indexing_report.json` under `transient` and excluded from the total,
because they describe a moment in a write cycle rather than the persistent index.

## 3. Edge cases, and where each is tested

All 22 tests in `tests/test_ingestion.py`.

| Case | Behaviour | Test |
|---|---|---|
| Empty file | Rejected, reason `file is empty` | `test_empty_file_is_rejected` |
| Whitespace-only file | Rejected, `no textual content` | `test_whitespace_only_file_is_rejected` |
| Unsupported extension (`.png`) | Rejected | `test_unsupported_extension_is_rejected` |
| Binary content in a `.txt` | Rejected via NUL sniffing | `test_binary_content_with_text_extension_is_rejected` |
| Missing file | Rejected, batch continues | `test_missing_file_is_rejected` |
| Oversized file | Rejected | `test_oversized_document_is_rejected` |
| Mixed good/bad batch | Good documents still index | `test_rejected_documents_do_not_abort_the_batch` |
| Unicode (em-dash, `≤ ≥ ≠ ± ∞`, emoji) | Preserved byte-for-byte | `test_special_characters_survive_ingestion` |
| ASCII tables | Pipe/plus layout preserved | `test_tables_and_indented_blocks_stay_intact` |
| Headers and metadata | Title, category, URL, SHA, citation preserved | `test_headers_and_metadata_are_preserved` |
| Boilerplate | Not indexed | `test_boilerplate_sections_are_not_indexed` |
| Very long document (400 paragraphs) | Split into many chunks, all ≤ 512 tokens | `test_very_long_document_is_chunked_within_limits` |
| Single oversized paragraph | Split on line boundaries | `test_oversized_single_paragraph_is_split_on_line_boundaries` |
| Repeated ingestion | No-op, nothing re-embedded | `test_repeated_ingestion_is_a_noop` |
| Changed document | Old chunks *and* vectors removed | `test_changed_document_replaces_old_chunks` |
| Same content, two filenames | Deduplicated to one document | `test_identical_documents_under_different_names_are_deduped` |
| Forced re-ingest | Rebuilds without duplicating | `test_force_reingest_rebuilds_without_duplicating` |
| Persistence | All three stores reload consistently | `test_index_persists_and_reloads` |
| Ordinal/vector alignment | Row *i* is the chunk with ordinal *i* | `test_ordinals_index_the_vector_matrix` |

## 4. Known limitations

- **Table structure is lost.** A wide ASCII table survives as text but loses its
  two-dimensional meaning once chunked; a question requiring reading across
  columns may retrieve the right section and still answer poorly.
- **Plain text only.** PDF and HTML ingestion are not implemented; only `.txt`
  and `.md` are accepted.
- **Cross-references are not resolved.** `See Section 9.3.1 of [HTTP]` is stored
  as text; the system does not follow it, which is part of why multi-hop
  questions are the weakest category.
- **Single-process ingestion.** Embedding 2,779 chunks takes 72 s on one MPS
  device. A larger corpus would need batching across workers.
