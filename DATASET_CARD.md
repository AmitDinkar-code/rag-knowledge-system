# DATASET CARD — RFC HTTP/Web-API Corpus and Evaluation Set

This card covers two artefacts: the **document corpus** that is indexed, and the
**evaluation set** used for every measurement in this repository.

---

## Part 1 — Document corpus

### Summary

| Field | Value |
|---|---|
| Name | IETF RFCs — HTTP / Web API protocol standards |
| Documents | 34 |
| Raw size | 2,952,623 bytes (≈2.95 MB) of plain text |
| Format | Plain text (`.txt`), two RFC layouts (paginated pre-2019, unpaginated v3) |
| Language | English |
| Source | RFC Editor, `https://www.rfc-editor.org/rfc/rfcNNNN.txt` |
| Retrieved | 2026-09-11 |
| Integrity | SHA-256 per document in `data/corpus_manifest.json` |
| Reproduce | `python3 scripts/fetch_corpus.py` |

The corpus is **not** committed to the repository. `scripts/fetch_corpus.py`
downloads it deterministically and records a SHA-256 for each file, so anyone
re-running the project indexes byte-identical documents or finds out immediately
that they did not.

### Licensing and permission

RFCs are published by the IETF and, under the IETF Trust Legal Provisions
(BCP 78), may be freely reproduced and distributed **in full**. This project
stores verbatim copies for indexing and quotes short excerpts as evidence in
answers. It does not publish modified derivatives of RFC text.

No private, confidential, internal or paywalled material is used anywhere in
this project.

### Composition

| Area | RFCs |
|---|---|
| HTTP core | 9110 (Semantics), 9111 (Caching), 9112 (HTTP/1.1), 9113 (HTTP/2), 9114 (HTTP/3) |
| Header compression | 7541 (HPACK), 9204 (QPACK) |
| Web platform | 6265 (Cookies), 6455 (WebSocket), 6454 (Origin), 6797 (HSTS), 8288 (Web Linking), 8615 (Well-Known URIs), 9116 (security.txt) |
| API conventions | 5789 (PATCH), 9457 (Problem Details), 6585 (Additional Status Codes), 6902 (JSON Patch), 7396 (JSON Merge Patch), 8259 (JSON) |
| Identifiers | 3986 (URI) |
| Authorisation | 6749 (OAuth 2.0), 6750 (Bearer), 7636 (PKCE), 8252 (OAuth for Native Apps) |
| Tokens / JOSE | 7519 (JWT), 7515 (JWS), 7517 (JWK), 7518 (JWA), 7617 (Basic), 6238 (TOTP) |
| Conventions | 2119 (Requirement levels), 8174 (Uppercase clarification) |
| Deliberately obsoleted | 7234 (HTTP/1.1 Caching, obsoleted by 9111) |

**RFC 7234 is included on purpose.** It is superseded by RFC 9111 and states
caching rules that are no longer current. A retrieval system that cannot surface
the tension between a current and an obsoleted specification is not being tested
honestly, so the corpus contains a real instance of it.

### Processing

Ingestion is documented fully in `INGESTION.md`. In summary:

1. Page furniture removed (form feeds, `[Page N]` footers, running headers).
2. Sections segmented on numbered headings and named front-matter headings.
3. Legal/editorial boilerplate excluded from the index (Copyright Notice, Status
   of This Memo, Author's Addresses, Table of Contents, Index). The RFC header
   block is kept, because it carries title, category and Obsoletes relationships.
4. Chunked **within section boundaries only**, so every chunk resolves to exactly
   one citable section.

### Resulting index

| Statistic | Value |
|---|---|
| Documents indexed | 34 |
| Content sections | 1,924 |
| Chunks | see `results/indexing_report.json` (regenerated on each build) |
| Chunk tokens (whitespace) | mean / median / p95 / max reported in `INDEXING.md` |

### Known limitations of the corpus

- **English only**, and restricted to web/HTTP standards. Anything outside that
  scope is unanswerable by construction.
- **Not exhaustive** even within its domain: notably RFC 9000/9002 (QUIC
  transport and recovery) are absent, so HTTP/3 questions that depend on the
  transport layer cannot be answered.
- **Point-in-time.** RFCs published or obsoleted after the retrieval date are not
  present. The system cannot know it is out of date.
- **ASCII art and tables** survive as text but lose two-dimensional structure once
  chunked; a question that requires reading across a wide table may retrieve the
  right section and still produce a poor answer.

---

## Part 2 — Evaluation set

### Summary

| Field | Value |
|---|---|
| File | `eval/eval_queries.jsonl` |
| Queries | 65 |
| Answerable (with gold evidence) | 52 |
| Expected-abstention (ambiguous + unanswerable) | 13 |
| Distinct gold evidence sections | 64 |
| Validation | `python3 scripts/verify/check_evalset.py` |

### Construction method

This is a **hand-built** set, not a generated one. Generating questions with an
LLM from the same corpus produces questions phrased in the corpus's own
vocabulary, which flatters dense retrieval and makes the hybrid/lexical
comparison meaningless.

Each query was written against a section located in the real text, and each was
then **machine-verified**:

- the cited `(document, section)` pair must exist in the built index;
- every `answer_keyword` must literally appear in the cited section's text
  (whitespace-normalised, because RFC text is hard-wrapped).

Ten queries failed this check on first authoring — the keywords were
paraphrases rather than quotations — and were corrected against the source text.
That check is **G4** in `scripts/verify/` and runs on every verification pass.

### Category distribution

| Category | Count | Gold evidence | Expected behaviour |
|---|---:|---|---|
| `direct_lookup` | 15 | 1–2 sections | Answer with citation |
| `exact_term` | 10 | 1–2 sections | Answer with citation |
| `numerical` | 8 | 1–2 sections | Answer with citation |
| `semantic` | 8 | 1 section | Answer with citation |
| `multi_document` | 6 | 2–3 sections, ≥2 documents | Answer citing each document |
| `multi_hop` | 5 | 2–3 sections | Answer citing the chain |
| `ambiguous` | 5 | none | Ask for clarification / abstain |
| `unanswerable` | 8 | none | Abstain |

### Design notes on the hard categories

**Unanswerable queries are adversarial by design.** They are not nonsense; they
are questions a real engineer would ask, whose answers are genuinely absent:

- *"What does the SameSite cookie attribute do?"* — verified absent from RFC 6265.
- *"What is the recommended maximum number of concurrent connections per origin
  in HTTP/1.1?"* — the widely known answer ("two") comes from the obsoleted
  RFC 2616 and is **not** in this corpus. A model reciting it from pretraining is
  exactly the failure this set is built to catch.
- *"What is the default QUIC initial congestion window in RFC 9114?"* —
  attributes real content to the wrong document.

**Ambiguous queries have no correct answer at all.** `"What is the maximum
size?"` has at least four plausible referents in this corpus. Answering any one
of them confidently is a failure, not a success.

### Fields

```json
{
  "qid": "q003",
  "query": "What does the 429 status code mean?",
  "category": "direct_lookup",
  "evidence": [{"doc_id": "rfc6585", "section": "4"}],
  "reference_answer": "429 (Too Many Requests) indicates ...",
  "answer_keywords": ["429", "Too Many Requests", "rate"],
  "notes": "Defined in RFC 6585, not RFC 9110."
}
```

`expected_behavior` is `abstain` or `clarify_or_abstain` for the two
no-evidence categories, and defaults to `answer` elsewhere.

### Limitations of the evaluation set

- **Small.** 65 queries, 52 of them scored for retrieval. Differences of a point
  or two between configurations are inside the noise; only large gaps are
  reported as meaningful, and the per-category counts (5–15) are small enough
  that per-category numbers are indicative, not conclusive.
- **Single annotator.** Gold evidence reflects one person's judgement of which
  section answers the question. There is no inter-annotator agreement figure.
- **Gold evidence may be incomplete.** A retrieved section that genuinely answers
  the question but was not annotated counts as a miss, so reported recall is a
  *lower bound* on true usefulness.
- **Built by the same person who built the system**, which is a real bias risk.
  It is mitigated by writing each query against the source text before seeing how
  the system ranked it, but not eliminated.
