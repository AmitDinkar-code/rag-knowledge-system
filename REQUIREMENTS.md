# REQUIREMENTS — Production RAG Knowledge System

## 1. Problem statement

Backend and platform engineers repeatedly need authoritative answers to questions
about HTTP and web-API standards: what a status code means, whether a method is
idempotent, which cache directive forbids storage, what a JWT claim is for. The
authoritative sources are IETF RFCs — long, precisely worded, heavily
cross-referenced plain-text documents that are painful to search with `Ctrl-F`
and dangerous to answer from memory, because the exact normative wording matters.

A general-purpose LLM answers these questions fluently and is sometimes wrong in
ways that are hard to detect, because it cannot show you the sentence it relied
on. The value of this system is not fluency. It is **the citation**: every claim
is traceable to an RFC section, and when the corpus does not support an answer,
the system says so instead of guessing.

## 2. Domain and corpus

**Domain:** HTTP / Web API protocol standards.

**Corpus:** 34 IETF RFCs covering HTTP semantics, caching, HTTP/1.1–HTTP/3,
header compression, cookies, URIs, JSON, OAuth 2.0, JWT/JOSE, and related
security documents. See `DATASET_CARD.md` for the full list, licensing and
provenance.

RFCs were chosen over the alternatives for four concrete reasons:

| Property | Why it matters here |
|---|---|
| Freely redistributable, stable URLs | The corpus is reproducible by anyone, with no licensing ambiguity |
| Numbered sections | A citation can be *precise* (`RFC 9110 §9.3.1`), not just "somewhere in this PDF" |
| Mixed content: prose, tables, ABNF, identifiers | Exercises both lexical and semantic retrieval; a single retriever is demonstrably insufficient |
| Contains obsoleted documents | Creates genuine, realistic conflict cases (RFC 7234 vs RFC 9111) |

No private, confidential or restricted material is used.

## 3. Target users

| User | Need | Consequence for the system |
|---|---|---|
| Backend engineer | "Which status code should I return here?" | Answers must be short and cite the normative section |
| API designer | "Is this method idempotent / cacheable?" | Must distinguish normative (MUST/SHOULD) from informative text |
| Security reviewer | "What does the RFC actually require for PKCE?" | Must never paraphrase a requirement into something weaker |
| Engineer onboarding | "How do HPACK and QPACK differ?" | Must synthesise across documents and attribute each part |

All four share one property: **a confidently wrong answer is worse than no
answer**, because it will be pasted into a design document and trusted.

## 4. Question types the system must handle

| Type | Example | Why it is included |
|---|---|---|
| Direct lookup | "What does the 429 status code mean?" | The base case |
| Exact term | "`code_challenge_method` S256" | Identifier matching, where embeddings are weak |
| Numerical | "Which status code means header fields too large?" | Exact-value extraction; a wrong digit is a total failure |
| Semantic | "How do I stop a browser keeping a sensitive response?" | User vocabulary shares no terms with the spec |
| Multi-document | "Compare HPACK and QPACK." | Evidence must come from two RFCs |
| Multi-hop | "If I get a 429, which header should I honour and what values does it take?" | Requires chaining one section to another |
| Ambiguous | "What is the maximum size?" | Correct behaviour is to ask, not to guess |
| Unanswerable | "What does the SameSite cookie attribute do?" | Plausible, in-domain, and genuinely absent from the corpus |

The last two categories carry as much weight as the first six. A system that
answers all lookups perfectly and confabulates on the other two is not usable
by the users described above.

## 5. Functional requirements

| ID | Requirement |
|---|---|
| F1 | Ingest plain-text RFCs, extract document and section metadata, and index them |
| F2 | Re-ingesting an unchanged document must perform no re-embedding |
| F3 | Re-ingesting a *changed* document must leave no stale chunk or vector behind |
| F4 | Retrieval must offer dense, lexical and hybrid modes |
| F5 | A cross-encoder reranking stage must be available and independently measurable |
| F6 | Every generated answer must carry `[S#]` citations that resolve to real, retrieved sections |
| F7 | When evidence is insufficient or the question is ambiguous, the system must abstain with `INSUFFICIENT_EVIDENCE` |
| F8 | Retrieved evidence and the generated answer must be logged together for audit |
| F9 | Expose HTTP endpoints for query, ingest, document lookup, health and metrics |
| F10 | Reject invalid, empty, oversized and out-of-corpus requests with actionable errors |

## 6. Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | The entire system runs locally with no API key and no per-query cost | `REPRODUCIBILITY.md`; all four models are open-weights |
| N2 | Every published metric names its dataset, baseline, method, query count, environment and reproduction command | `EVIDENCE_TABLE` in `CV_POINTERS_PRODUCTION_RAG.md`, enforced by check G12 |
| N3 | Retrieval-only p95 latency under 50 ms on the reference machine | `LATENCY_RESULTS.csv` |
| N4 | Evaluation is deterministic: greedy decoding, fixed evaluation set, pinned configuration | `scripts/evaluate_*.py` |
| N5 | Secrets pasted into a query must not be written verbatim to logs | `tests/test_robustness.py` |

## 7. Answer and citation format

**Answer:** at most six sentences, each factual claim immediately followed by its
source label.

**Citation:** `[S1]` in the answer text, resolving to a source header of the form

```
[S1] RFC 9110 §15.5.5 - HTTP Semantics - 404 Not Found
```

The API returns the resolved citation objects separately from the answer text, so
a client can render links without parsing prose.

## 8. Failure behaviour

| Condition | Behaviour |
|---|---|
| No passages retrieved | Abstain; state that nothing relevant was found |
| Passages retrieved but insufficient | `INSUFFICIENT_EVIDENCE` + one sentence naming what is missing |
| Question ambiguous | `INSUFFICIENT_EVIDENCE` + what needs clarifying |
| Answer cites a non-existent label | Warning attached to the response; the citation is not silently dropped |
| A sentence asserts a fact with no citation | Counted and surfaced as a warning |
| Instruction-like text found in a retrieved passage | Logged, and surfaced as a warning on the response |
| Index or models unavailable | `503` with a remediation hint; liveness still reported |

## 9. Explicit non-goals

- **Not a general web search.** Out-of-corpus questions are refused, by design.
- **Not multilingual.** The corpus and the models are English-only.
- **Not a claim of hallucination-freedom.** Groundedness is measured and reported
  with its limits (`GROUNDING_EVALUATION.md`); it is not eliminated.
- **Not proof of production operation.** The system has never served real traffic.
  See the "What 'production-grade' does *not* mean here" section of
  `FINAL_PROJECT_REPORT.md`.
