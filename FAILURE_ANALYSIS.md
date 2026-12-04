# FAILURE ANALYSIS

Where the system fails, measured, with real examples. Every case here is from
`results/generation_main_raw.json` — none is hypothetical.

![Performance by question type](results/figures/category_breakdown.png)

## Summary of failure modes, by frequency

| Failure mode | Rate | Severity | Root cause |
|---|---:|---|---|
| False abstention on an answerable query | 12/52 (23.1%) | Medium | Verification threshold |
| Citation to a non-gold section | 11/40 answered (27.5%) | Low–Medium | Repair picks a defensible but unannotated section |
| Answering an ambiguous question | 3/5 (60%) | **High** | No ambiguity detection |
| Retrieval misses the gold section entirely | 11/52 (21.2%) | High | Semantic / multi-document gap |
| Unparseable generator output | 1/65 (1.5%) | Low | Handled: abstains |
| Answering an unanswerable question | **0/8 (0%)** | — | Verification works |

## 1. False abstention — the cost of strict verification

**12 of 52 answerable queries were refused.** In most, the correct evidence *had*
been retrieved.

| qid | Category | Query | Evidence retrieved? |
|---|---|---|---|
| q010 | direct_lookup | "What does the WebSocket protocol provide?" | ✅ yes |
| q020 | exact_term | "code_challenge_method S256" | ✅ yes |
| q027 | exact_term | "unreserved characters URI" | ✅ yes |
| q041 | numerical | "What status code does a cache return for only-if-cached when nothing is stored?" | ✅ yes |
| q062 | semantic | "What stops someone replaying an intercepted authorization code?" | ✅ yes |
| q060 | semantic | "How do I stop a browser from keeping a copy of a sensitive response?" | ❌ no |

**Root cause:** the claim's phrasing did not overlap its source by ≥ 50% of
content tokens. The model paraphrases; the check rewards quotation.

q027 is a different case — the only **unparseable generator output** in the run
(1/65). The system abstained with "The answer could not be produced in a
verifiable form", which is the correct behaviour for a malformed response.

**Fix, and why it was not applied:** lowering the overlap threshold would recover
several of these, and would also weaken the guarantee that produced 8/8 correct
refusals on unanswerable queries. Tuning that threshold on the same 52 queries it
is evaluated on would be fitting to the test set. The honest move is to report
the trade at the chosen threshold and note that it is a single configurable knob.

## 2. Ambiguous questions — the most serious failure

**3 of 5 ambiguous queries were answered** when they should have asked for
clarification:

| Query | Answer produced | Why this is bad |
|---|---|---|
| "What is the maximum size?" | "…determined by the SETTINGS_HEADER_TABLE_SIZE setting [S1][S3]" | Picks one of at least four plausible referents and presents it as *the* answer |
| "What does the spec say about tokens?" | "A token is a short textual identifier that does not include whitespace or delimiters [S5]" | Answers about HTTP field tokens; the user may have meant OAuth, JWT or bearer tokens |
| "Which one should I use?" | "A 300 response is heuristically cacheable [S3]" | **No subject in the question at all.** The answer is a non-sequitur |

**Root cause:** verification is the wrong tool. Each of these claims *is*
genuinely supported by a retrieved passage — the failure is that the question has
no single referent, which is a property of the question, not of the evidence.

**What would fix it:** a signal that does not exist in the pipeline today.
Candidates: measure disagreement among the top-k sources (for "maximum size" they
span RFC 7541, 9110 and 9113 on unrelated topics); check whether the question
contains any distinctive corpus term at all ("Which one should I use?" contains
none); or an explicit under-specification classifier. None was built, because
adding a heuristic without an evaluation to justify it is the kind of complexity
the brief rules out — but this table is the evaluation that would justify it.

## 3. Retrieval misses — the semantic gap

Evidence hit rate is 0.7885 overall but **0.250 on `semantic`**. The category
that fails is the one where the user's vocabulary and the RFC's share nothing:

> **"How do I stop a browser from keeping a copy of a sensitive response?"**
> Gold: RFC 9111 §5.2.2.5 (`no-store`).
> The words *stop*, *browser*, *keeping*, *copy*, *sensitive* appear nowhere in
> the target section, which says "a cache MUST NOT store any part of either the
> immediate request or the response". BM25 has no lexical anchor, and the
> embedding does not bridge the gap either.

This is the single clearest argument in the project for query rewriting or
iterative retrieval, and it is a *measured* argument rather than an assumed one.

## 4. Multi-document synthesis

Evidence hit 0.667, citation correctness **0.400** — the worst citation score of
any category. Asked to compare HPACK and QPACK, the system tends to retrieve and
cite one document well and the other poorly. One query vector cannot sit close to
two distinct documents at once, and nothing in the pipeline decomposes the
question into two retrievals.

## 5. Citation correctness — partly a metric artefact

Of the 11 answered queries citing no annotated gold section, several cite a
section that genuinely supports the claim:

- "What does the GET method do?" → cited RFC 9110 **§9.1** (Overview) instead of
  §9.3.1 (GET). §9.1 does describe method semantics.
- "HPACK dynamic table" → cited RFC 9113 **§4.3.1** instead of RFC 7541 §2.3.2.
  HTTP/2's own field-compression section describes the same structure.

Gold evidence marks the *best* section, not every acceptable one, so this metric
is a lower bound. It is reported unadjusted; adjusting it after inspecting the
failures would be fitting the metric to the result.

A genuine miss in the same set: "What is the Authorization Code grant in
OAuth 2.0?" cited RFC 6749's **Abstract** — too general to be useful — and
retrieval had surfaced RFC 8252 and RFC 7636 above the actual definition.

## 6. Failures the system handles correctly

These are failure *paths*, and they work:

| Condition | Behaviour | Evidence |
|---|---|---|
| Question not in the corpus | Abstains | 8/8 `unanswerable` |
| Zero passages retrieved | Abstains without a forward pass | `test_generator_abstains_without_any_evidence` |
| Unparseable model output | Abstains | 1/65 in the real run |
| Claim cites an unknown label | Claim dropped, reported | `test_source_labels_cannot_be_spoofed_by_passage_text` |
| Prompt injection in a document | Indexed as inert data, flagged, surfaced | `test_malicious_document_is_ingested_as_inert_data` |
| Corrupt vector index | Raises loudly | `test_corrupt_vector_index_is_rejected_loudly` |
| Index unavailable at startup | 503 with a hint; liveness preserved | `test_unready_service_returns_503` |
| Pipeline exception | 500, internals suppressed, counted | `test_pipeline_failure_returns_500_without_leaking_internals` |

## 7. A concurrency bug that only load testing could find

`MetadataStore` shared one SQLite connection across FastAPI's threadpool.
`check_same_thread=False` permits that sharing but does not make it safe, and two
concurrent requests hydrating chunks interleaved on the same cursor:

```
IndexError: tuple index out of range
  ragkb/store.py, get_chunks: out[r["chunk_id"]] = dict(r)
```

**Rate: 1 failure in 480 requests** (one 500 among 480 during the concurrency
sweep). Zero occurrences across 85 single-threaded tests, and zero during every
evaluation run — because every evaluation is single-threaded.

The response behaviour was correct throughout: a 500 with the internal text
suppressed, the error counter incremented, and the traceback confined to the
server log. But the defect itself would have corrupted results silently in other
code paths.

Fixed with one connection per thread. Now covered by
`test_store_is_safe_under_concurrent_reads`, which runs 8 threads × 60 iterations
against a shared store behind a barrier.

**The lesson worth keeping:** a test suite that never runs two requests at once
cannot find this class of bug, and neither can an offline evaluation harness. It
took an HTTP load test against the real service.

## 8. Latency as a failure mode

p99 end-to-end is **98.6 seconds**. With no admission control, no bounded queue
and no server-side generation timeout, a slow query occupies the GPU and every
concurrent request queues behind it. For an interactive tool this is a usability
failure even though nothing errors.

Mitigations that exist: retrieval-only mode (`generate: false`) answers in ~13 ms
and covers search-style use. Mitigations that do not exist: a bounded queue,
streaming responses, a hard generation deadline.

## 9. Priority of fixes, by measured impact

1. **Ambiguity detection** — 3/5 failure rate, highest severity, and the failure
   most likely to mislead a user who trusts the citation.
2. **Query rewriting or iterative retrieval** — would address `semantic`
   (evidence hit 0.250) and `multi_hop` simultaneously.
3. **A larger generator** — would reduce false abstention (23%) without touching
   the verification guarantee.
4. **Threshold tuning on a held-out split** — needs a larger evaluation set
   first, which is the real blocker.
5. **Admission control and streaming** — makes p99 survivable rather than faster.
