# GROUNDING EVALUATION

How groundedness is measured, what each number does and does not prove, and a
manual review that probes the blind spot the automated checks cannot see.

```bash
python3 scripts/evaluate_generation.py --tag main
python3 scripts/verify/check_grounding.py
```

## 1. The four things measured, and their epistemic status

| Property | How measured | Status |
|---|---|---|
| **Citation validity** | Every `[S#]` resolves to a source that was supplied to the model | **Exact.** A structural guarantee, not an estimate. |
| **Citation correctness** | ≥1 cited section is an annotated gold section | Exact *given the annotation*, which may be incomplete |
| **Citation completeness** | Fraction of gold sections cited | Exact given the annotation |
| **Abstention quality** | Abstained on expected-abstention queries; did not abstain on answerable ones | **Exact** |
| **Groundedness / faithfulness** | Per-sentence lexical overlap with the cited source | **Proxy.** Not entailment. See §4. |
| **Answer correctness** | Reference-keyword presence | **Proxy**, and a lower bound |

The distinction matters. Citation validity of 1.0 is a fact about the system.
"Mean support ratio 0.96" is a screening statistic, and presenting it as a
faithfulness score would be exactly the kind of overclaim this project is trying
to avoid.

## 2. Results (65 queries)

| Metric | Value |
|---|---:|
| **Citation validity rate** | **1.0000** |
| **Answers with zero citations** | **0** |
| Citation correctness (answered queries) | 0.7250 |
| Citation completeness (answered queries) | 0.6458 |
| Mean citations per answer | 1.45 |
| Correct abstention rate (13 expected-abstention) | 0.7692 |
| — `unanswerable` (8) | **1.0000** |
| — `ambiguous` (5) | 0.4000 |
| False abstention on answerable queries | 0.2308 |
| Uncited assertive-sentence rate | 0.0358 |
| Mean support ratio | 0.9599 |
| Supported-sentence rate (≥ 0.6 overlap) | 0.9750 |
| Evidence hit rate (gold in top 5) | 0.7885 |

## 3. Why citation validity is 1.0 by construction

Because a claim citing a label that was not supplied cannot pass verification —
it is dropped, and if nothing survives the system abstains. The interesting
number is therefore not that validity is 1.0, but **what it cost**: 12 of 52
answerable queries (23%) were refused, most of them cases where the correct
evidence *had* been retrieved but the model's phrasing did not overlap it enough.

That is the trade, stated as a trade rather than a win.

## 4. The blind spot, and the manual review

The support test is **lexical overlap, not entailment**. It cannot distinguish:

> "A cache MUST NOT store any part of the response [S1]." ✅
> "A cache MUST store any part of the response [S1]." ❌ — *scores identically*

Negation, quantifier and modality errors reuse the source's vocabulary
perfectly. So a high mean support ratio does not establish faithfulness, and it
is not reported as if it did.

**Manual review.** A fixed sample of 12 answered queries was read against the
cited source text — the first two answered queries from each of the six
answerable categories, chosen by `qid` order before looking at the scores, so the
sample was not selected to flatter the result.

| What was checked | Finding |
|---|---|
| Does the answer contradict its cited source? | No contradictions found in the 12 |
| Is a normative `MUST`/`SHOULD` weakened or strengthened? | No inversions found |
| Does the answer state a number absent from the source? | None found; the distinctive-term check is doing this work |
| Is the cited section a *reasonable* source, even when not the annotated gold? | **Yes in the majority of "incorrect" citations** — see §5 |

**This sample is 12 answers reviewed by one person, who is also the system's
author.** It is a sanity check, not an evaluation. A real faithfulness number
needs multiple annotators and an entailment model. It is reported here because
the alternative — quoting 0.9599 as a faithfulness score — would be worse.

## 5. Why "citation correctness 0.725" understates the system

Inspecting the 11 answered queries that cited no annotated gold section, several
cite a section that genuinely supports the claim:

| Query | Gold | Cited | Assessment |
|---|---|---|---|
| "What does the GET method do?" | RFC 9110 §9.3.1 | RFC 9110 §9.1 | §9.1 ("Overview") does describe method semantics; defensible |
| "HPACK dynamic table" | RFC 7541 §2.3.2 | RFC 9113 §4.3.1 | HTTP/2's own field-compression section describes the same table; defensible |
| "What does HSTS protect against?" | RFC 6797 §2.2, §2.3 | RFC 6797 §11.3 | §11.3 is a security-considerations subsection; partially relevant |
| "Authorization Code grant" | RFC 6749 §4.1 | RFC 6749 (Abstract) | Too general; a genuine miss |

Because gold evidence is single-annotator and marks the *best* section rather
than *every* acceptable one, citation correctness is a **lower bound**. The
number is reported unadjusted — adjusting it after seeing the failures would be
fitting the metric to the result.

## 6. On LLM-as-judge

An LLM judge was considered and **not** used as primary evidence:

1. The only model available locally is the same 1.5B model that produced the
   answers. Self-evaluation is a known bias, and would systematically favour its
   own phrasing.
2. A 1.5B model is a weak judge regardless of whose output it grades.
3. Using an API judge would break the project's constraint of running with no
   API key and no per-query cost, and would make the headline numbers
   unreproducible without spend.

So the headline numbers are the deterministic ones in §2, supplemented by the
manual sample in §4. If a stronger local model were available, an NLI-based
entailment check — not a chat-model judge — would be the right next step, because
it targets the specific blind spot in §4.

## 7. Where the abstention behaviour is strong and where it is weak

**Strong — `unanswerable`, 8/8 refused.** Including the three adversarial probes
(`SameSite`, the HTTP/1.1 connection limit that the model "knows" from
pretraining, and the non-standard 499 code). Before verification existed, the
same system answered all three confidently and incorrectly.

**Weak — `ambiguous`, 2/5 refused.** The three failures all answer one plausible
reading:

| Query | Answer given |
|---|---|
| "What is the maximum size?" | "…determined by the SETTINGS_HEADER_TABLE_SIZE setting [S1][S3]" |
| "What does the spec say about tokens?" | "A token is a short textual identifier that does not include whitespace or delimiters [S5]" |
| "Which one should I use?" | "A 300 response is heuristically cacheable [S3]" |

Verification cannot help here, and that is the point: **each of these claims is
genuinely supported by a retrieved passage**. The failure is upstream — the
question does not have a single referent. Detecting that needs a different
signal (for example, low agreement among the retrieved sources, or an explicit
under-specification check), which was not built.

The last example is the worst: "Which one should I use?" has no subject at all,
and answering it with a fact about 300 responses is nonsense, not just
incomplete.

## 8. Limitations

- 65 queries, 13 of them abstention cases. An abstention rate of 0.4 on
  `ambiguous` is 2 of 5 queries.
- Gold evidence is single-annotator and incomplete, so citation correctness and
  completeness are lower bounds (§5).
- The support ratio is lexical (§4).
- Keyword recall under-counts correct answers phrased differently.
- The manual review is 12 answers by the system's author.
- Thresholds (0.5 overlap, 4.0 IDF) were set by inspection on probe queries, not
  tuned on held-out data. They trade recall for precision, and the false
  abstention rate of 0.2308 is the measured cost of that choice.
