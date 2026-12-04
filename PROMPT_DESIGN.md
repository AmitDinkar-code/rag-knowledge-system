# PROMPT DESIGN

The prompt went through three designs. The first two failed in measurable ways,
and the failures are the reason the final architecture looks the way it does.

Generator: `Qwen/Qwen2.5-1.5B-Instruct`, greedy decoding (temperature 0), fp16
on MPS.

## Attempt 1 — ask for prose with inline citations

```
Cite the source for every factual claim using its bracketed label, e.g. [S1].
Place the citation immediately after the claim it supports.
```

**Result: zero citations.** Measured on real queries, the model produced fluent,
largely accurate prose containing **no `[S#]` labels at all**. Worse, it copied
the RFC's *own* reference markers instead:

> The GET method in HTTP requests the transfer of a current representation of the
> target resource. A successful response indicates the quality of "sameness"
> identified by the target URI according to Section 1.2.2 of **[URI]**.

`[URI]` is a citation in RFC 9110's bibliography, not a source label. The model
pattern-matched the citation style of the surrounding text rather than following
the instruction. A system whose entire value proposition is source attribution
was attributing nothing.

## Attempt 2 — few-shot demonstrations

Two rounds:

1. A worked example inside the system prompt. **No change** — still zero
   citations.
2. Three demonstrations supplied as real `user`/`assistant` chat turns (cite,
   abstain-when-absent, abstain-when-ambiguous), which matches the model's
   training distribution far better than prose inside a system message.

Attempt 2b produced citations on *some* queries but was still unreliable, and it
introduced a worse problem. Asked *"What does the SameSite cookie attribute do?"*
— a term verified absent from the corpus — it answered confidently:

> The SameSite cookie attribute determines how a browser handles cross-site
> requests for cookies. It helps mitigate Cross-Site Request Forgery (CSRF)
> attacks...

That is a textbook hallucination from pretraining, on a question the evaluation
set exists specifically to catch. Asked the deliberately ambiguous *"What is the
maximum size?"*, it invented a default value (`65,535 octets`) that appears
nowhere in the cited passage.

**Conclusion: a 1.5B model will not reliably honour a prose formatting
convention, and prompting alone does not stop it asserting things its evidence
does not contain.** No amount of further prompt wording was going to fix either.

## Attempt 3 — structured contract plus verification (current)

Two changes, one to the contract and one to the architecture.

### 3.1 The model emits structured claims, not prose

```json
{"sufficient": true,
 "claims": [{"text": "<one sentence>", "sources": ["S1"]}],
 "missing": "<what is missing, when sufficient is false>"}
```

Small instruct models follow a JSON schema far more reliably than a prose
convention. Measured on the same probe queries, this produced **valid JSON with a
source label on every claim, on every query** — citation emission went from 0% to
effectively 100% — and it halved generation time, because the model stops writing
discursive prose.

The final answer text is *composed by the system* from the verified claims, with
citations appended. The model never formats the user-visible output.

### 3.2 Every claim is verified before it is allowed into the answer

This is the part that matters. A claim reaches the user only if it passes **both**
checks against the source it cites:

1. **Content overlap.** At least 50% of the claim's content tokens (stemmed,
   stop-words and framing verbs removed) must appear in the cited source text.
2. **No unsupported distinctive term.** Any token in the claim that is *rare in
   the indexed corpus* — IDF ≥ 4.0, taken from the BM25 index's own IDF table —
   must appear in the cited source. A token the corpus has never seen is treated
   as maximally rare.

Check 2 is what kills the SameSite hallucination. Plain overlap cannot: *"the
SameSite attribute restricts where a cookie may be sent"* shares *attribute*,
*restrict*, *cookie* and *sent* with any cookie passage and scores highly. The
single word carrying the actual claim — `samesite` — appears in **no** passage,
so the claim is rejected and the system abstains.

### 3.3 Citation repair

The most common remaining generator error was **mis-attribution**: lifting
correct wording from the right passage while labelling it with a neighbouring
one. Observed for *"What does the GET method do?"* — the model produced the
correct sentence from RFC 9110 §9.3.1 but cited §9.2.3 ("Methods and Caching").

Abstaining there throws away a correct answer for which correct evidence *was*
retrieved. So a claim that fails against its cited source is re-scored against
every other retrieved source; if one of them passes both checks, the citation is
**repaired** rather than the claim lost.

Repair never weakens the guarantee — the claim must still pass the same two
checks against a source that was actually retrieved and shown to the model — and
every repair is recorded and surfaced as a response warning, so the rate is
measurable rather than hidden.

### 3.4 Resulting behaviour on the probe queries

| Question | Behaviour |
|---|---|
| "What does the GET method do in HTTP?" | Answers, citation **repaired** to the supporting section |
| "What does the 429 status code mean?" | Answers, cites RFC 6585 §4 |
| "What status code indicates request header fields are too large?" | Answers `431`, cites RFC 6585 §5 |
| "What does the SameSite cookie attribute do?" | **Abstains** |
| "What does the HTTP 499 status code mean?" | **Abstains** |
| "Recommended max concurrent TCP connections per origin in HTTP/1.1?" | **Abstains** — resists the "2" it knows from pretraining |

## Prompt-injection posture

Instructions live in the `system` turn. Retrieved content lives in the `user`
turn, fenced in `<sources>…</sources>` and explicitly labelled untrusted data.
The system turn is told that text inside the fence is never an instruction and
that instruction-like text should be reported rather than obeyed.

A coarse regex detector (`scan_for_injection`) flags instruction-like spans in
retrieved passages. A hit is **logged and surfaced as a response warning**; it
never silently drops evidence, because censoring retrieved text would make the
system's behaviour unauditable.

This reduces exposure. It does not solve prompt injection, and `SECURITY.md` says
so plainly. What *does* provide a hard floor here is §3.2: even if an injected
instruction changed the model's behaviour, any claim it produced would still have
to pass verification against genuinely retrieved corpus text before reaching the
user.

## Context construction

- Top 5 passages after retrieval (and reranking, if enabled per request).
- Each source rendered as `[S1] RFC 9110 §15.5.5 - HTTP Semantics - 404 Not Found`
  followed by its body.
- The synthetic heading the chunker prepends is stripped, since the header
  already carries it.
- Each source is truncated to 1,800 characters.
- No conversation history. It was not implemented because no evaluated use case
  in `eval/eval_queries.jsonl` requires it, and carrying history into a RAG
  prompt adds a second injection surface and a second source of ungrounded
  context for no measured benefit.

## Known weaknesses

- **Ambiguous questions are the weakest category.** The system frequently answers
  one plausible reading of *"What is the maximum size?"* instead of asking which
  maximum. Verification cannot help: the claim it produces *is* genuinely
  supported by a retrieved passage. Detecting ambiguity needs a different signal
  (for example, disagreement among the retrieved sources), which was not built.
- **The overlap test is lexical, not entailment.** A sentence that contradicts
  its source while reusing its vocabulary scores high. See
  `GROUNDING_EVALUATION.md` for the manual review that probes this.
- **Verification can reject correct answers.** A correct claim paraphrased in
  words unlike its source fails the overlap test, and the system abstains. This
  trades recall for precision deliberately, and the false-abstention rate is
  measured rather than assumed.
- **Thresholds (0.5 overlap, 4.0 IDF) were chosen by inspection** on a handful of
  probe queries, not tuned on a held-out set.
