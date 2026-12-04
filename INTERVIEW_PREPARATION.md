# INTERVIEW PREPARATION

Questions an interviewer will actually ask about this project, and answers that
hold up. Every number here is in `EVALUATION_RESULTS.csv` or
`results/significance_tests.csv`.

The general rule: **know which of your claims are measured, which are judgement,
and say which is which.** The fastest way to lose a technical interview is to
present a judgement call as a measurement.

---

## Part 1 — The questions you must not fumble

### "Walk me through the system in 60 seconds."

> 34 IETF RFCs are parsed into section-bounded chunks — a chunk never crosses a
> section boundary, because the citation has to point at exactly one section.
> Each chunk is embedded with BGE-small and also indexed in an Okapi BM25
> implementation I wrote. A query hits both retrievers, the results are fused,
> and the top 5 passages go to a local 1.5B model. The model doesn't write the
> answer text — it emits structured JSON claims, each citing a source label. The
> system then verifies every claim against the source it cites and only composes
> an answer from the ones that pass. If nothing passes, it abstains. It's served
> by FastAPI and evaluated on 65 hand-written queries with bootstrap confidence
> intervals.

### "What was the biggest quality win?"

> Changing the embedding model. MiniLM-L6 to BGE-small improved Recall@5 by 23.3%
> and MRR by 22.2%, with 5 of 6 metrics significant on a paired bootstrap. That
> single swap beat every architectural change I made. The lesson I took is that
> retrieval quality is dominated by the encoder, and it's worth measuring that
> before building anything clever on top.

### "You built a reranker and turned it off. Why?"

This is the question that separates a candidate who measures from one who
cargo-cults. Answer it directly:

> Because it didn't help, and I have the numbers. Over a weak first stage —
> MiniLM with RRF fusion — the cross-encoder lifted Recall@5 by 11.8%, 95% CI
> [+0.003, +0.147]. But once I'd switched to BGE-small, zero of six metrics were
> distinguishable from noise, and quality actually degraded monotonically as I
> gave the reranker more candidates. Meanwhile p50 went from 15 ms to 114 ms at
> depth 10, and 537 ms at depth 50.
>
> My read is that `ms-marco-MiniLM-L-6-v2` is a 22.7M-parameter model distilled
> on web passages, and it simply isn't a better relevance judge than BGE-small on
> RFC text. So it's as likely to demote a correct passage as promote one, and
> deeper pools give it more chances to be wrong. I left it in the codebase as a
> per-request flag because that conclusion is corpus-specific — with a weaker
> first stage or a stronger reranker it would flip.

### "Your hybrid retrieval isn't better than dense alone. Isn't that a failure?"

Do not get defensive. This is the strongest honesty signal in the project:

> On the aggregate metrics, correct — zero of six metrics were distinguishable
> from noise on 52 queries. I kept hybrid as the default anyway, and I want to be
> clear that's a judgement call, not a measured win.
>
> The reason is that BM25 covers a failure mode my evaluation set is too small to
> measure: exact identifiers, rare tokens, typos. I have 10 `exact_term` queries;
> that's nowhere near enough to characterise the tail of identifier lookups real
> users generate. BM25 costs about 1 ms on a 13 ms retrieval, so I'm paying
> almost nothing to cover a known risk. I've labelled that reasoning in the
> config so nobody mistakes it for a measurement.
>
> There is one place hybrid does win on the data — multi-hop questions, 0.4667 vs
> 0.3667 Recall@5 — but n is 5, so I'd call that a hypothesis.

### "How do you know the model isn't hallucinating?"

Never say "it doesn't."

> I don't, and I don't claim it. What I can claim is narrower and testable: no
> sentence reaches the user unless it cited a source that was actually retrieved
> *and* its content passed two checks against that source's text.
>
> The first is content overlap — at least 50% of the claim's content tokens must
> appear in the cited source. The second is the one that actually does the work:
> any token in the claim that's rare in the corpus, IDF ≥ 4 from the BM25 index,
> must appear in the cited source. That's what makes it refuse "What does the
> SameSite cookie attribute do?" — a term genuinely absent from RFC 6265. Plain
> overlap passes that claim, because "attribute", "cookie", "restricts" and
> "sent" all appear in cookie passages. The word carrying the actual claim
> doesn't.
>
> The honest limitation: the check is lexical, not entailment. A sentence that
> contradicts its source while reusing its vocabulary would pass. That's why
> `GROUNDING_EVALUATION.md` pairs the automated numbers with a manual review.

### "Why a 1.5B model? Why not GPT-4?"

> Cost and reproducibility. The whole project runs on a laptop with no API key,
> so anyone can reproduce every number without spending anything. That's a real
> constraint and it shows: `GENERATION.md` reports exactly where the small model
> is visibly weaker.
>
> It also forced the interesting design. With a frontier model I'd have written
> "cite your sources" in the prompt and it would have worked, and I'd have
> learned nothing. With a 1.5B model that failed completely — I'll come back to
> that — and the fix was to stop trusting the model and verify its output
> instead. That verification layer is model-independent. Swap in a bigger model
> and it still applies.

### "Tell me about a bug you found."

Have three ready. Use the second one — it's the most interesting:

> The one I'd pick is non-deterministic ranking. My BM25 top-k used
> `np.argpartition`, which selects an arbitrary member of a tied group at the
> cut-off. So two runs of the same query could disagree on the last result. It
> would never crash, and it would be invisible in aggregate metrics.
>
> It surfaced because I'd pinned my BM25 against the `rank_bm25` package and
> asserted the top-10 rankings matched exactly. That test started failing at
> index 9 on one query. The fix was to widen the candidate set to everything tied
> at the cut-off, then order by `(-score, index)`.
>
> What I took from it: reproducibility bugs hide behind averages. I now have a
> check that builds the index twice and requires identical rankings from both.

Also in the bank — and arguably the better story, because only load testing
found it:

- **A thread-unsafe SQLite connection.** `MetadataStore` shared one connection
  across FastAPI's threadpool. `check_same_thread=False` lets you share a
  connection between threads but does not make it thread-safe, so two concurrent
  requests interleaved on the same cursor and raised `IndexError: tuple index out
  of range`. It failed **once in 480 requests** — invisible to 85 single-threaded
  tests and to every offline evaluation, because none of them ever issues two
  requests at once. Fixed with one connection per thread; SQLite in WAL mode
  supports concurrent readers, so that's faster than serialising behind a lock.
  What I took from it: correctness under concurrency is a different test axis,
  and an evaluation harness will never exercise it.
- **Orphaned vectors.** Re-ingesting a document whose section structure changed
  left vectors for deleted chunks in the index — still retrievable, no longer
  resolvable to a citation. Fixed by making the SQLite store the single source of
  truth and rebuilding the vector matrix in store order.
- **Silently dropped status codes.** A heading guard rejected digit-initial
  titles, so `4.  429 Too Many Requests` was never detected as a heading and
  RFC 6585 lost four status-code definitions entirely. Found when a retrieval
  probe for "429" couldn't locate the definition.

### "The model wouldn't cite its sources. What did you do?"

> Three things, and the first two failed.
>
> I asked for prose with inline `[S1]` citations. It produced zero citations —
> and copied the RFC's own bibliography markers like `[URI]` instead, because it
> was pattern-matching the style of the surrounding text. I added a worked
> example to the system prompt: no change. I moved to three-shot demonstrations
> as real chat turns, which matches the model's training distribution better:
> some improvement, still unreliable, and it started hallucinating confidently on
> out-of-corpus questions.
>
> What worked was changing the contract rather than the wording. The model emits
> JSON — `{"sufficient": bool, "claims": [{"text":…, "sources":["S1"]}]}` — which
> small instruct models follow far more reliably than a prose convention.
> Citation emission went from 0% to every claim, and generation got about twice
> as fast because it stopped writing discursive prose. Then the system composes
> the visible answer from verified claims; the model never formats user-facing
> output.

### "What's citation repair? Isn't that cheating?"

> Fair challenge. The most common generator error was mis-attribution — lifting
> correct wording from the right passage but labelling it with a neighbouring
> one. For "What does the GET method do?", it produced the correct sentence from
> RFC 9110 §9.3.1 and cited §9.2.3.
>
> Abstaining there throws away a correct answer for which correct evidence *was*
> retrieved. So if a claim fails against its cited source, I re-score it against
> every other retrieved source, and if one supports it I repair the citation.
>
> It isn't cheating because it doesn't weaken the guarantee: the claim still has
> to pass both checks against a source that was actually retrieved and shown to
> the model. And every repair is recorded and returned as a response warning, so
> the rate is measurable rather than hidden. If the repair rate were high, that
> would be a finding about the generator, not something to bury.

---

## Part 2 — Technical depth

### BM25

Be able to write the formula:

```
score(D,Q) = Σᵢ IDF(qᵢ) · f(qᵢ,D)·(k₁+1) / (f(qᵢ,D) + k₁·(1 − b + b·|D|/avgdl))
IDF(qᵢ)    = ln(1 + (N − n(qᵢ) + 0.5) / (n(qᵢ) + 0.5))
```

- **k₁ = 1.2** controls term-frequency saturation — the 10th occurrence of a term
  adds far less than the 2nd.
- **b = 0.75** controls length normalisation; b=0 ignores document length, b=1
  fully normalises.
- **The `1 +` in the IDF** is the non-negative variant. Without it a term in more
  than half the collection gets negative IDF and a document is *penalised* for
  containing a query term. I assert `min(idf) >= 0` in a test.

"How did you know it was right?" — pinned against `rank_bm25`. Because that
package uses a different IDF variant, I inject my IDF table into it and require
scores to match to 1e-5, and separately verify my IDF against an independently
written closed form. That test found a float32 precision bug in my `avgdl`.

### Why cosine via inner product

Vectors are L2-normalised at index time, so inner product *is* cosine. Doing it
once at indexing turns every search into a single matmul with no per-query
normalisation. A check asserts all stored vectors have unit norm — if a future
encoder change disabled normalisation, scores would silently stop being cosine.

### Why no vector database

> At 2,779 chunks × 384 dims the whole matrix is 4.27 MB. I benchmarked it:
> exact flat search is **0.076 ms p50** with perfect recall; FAISS HNSW is
> **0.094 ms** — 23% slower — and loses 0.15% recall. The graph traversal costs
> more than a 4 MB BLAS matmul at this scale.
>
> So I use a flat index and keep FAISS as a selectable backend. I'd expect the
> ordering to invert somewhere around 10⁵–10⁶ vectors where the scan stops
> fitting in cache, but I didn't measure that and don't claim it.

This answer is strong precisely because it refuses to add infrastructure that
would *look* impressive.

### RRF vs weighted fusion

- **RRF**: `score(d) = Σᵣ 1/(k + rankᵣ(d))`. Rank-only, so no calibration needed
  between a cosine in [−1,1] and an unbounded BM25 score. Robust.
- **Weighted**: min–max normalise per query, then a convex combination. More
  expressive but unstable — normalisation happens per query over a truncated
  list, so a single weak candidate can normalise to 1.0.

Weighted measured better on the MiniLM sweep (Recall@5 0.6474 vs 0.5994 for RRF
k=60) and no worse on BGE, so it's the default. Know that the `w = 0.7` weight
was selected on the same 52 queries it's reported on — mildly overfitted, which
is another reason not to treat the hybrid-vs-dense gap as real.

### Evaluation metrics

Know why the unit of relevance is `(document, section)` and not the chunk: it's
what a citation resolves to, and a section can span several chunks. So Recall is
over sections, Precision is over chunks, and nDCG gives no extra credit for
returning five chunks of the same section.

Know why Recall@10 is *unchanged* by reranking (exactly 0.6955 on and off): a
reranker reorders a fixed pool. It can move evidence into the top 5 but cannot
introduce evidence the first stage never retrieved. A reported gain there would
have indicated a bug.

### The paired bootstrap

> With 52 queries, a 2-point gap is noise. I resample query indices with
> replacement — preserving the pairing, since both systems answered the same
> queries — recompute the difference of macro-averages 20,000 times, and take the
> 2.5th/97.5th percentiles. If the interval contains zero I say "not
> distinguishable", not "improved".
>
> It's a statement about this evaluation set's sampling variability, not about a
> wider population of questions.

---

## Part 3 — Questions designed to catch you out

**"Is this production-grade?"**

> No, and I'd push back on anyone who described it that way. It has no
> authentication, no rate limiting, and no bounded generation queue — one client
> can occupy the GPU indefinitely. It's never served real traffic. Docker is
> written but unverified, because Docker wasn't available on my development
> machine. What it *does* have is the engineering discipline: measured decisions,
> structured logging with request IDs, health and readiness separated, 86 tests,
> and every published number traceable to a results file.

**"What would you do with another month?"**

Answer with the *measured* weak spots, not a wishlist:

1. **Iterative retrieval for multi-hop.** Recall@5 is 0.3667 on multi-hop and
   0.1875–0.3125 on semantic — the two worst categories, and the measured case
   for retrieve-read-requery. I deliberately didn't build it without that
   evidence.
2. **A bigger evaluation set with a held-out split.** 52 queries can't resolve a
   3-point difference, and I tuned the fusion weight on the same set I report.
3. **An entailment-based grounding check** — an NLI model instead of lexical
   overlap, to catch a sentence that contradicts its source while reusing its
   words.
4. **Ambiguity detection.** Answering one plausible reading of "What is the
   maximum size?" is the system's clearest remaining failure.

**"Which number on your CV are you least confident about?"**

> The per-category figures. Categories hold 5–15 queries each, so I present them
> as indicative, not conclusive. If you want a number I'd defend hard, it's the
> encoder comparison: 5 of 6 metrics significant, intervals excluding zero,
> one-command reproduction.

**"Your evaluation set is 65 queries you wrote yourself. Isn't that biased?"**

> Yes, and it's the limitation I'd fix first. One annotator, no inter-annotator
> agreement, written by the person who built the system. I mitigated it by
> writing each query against the source text before seeing how the system ranked
> it, and by machine-verifying every gold citation — the check caught 10 queries
> where my keywords were paraphrases rather than quotations. But mitigated isn't
> eliminated. It's also why gold evidence may be incomplete, which means my
> recall numbers are a lower bound.

**"Why didn't you use LangChain / LlamaIndex?"**

> Because the interesting parts of this project are the parts a framework would
> have hidden. I'd have had a working RAG pipeline in an afternoon and I wouldn't
> have found the orphaned-vector bug, the tie-breaking bug, or the fact that the
> reranker was hurting. For production I'd genuinely consider one; for learning
> what actually drives RAG quality, writing it was the point.

**"Why is the answer text composed by your code and not the model?"**

> Because the model can't be trusted to format its own citations — measured, it
> emitted none. Once it's emitting structured claims, composing the answer myself
> means the citation in the visible text is guaranteed to be the one that passed
> verification. If the model wrote the prose, it could cite `[S1]` in text while
> the claim it verified against was `[S3]`.

---

## Part 4 — Numbers to have memorised

| | |
|---|---|
| Corpus | 34 RFCs, 2,779 chunks, 1,924 sections, 2.95 MB raw |
| Index build | ~55 s (53.6 s embedding) on Apple M4/MPS; 54-74 s depending on load |
| Index size | 12.17 MB (4.27 MB vectors, 5.17 MB SQLite, 2.68 MB BM25) |
| Evaluation | 65 queries, 52 answerable, 64 gold sections, 8 categories |
| Best dense | BGE-small: Recall@5 0.7115, MRR 0.6117, Hit@5 0.8077 |
| Baseline dense | MiniLM: Recall@5 0.5769, MRR 0.5007 |
| Encoder gain | +23.3% Recall@5, +22.2% MRR, 5/6 significant |
| BM25 alone | Recall@5 0.5513, p50 **0.6 ms** |
| Reranking (weak stage) | +11.8% Recall@5, CI [+0.003, +0.147], 27→397 ms |
| Reranking (strong stage) | 0/6 significant, 15→114 ms |
| Vector backend | flat 0.076 ms / recall 1.0 vs FAISS 0.094 ms / recall 0.9985 |
| Generation | 14.6 tok/s MPS vs 3.3 tok/s CPU (4.4×) |
| Tests | 86 |
