"""Automated grounding checks.

What this module can and cannot do, stated plainly because the distinction is
the whole point of the evaluation:

* It **can** prove that a citation label resolves to a source that was actually
  supplied, that a cited section is (or is not) the annotated gold section, and
  that a sentence asserting a fact carries no citation at all.
* It **cannot** prove entailment. ``support_ratio`` measures lexical overlap
  between a sentence and the source it cites. A fluent sentence that contradicts
  its source while reusing its vocabulary scores *high*. That is a real blind
  spot, which is why GROUNDING_EVALUATION.md pairs these numbers with a manual
  review of a fixed sample.

Treat the overlap figure as a screening signal for finding suspect answers, not
as a faithfulness score.
"""
from __future__ import annotations

import re
from typing import Sequence

from .text import STOPWORDS, porter_stem

_CITE_RE = re.compile(r"\[S(\d+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[./_-][a-z0-9]+)*")
# Hedges and framing words that carry no factual content of their own.
_FRAME = frozenset("""
according source sources state states stated says say document section specifies
specified defines defined indicates indicate mean means meaning describes
note also however therefore thus which that when where what while both either
""".split())


def content_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for w in _WORD_RE.findall(text.lower()):
        if w in STOPWORDS or w in _FRAME or len(w) < 3:
            continue
        out.add(porter_stem(w))
    return out


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def distinctive_tokens(sentence: str, idf: dict[str, float] | None,
                       threshold: float = 4.0) -> set[str]:
    """Content tokens of the sentence that are rare in the indexed corpus.

    Rarity is taken from the BM25 index's own IDF table, so "cookie" (common)
    and "samesite" (absent) are treated very differently. A token the index has
    never seen is maximally distinctive: if the corpus does not contain the word
    at all, no retrieved passage can possibly support a claim that uses it.
    """
    toks = content_tokens(sentence)
    if idf is None:
        return set()
    return {t for t in toks if idf.get(t, float("inf")) >= threshold}


def unsupported_distinctive_tokens(sentence: str, source_text: str,
                                   idf: dict[str, float] | None,
                                   threshold: float = 4.0) -> set[str]:
    """Rare tokens the claim asserts that its evidence never mentions.

    This is the check that catches a confident, fluent claim about something the
    corpus does not cover. Plain overlap cannot: a sentence like "the SameSite
    attribute restricts where a cookie may be sent" shares "attribute",
    "restrict", "cookie" and "sent" with any cookie passage and scores highly,
    while the one word that carries the actual claim -- SameSite -- appears
    nowhere in the evidence.
    """
    rare = distinctive_tokens(sentence, idf, threshold)
    if not rare:
        return set()
    return rare - content_tokens(source_text)


def support_ratio(sentence: str, source_text: str) -> float:
    """Fraction of the sentence's content tokens that appear in the source."""
    s = content_tokens(sentence)
    if not s:
        return float("nan")
    return len(s & content_tokens(source_text)) / len(s)


def analyse_answer(answer: str, sources: Sequence[dict],
                   source_texts: dict[str, str],
                   support_threshold: float = 0.6) -> dict:
    """Per-sentence grounding analysis of one generated answer.

    ``sources`` is the label mapping produced by the prompt builder;
    ``source_texts`` maps a label ("S1") to the passage text shown to the model.
    """
    valid = {s["label"] for s in sources}
    sentences = split_sentences(answer)
    rows: list[dict] = []
    for sent in sentences:
        labels = [f"S{m.group(1)}" for m in _CITE_RE.finditer(sent)]
        known = [l for l in labels if l in valid]
        unknown = [l for l in labels if l not in valid]
        body = _CITE_RE.sub("", sent).strip()
        assertive = len(body.split()) >= 6
        cited_text = " ".join(source_texts.get(l, "") for l in known)
        ratio = support_ratio(body, cited_text) if known else float("nan")
        rows.append({
            "sentence": sent,
            "labels": labels,
            "unknown_labels": unknown,
            "assertive": assertive,
            "support_ratio": (None if ratio != ratio else round(ratio, 4)),
            "supported": bool(known) and ratio == ratio and ratio >= support_threshold,
        })

    assertive_rows = [r for r in rows if r["assertive"]]
    cited_rows = [r for r in assertive_rows if r["labels"] and not r["unknown_labels"]]
    scored = [r["support_ratio"] for r in cited_rows if r["support_ratio"] is not None]
    return {
        "sentences": rows,
        "n_sentences": len(rows),
        "n_assertive": len(assertive_rows),
        "n_assertive_cited": len(cited_rows),
        "n_assertive_uncited": len(assertive_rows) - len([
            r for r in assertive_rows if r["labels"]]),
        "unknown_labels": sorted({l for r in rows for l in r["unknown_labels"]}),
        "mean_support_ratio": (round(sum(scored) / len(scored), 4) if scored else None),
        "supported_sentence_rate": (
            round(sum(1 for r in cited_rows if r["supported"]) / len(cited_rows), 4)
            if cited_rows else None),
    }


def keyword_recall(answer: str, keywords: Sequence[str]) -> float:
    """Fraction of reference keywords present in the answer (whitespace-normalised).

    A lower bound on correctness: an answer that is right but uses different
    words scores low. It is never an upper bound, so a high value is meaningful
    and a low value needs a human look.
    """
    if not keywords:
        return float("nan")
    norm = re.sub(r"\s+", " ", (answer or "")).lower()
    hits = sum(1 for k in keywords if re.sub(r"\s+", " ", k).lower() in norm)
    return hits / len(keywords)
