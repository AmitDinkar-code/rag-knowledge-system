"""Retrieval metrics.

The unit of relevance is the (document, section) pair, not the chunk, because
that is what a citation resolves to and what the evaluation set annotates. A
section may be split across several chunks, so:

* **Recall@k** is measured over *sections*: of the gold sections for a query,
  how many are represented by at least one chunk in the top k.
* **Precision@k** is measured over *chunks*: what fraction of the k returned
  chunks belong to a gold section. Two chunks of the same gold section both
  count, because both are genuinely useful context for the generator.
* **Evidence hit rate** (success@k) is the fraction of queries with at least one
  gold section in the top k. This is the metric that most directly predicts
  whether the generator can produce a grounded answer at all.
* **MRR** uses the rank of the first chunk belonging to any gold section.
* **nDCG@k** uses binary gain with the standard log2 discount, and an ideal
  ranking capped at the number of gold sections available.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def _rel_flags(retrieved: Sequence[tuple[str, str]],
               gold: set[tuple[str, str]]) -> list[int]:
    return [1 if key in gold else 0 for key in retrieved]


def recall_at_k(retrieved: Sequence[tuple[str, str]], gold: set[tuple[str, str]],
                k: int) -> float:
    if not gold:
        return float("nan")
    found = {key for key in retrieved[:k] if key in gold}
    return len(found) / len(gold)


def precision_at_k(retrieved: Sequence[tuple[str, str]], gold: set[tuple[str, str]],
                   k: int) -> float:
    if k <= 0:
        return float("nan")
    window = retrieved[:k]
    if not window:
        return 0.0
    return sum(1 for key in window if key in gold) / len(window)


def hit_at_k(retrieved: Sequence[tuple[str, str]], gold: set[tuple[str, str]],
             k: int) -> float:
    if not gold:
        return float("nan")
    return 1.0 if any(key in gold for key in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[tuple[str, str]],
                    gold: set[tuple[str, str]]) -> float:
    if not gold:
        return float("nan")
    for i, key in enumerate(retrieved, start=1):
        if key in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[tuple[str, str]], gold: set[tuple[str, str]],
              k: int) -> float:
    """Binary-gain nDCG.

    A section already credited earlier in the ranking contributes no further
    gain, so a run that returns five chunks of the same gold section is not
    rewarded as if it had found five distinct pieces of evidence.
    """
    if not gold:
        return float("nan")
    dcg = 0.0
    credited: set[tuple[str, str]] = set()
    for i, key in enumerate(retrieved[:k], start=1):
        if key in gold and key not in credited:
            credited.add(key)
            dcg += 1.0 / math.log2(i + 1)
    ideal_n = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_ranking(retrieved: Sequence[tuple[str, str]], gold: set[tuple[str, str]],
                     ks: Iterable[int] = (1, 3, 5, 10)) -> dict:
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(retrieved, gold, k)
        out[f"precision@{k}"] = precision_at_k(retrieved, gold, k)
        out[f"hit@{k}"] = hit_at_k(retrieved, gold, k)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved, gold, k)
    out["mrr"] = reciprocal_rank(retrieved, gold)
    return out


def aggregate(per_query: Sequence[dict]) -> dict:
    """Macro-average, skipping NaN (queries with no gold evidence)."""
    if not per_query:
        return {}
    keys = sorted({k for row in per_query for k in row})
    out: dict[str, float] = {}
    for k in keys:
        vals = [row[k] for row in per_query
                if k in row and isinstance(row[k], float) and not math.isnan(row[k])]
        if vals:
            out[k] = sum(vals) / len(vals)
    out["n_queries"] = len(per_query)
    return out


def percentiles(values: Sequence[float], ps: Sequence[float] = (50, 95, 99)) -> dict:
    """Nearest-rank percentiles. Explicit and reproducible; no interpolation."""
    if not values:
        return {f"p{p:g}": float("nan") for p in ps}
    s = sorted(values)
    out = {}
    for p in ps:
        idx = max(0, min(len(s) - 1, math.ceil(p / 100 * len(s)) - 1))
        out[f"p{p:g}"] = s[idx]
    out["mean"] = sum(s) / len(s)
    out["min"] = s[0]
    out["max"] = s[-1]
    return out
