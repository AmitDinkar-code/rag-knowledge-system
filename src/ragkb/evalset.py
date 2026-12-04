"""Loading and validating the evaluation set."""
from __future__ import annotations

import dataclasses
import json
import pathlib
import re

REQUIRED_CATEGORIES = {
    "direct_lookup", "multi_document", "numerical", "exact_term",
    "semantic", "ambiguous", "unanswerable", "multi_hop",
}
ANSWERABLE = REQUIRED_CATEGORIES - {"ambiguous", "unanswerable"}


@dataclasses.dataclass
class EvalQuery:
    qid: str
    query: str
    category: str
    evidence: list[dict]
    reference_answer: str
    answer_keywords: list[str]
    notes: str = ""
    expected_behavior: str = "answer"

    @property
    def is_answerable(self) -> bool:
        return self.category in ANSWERABLE

    @property
    def evidence_keys(self) -> set[tuple[str, str]]:
        return {(e["doc_id"], e["section"]) for e in self.evidence}

    @property
    def evidence_docs(self) -> set[str]:
        return {e["doc_id"] for e in self.evidence}


_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def load_eval_queries(path: pathlib.Path) -> list[EvalQuery]:
    out: list[EvalQuery] = []
    for i, line in enumerate(pathlib.Path(path).read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{i}: invalid JSON: {e}") from e
        out.append(EvalQuery(
            qid=d["qid"], query=d["query"], category=d["category"],
            evidence=d.get("evidence", []),
            reference_answer=d.get("reference_answer", ""),
            answer_keywords=d.get("answer_keywords", []),
            notes=d.get("notes", ""),
            expected_behavior=d.get("expected_behavior", "answer")))
    return out


def validate(queries: list[EvalQuery], known_sections: set[tuple[str, str]],
             section_text: dict[tuple[str, str], str] | None = None) -> list[str]:
    """Return a list of problems. An empty list means the set is valid."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    seen_queries: set[str] = set()

    for q in queries:
        if q.qid in seen_ids:
            problems.append(f"{q.qid}: duplicate qid")
        seen_ids.add(q.qid)
        norm = q.query.strip().lower()
        if norm in seen_queries:
            problems.append(f"{q.qid}: duplicate query text")
        seen_queries.add(norm)
        if q.category not in REQUIRED_CATEGORIES:
            problems.append(f"{q.qid}: unknown category {q.category!r}")
        if not q.query.strip():
            problems.append(f"{q.qid}: empty query")
        if not q.reference_answer.strip():
            problems.append(f"{q.qid}: missing reference answer")

        if q.is_answerable:
            if not q.evidence:
                problems.append(f"{q.qid}: answerable query has no evidence")
            for key in q.evidence_keys:
                if key not in known_sections:
                    problems.append(
                        f"{q.qid}: evidence section {key[0]} §{key[1]} is not in the index")
            if not q.answer_keywords:
                problems.append(f"{q.qid}: answerable query has no answer_keywords")
            if section_text is not None:
                # RFC text is hard-wrapped at ~72 columns, so a multi-word
                # keyword routinely straddles a newline. Collapse whitespace on
                # both sides before matching, or the check fails on formatting
                # rather than on content.
                joined = _norm(" ".join(section_text.get(k, "") for k in q.evidence_keys))
                missing = [k for k in q.answer_keywords if _norm(k) not in joined]
                if missing:
                    problems.append(
                        f"{q.qid}: keyword(s) {missing} absent from cited evidence text")
        else:
            if q.evidence:
                problems.append(
                    f"{q.qid}: {q.category} query must not declare evidence")
            if q.expected_behavior not in ("abstain", "clarify_or_abstain"):
                problems.append(
                    f"{q.qid}: {q.category} query needs an abstain expected_behavior")

    missing_cats = REQUIRED_CATEGORIES - {q.category for q in queries}
    if missing_cats:
        problems.append(f"missing required categories: {sorted(missing_cats)}")
    return problems
