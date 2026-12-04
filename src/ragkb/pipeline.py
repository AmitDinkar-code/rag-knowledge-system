"""End-to-end RAG pipeline: query -> retrieval -> reranking -> grounded answer.

This is the single object the API and the evaluation scripts share, so that what
is measured offline is the same code path that serves a request.
"""
from __future__ import annotations

import dataclasses
import logging
import time
import uuid
from typing import Sequence

from .config import Config
from .embeddings import DenseEncoder
from .generate import AnswerGenerator
from .retrieval import Hit, Retriever, RetrievalTiming

log = logging.getLogger(__name__)


def _merge_citations(cited: list[dict]) -> list[dict]:
    merged: dict[tuple[str, str], dict] = {}
    for c in cited:
        key = (c["doc_id"], c["section_number"])
        if key not in merged:
            merged[key] = {"label": c["label"], "labels": [c["label"]],
                           "citation": c["citation"], "doc_id": c["doc_id"],
                           "section": c["section_number"],
                           "section_title": c["section_title"]}
        else:
            merged[key]["labels"].append(c["label"])
    return list(merged.values())


@dataclasses.dataclass
class QueryResult:
    request_id: str
    question: str
    answer: str
    abstained: bool
    citations: list[dict]
    sources: list[dict]
    retrieval: list[dict]
    timing: dict
    warnings: list[str]
    model: dict

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class RAGPipeline:
    def __init__(self, cfg: Config, retriever: Retriever | None = None,
                 generator: AnswerGenerator | None = None):
        self.cfg = cfg
        self.retriever = retriever or Retriever(cfg, DenseEncoder(cfg.embedding))
        # The generator borrows the BM25 IDF table so it can tell a rare,
        # claim-bearing term from ordinary vocabulary when verifying evidence.
        self.generator = generator or AnswerGenerator(
            cfg.generation, idf=getattr(self.retriever.bm25, "idf", None))

    def warmup(self) -> "RAGPipeline":
        self.retriever.warmup()
        self.generator.warmup()
        return self

    def retrieve(self, question: str, *, method: str = "hybrid",
                 top_k: int | None = None, rerank: bool | None = None,
                 rfc_filter: Sequence[int] | None = None,
                 timing: RetrievalTiming | None = None) -> list[Hit]:
        return self.retriever.retrieve(
            question, method=method, top_k=top_k or self.cfg.generation.context_chunks,
            rerank=rerank, rfc_filter=rfc_filter, timing=timing)

    def answer(self, question: str, *, method: str = "hybrid",
               top_k: int | None = None, rerank: bool | None = None,
               rfc_filter: Sequence[int] | None = None,
               request_id: str | None = None, generate: bool = True) -> QueryResult:
        rid = request_id or uuid.uuid4().hex[:12]
        warnings: list[str] = []
        t = RetrievalTiming()
        t_all = time.perf_counter()

        if not question or not question.strip():
            raise ValueError("question must not be empty")

        k = top_k or self.cfg.generation.context_chunks
        hits = self.retrieve(question, method=method, top_k=k, rerank=rerank,
                             rfc_filter=rfc_filter, timing=t)
        if not hits:
            warnings.append("retrieval returned no candidates")

        if not generate:
            gen = None
            answer_text, abstained = "", True
        else:
            gen = self.generator.answer(question, hits)
            answer_text, abstained = gen.answer, gen.abstained
            if gen.parse_failed:
                warnings.append("generator output was not parseable; abstained")
            if gen.repaired_claims:
                warnings.append(
                    f"{len(gen.repaired_claims)} claim citation(s) were re-attributed "
                    f"to the retrieved source that actually supports them")
            if gen.dropped_claims:
                warnings.append(
                    f"{len(gen.dropped_claims)} proposed claim(s) failed verification "
                    f"and were removed from the answer")
            if gen.invalid_citations:
                warnings.append(
                    f"answer cited unknown source label(s): {gen.invalid_citations}")
            if gen.injection_signals:
                warnings.append(
                    "instruction-like text detected in retrieved passages: "
                    + ", ".join(s["citation"] for s in gen.injection_signals))

        total_ms = (time.perf_counter() - t_all) * 1000
        timing = t.to_dict()
        timing["generation_ms"] = round(gen.generation_ms, 3) if gen else 0.0
        timing["total_ms"] = round(total_ms, 3)

        result = QueryResult(
            request_id=rid, question=question,
            answer=answer_text, abstained=abstained,
            # Several retrieved chunks can belong to one section, so two labels
            # may resolve to the same citation. Merge them: the reader wants one
            # reference per distinct section, with every label that pointed at it.
            citations=_merge_citations(gen.cited_sources if gen else []),
            sources=[{"label": s["label"], "citation": s["citation"],
                      "doc_id": s["doc_id"], "section": s["section_number"],
                      "section_title": s["section_title"], "rank": s["rank"]}
                     for s in (gen.sources if gen else [])],
            retrieval=[{"rank": h.rank, "chunk_id": h.chunk_id, "citation": h.citation,
                        "doc_id": h.doc_id, "section": h.section_number,
                        "section_title": h.section_title, "score": round(h.score, 6),
                        "dense_rank": h.dense_rank, "bm25_rank": h.bm25_rank,
                        "rerank_score": (round(h.rerank_score, 4)
                                         if h.rerank_score is not None else None)}
                       for h in hits],
            timing=timing, warnings=warnings,
            model={"embedding": self.cfg.embedding.model_name,
                   "reranker": (self.cfg.rerank.model_name
                                if (rerank if rerank is not None
                                    else self.cfg.rerank.enabled) else None),
                   "generator": self.cfg.generation.model_name if generate else None,
                   "retrieval_method": method})
        log.info("request=%s method=%s hits=%d abstained=%s total_ms=%.1f",
                 rid, method, len(hits), abstained, total_ms)
        return result

    def close(self) -> None:
        self.retriever.close()
