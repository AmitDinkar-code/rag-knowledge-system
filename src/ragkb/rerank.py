"""Cross-encoder reranking.

A bi-encoder scores a query and a passage independently, so it can never model
term interaction between them. A cross-encoder concatenates the pair and runs
full attention across both, which is far more accurate per pair and far more
expensive: cost is O(candidates) forward passes per query instead of one.

That is the whole trade. It is only worth paying if the first-stage pool
actually contains the right passage further down the list than the cut-off, so
the measured question is not "does reranking help" but "does it help enough,
at this pool depth, to justify the latency" -- answered in RERANKING.md.
"""
from __future__ import annotations

import logging
import threading
from typing import Sequence

from .config import RerankConfig, resolve_device

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    _lock = threading.Lock()

    def __init__(self, cfg: RerankConfig):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self._model = None
        self._tok = None

    def load(self) -> "CrossEncoderReranker":
        if self._model is not None:
            return self
        with self._lock:
            if self._model is not None:
                return self
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.cfg.model_name)
            m = AutoModelForSequenceClassification.from_pretrained(
                self.cfg.model_name, dtype=torch.float32)
            m.eval().to(self.device)
            self._model = m
            log.info("loaded cross-encoder %s on %s", self.cfg.model_name, self.device)
        return self

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float]:
        self.load()
        import torch
        if not passages:
            return []
        out: list[float] = []
        bs = max(1, self.cfg.batch_size)
        with torch.inference_mode():
            for i in range(0, len(passages), bs):
                batch = list(passages[i: i + bs])
                enc = self._tok([query] * len(batch), batch, padding=True, truncation=True,
                                max_length=self.cfg.max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self._model(**enc).logits
                # ms-marco cross-encoders emit a single relevance logit; a
                # 2-class head would emit two, so take the positive class.
                vals = logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]
                out.extend(vals.to("cpu", torch.float32).tolist())
        return out

    def rerank(self, query: str, hits, top_n: int):
        """Reorder hits by cross-encoder score. Original order breaks ties."""
        if not hits:
            return []
        pool = list(hits)[: self.cfg.input_top_k]
        scores = self.score_pairs(query, [h.text for h in pool])
        for h, s in zip(pool, scores):
            h.rerank_score = float(s)
        pool.sort(key=lambda h: (-(h.rerank_score if h.rerank_score is not None else -1e9),
                                 h.rank))
        return pool[: top_n]

    def describe(self) -> dict:
        return {"model": self.cfg.model_name, "device": self.device,
                "input_top_k": self.cfg.input_top_k,
                "output_top_n": self.cfg.output_top_n,
                "max_length": self.cfg.max_length}
