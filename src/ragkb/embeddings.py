"""Dense encoder built directly on transformers.

sentence-transformers is deliberately not a dependency. The pooling and
normalisation it applies are read from the model's own ``1_Pooling/config.json``
on the Hub and reproduced here, so switching encoders during the Phase 2 sweep
cannot silently apply the wrong pooling (all-MiniLM-L6-v2 is mean-pooled,
bge-small-en-v1.5 is CLS-pooled -- using mean on BGE quietly degrades recall).
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Sequence

import numpy as np

from .config import EmbeddingConfig, resolve_device

log = logging.getLogger(__name__)

# Asymmetric models expect an instruction on the query side only.
_KNOWN_QUERY_PREFIX = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-small-v2": "query: ",
}
_KNOWN_PASSAGE_PREFIX = {
    "intfloat/e5-small-v2": "passage: ",
}


def detect_pooling(model_name: str, default: str = "mean") -> str:
    """Read the model's declared pooling mode; fall back without failing."""
    try:
        from huggingface_hub import hf_hub_download
        cfg = json.load(open(hf_hub_download(model_name, "1_Pooling/config.json")))
        if cfg.get("pooling_mode_cls_token"):
            return "cls"
        if cfg.get("pooling_mode_mean_tokens"):
            return "mean"
        if cfg.get("pooling_mode_max_tokens"):
            return "max"
    except Exception as e:  # offline, or a plain transformers checkpoint
        log.debug("pooling config unavailable for %s (%s); using %s",
                  model_name, type(e).__name__, default)
    return default


class DenseEncoder:
    """Thread-safe lazy-loading encoder. The model is loaded once per process."""

    _lock = threading.Lock()

    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self._model = None
        self._tok = None
        self._pooling = cfg.pooling
        self.query_prefix = cfg.query_prefix or _KNOWN_QUERY_PREFIX.get(cfg.model_name, "")
        self.passage_prefix = cfg.passage_prefix or _KNOWN_PASSAGE_PREFIX.get(cfg.model_name, "")

    # -- lifecycle ---------------------------------------------------------
    def load(self) -> "DenseEncoder":
        if self._model is not None:
            return self
        with self._lock:
            if self._model is not None:
                return self
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            import torch
            from transformers import AutoModel, AutoTokenizer
            self._pooling = detect_pooling(self.cfg.model_name, self.cfg.pooling)
            self._tok = AutoTokenizer.from_pretrained(self.cfg.model_name)
            model = AutoModel.from_pretrained(self.cfg.model_name, dtype=torch.float32)
            model.eval().to(self.device)
            self._model = model
            log.info("loaded encoder %s pooling=%s device=%s dim=%d",
                     self.cfg.model_name, self._pooling, self.device, self.dim)
        return self

    @property
    def pooling(self) -> str:
        return self._pooling

    @property
    def dim(self) -> int:
        self.load()
        return int(self._model.config.hidden_size)

    @property
    def model_id(self) -> str:
        return self.cfg.model_name

    # -- encoding ----------------------------------------------------------
    def _pool(self, out, mask):
        import torch
        h = out.last_hidden_state
        if self._pooling == "cls":
            return h[:, 0]
        m = mask.unsqueeze(-1).to(h.dtype)
        if self._pooling == "max":
            return (h - 1e4 * (1 - m)).max(dim=1).values
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)

    def _encode(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        self.load()
        import torch
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs: list[np.ndarray] = []
        bs = max(1, self.cfg.batch_size)
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                batch = [prefix + (t or " ") for t in texts[i: i + bs]]
                enc = self._tok(batch, padding=True, truncation=True,
                                max_length=self.cfg.max_seq_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self._model(**enc)
                emb = self._pool(out, enc["attention_mask"])
                if self.cfg.normalize:
                    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                vecs.append(emb.to("cpu", torch.float32).numpy())
        return np.vstack(vecs).astype(np.float32)

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.passage_prefix)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, self.query_prefix)

    def describe(self) -> dict:
        self.load()
        return {
            "model": self.cfg.model_name,
            "pooling": self._pooling,
            "normalized": self.cfg.normalize,
            "dim": self.dim,
            "max_seq_length": self.cfg.max_seq_length,
            "device": self.device,
            "query_prefix": self.query_prefix,
        }
