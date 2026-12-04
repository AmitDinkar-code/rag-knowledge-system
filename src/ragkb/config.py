"""Central configuration. Every tunable the evaluation sweeps lives here.

Values may be overridden by environment variables prefixed with ``RAGKB_``.
"""
from __future__ import annotations

import os
import pathlib
from dataclasses import dataclass, field, asdict
from typing import Any, Literal

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _env(name: str, default: Any, cast=str) -> Any:
    raw = os.environ.get(f"RAGKB_{name}")
    if raw is None:
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass
class ChunkConfig:
    """Section-aware chunking parameters, measured in whitespace tokens."""

    target_tokens: int = 220
    overlap_tokens: int = 40
    min_tokens: int = 24          # below this a chunk is merged forward
    max_tokens: int = 512         # hard ceiling: keeps us inside the encoder window

    def __post_init__(self) -> None:
        if self.overlap_tokens >= self.target_tokens:
            raise ValueError("overlap_tokens must be smaller than target_tokens")
        if self.target_tokens > self.max_tokens:
            raise ValueError("target_tokens must not exceed max_tokens")


@dataclass
class EmbeddingConfig:
    # Selected by measurement, not preference: BGE-small beat all-MiniLM-L6-v2 on
    # 5 of 6 retrieval metrics with 95% bootstrap intervals excluding zero
    # (Recall@5 +23.3%, MRR +22.2%). See RETRIEVAL_BASELINE.md.
    model_name: str = "BAAI/bge-small-en-v1.5"
    pooling: Literal["mean", "cls"] = "mean"
    normalize: bool = True        # L2 -> inner product == cosine similarity
    max_seq_length: int = 512
    batch_size: int = 64
    device: str = "auto"          # auto -> mps, else cpu
    query_prefix: str = ""        # bge models want "Represent this sentence..."
    passage_prefix: str = ""


@dataclass
class BM25Config:
    k1: float = 1.2
    b: float = 0.75
    use_stemming: bool = True
    expand_compounds: bool = True
    min_token_length: int = 1


@dataclass
class HybridConfig:
    # Weighted fusion is the default over RRF because it measured better on the
    # MiniLM sweep and no worse on BGE. Note honestly that on the final BGE
    # configuration, hybrid is NOT distinguishable from dense-only on this
    # evaluation set; it is kept because BM25 covers exact-identifier queries,
    # a known dense failure mode that 52 queries cannot resolve. See
    # HYBRID_RETRIEVAL.md.
    method: Literal["rrf", "weighted"] = "weighted"
    rrf_k: int = 60
    dense_weight: float = 0.5     # only used by "weighted"
    candidate_depth: int = 50     # how deep each retriever contributes


@dataclass
class RerankConfig:
    # OFF by default. Measured: over the weak MiniLM first stage the cross-encoder
    # improved Recall@5 by 11.8% (95% CI [+0.003, +0.147]); over the stronger
    # BGE first stage NO metric moved beyond noise, while p50 latency rose from
    # ~15 ms to ~114 ms. It remains available per request. See RERANKING.md.
    enabled: bool = False
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    input_top_k: int = 30         # candidates fed to the cross-encoder
    output_top_n: int = 5         # survivors passed to the generator
    batch_size: int = 32
    max_length: int = 384
    device: str = "auto"


@dataclass
class GenerationConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_new_tokens: int = 320
    temperature: float = 0.0      # greedy: deterministic, reproducible evaluation
    context_chunks: int = 5
    max_context_tokens: int = 2600
    device: str = "auto"
    timeout_seconds: float = 120.0
    abstain_marker: str = "INSUFFICIENT_EVIDENCE"


@dataclass
class Paths:
    corpus_dir: pathlib.Path = REPO_ROOT / "data" / "corpus"
    index_dir: pathlib.Path = REPO_ROOT / "data" / "index"
    db_path: pathlib.Path = REPO_ROOT / "data" / "index" / "metadata.sqlite3"
    results_dir: pathlib.Path = REPO_ROOT / "results"
    eval_dir: pathlib.Path = REPO_ROOT / "eval"
    log_dir: pathlib.Path = REPO_ROOT / "data" / "logs"


@dataclass
class Config:
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    bm25: BM25Config = field(default_factory=BM25Config)
    hybrid: HybridConfig = field(default_factory=HybridConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    paths: Paths = field(default_factory=Paths)
    top_k: int = 10

    @classmethod
    def from_env(cls) -> "Config":
        c = cls()
        c.chunk.target_tokens = _env("CHUNK_TOKENS", c.chunk.target_tokens, int)
        c.chunk.overlap_tokens = _env("CHUNK_OVERLAP", c.chunk.overlap_tokens, int)
        c.embedding.model_name = _env("EMBED_MODEL", c.embedding.model_name)
        c.rerank.enabled = _env("RERANK", c.rerank.enabled, bool)
        c.generation.model_name = _env("LLM_MODEL", c.generation.model_name)
        c.top_k = _env("TOP_K", c.top_k, int)
        return c

    def to_dict(self) -> dict:
        d = asdict(self)
        d["paths"] = {k: str(v) for k, v in d["paths"].items()}
        return d


def resolve_device(requested: str) -> str:
    """Pick the best available torch device without importing torch eagerly."""
    if requested != "auto":
        return requested
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
