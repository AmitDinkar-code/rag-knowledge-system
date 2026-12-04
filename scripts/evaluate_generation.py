#!/usr/bin/env python3
"""Generation and grounding evaluation (Phase 5).

Runs the full pipeline over every evaluation query and scores the answer on
correctness, citation quality, groundedness and abstention behaviour.

  python3 scripts/evaluate_generation.py
  python3 scripts/evaluate_generation.py --no-rerank     # ablation
  python3 scripts/evaluate_generation.py --limit 10      # smoke run
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ragkb.config import Config, resolve_device        # noqa: E402
from ragkb.evalset import load_eval_queries            # noqa: E402
from ragkb.grounding import analyse_answer, keyword_recall  # noqa: E402
from ragkb.metrics import percentiles                  # noqa: E402
from ragkb.pipeline import RAGPipeline                 # noqa: E402
from ragkb.prompts import format_sources               # noqa: E402


def environment() -> dict:
    import torch
    return {"python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
            "torch": torch.__version__, "device": resolve_device("auto"),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--method", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--rerank", action="store_true",
                    help="enable the cross-encoder (off by default, as measured)")
    ap.add_argument("--fusion", default="weighted", choices=["rrf", "weighted"])
    ap.add_argument("--generator", default=None, help="override the generator model")
    ap.add_argument("--dense-weight", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--support-threshold", type=float, default=0.6)
    a = ap.parse_args()

    cfg = Config.from_env()
    cfg.embedding.model_name = a.embed_model
    if a.index_dir:
        cfg.paths.index_dir = pathlib.Path(a.index_dir)
        cfg.paths.db_path = cfg.paths.index_dir / "metadata.sqlite3"
    cfg.hybrid.method = a.fusion
    cfg.hybrid.dense_weight = a.dense_weight
    cfg.rerank.enabled = a.rerank
    cfg.generation.context_chunks = a.top_k
    if a.generator:
        cfg.generation.model_name = a.generator

    queries = load_eval_queries(ROOT / "eval" / "eval_queries.jsonl")
    if a.limit:
        queries = queries[: a.limit]

    print(f"loading pipeline (embed={a.embed_model}, method={a.method}, "
          f"rerank={cfg.rerank.enabled}, top_k={a.top_k}) ...", flush=True)
    t0 = time.perf_counter()
    pipe = RAGPipeline(cfg)
    pipe.warmup()
    print(f"warmup complete in {time.perf_counter() - t0:.1f}s\n", flush=True)

    rows: list[dict] = []
    latencies: list[float] = []
    gen_latencies: list[float] = []

    for i, q in enumerate(queries, start=1):
        res = pipe.answer(q.query, method=a.method, top_k=a.top_k,
                          rerank=cfg.rerank.enabled)
        latencies.append(res.timing["total_ms"])
        gen_latencies.append(res.timing["generation_ms"])

        hits = pipe.retriever.retrieve(q.query, method=a.method, top_k=a.top_k,
                                       rerank=cfg.rerank.enabled)
        _, mapping = format_sources(hits)
        source_texts = {m["label"]: h.text for m, h in zip(mapping, hits)}

        retrieved_keys = {(h.doc_id, h.section_number) for h in hits}
        cited_keys = {(c["doc_id"], c["section"]) for c in res.citations}
        gold = q.evidence_keys

        analysis = analyse_answer(res.answer, res.sources, source_texts,
                                  a.support_threshold)
        gen_stats = None

        row = {
            "qid": q.qid, "category": q.category, "query": q.query,
            "answerable": q.is_answerable,
            "abstained": res.abstained,
            "answer": res.answer,
            "citations": [c["citation"] for c in res.citations],
            "gold": sorted(f"{d} §{s}" for d, s in gold),
            "retrieved": [r["citation"] for r in res.retrieval],
            "evidence_retrieved": bool(gold & retrieved_keys) if gold else None,
            "keyword_recall": (None if not q.answer_keywords
                               else round(keyword_recall(res.answer, q.answer_keywords), 4)),
            "citation_valid": not analysis["unknown_labels"],
            "invalid_labels": analysis["unknown_labels"],
            "citation_correct": (bool(cited_keys & gold) if gold else None),
            "citation_completeness": (round(len(cited_keys & gold) / len(gold), 4)
                                      if gold else None),
            "n_citations": len(res.citations),
            "n_assertive_sentences": analysis["n_assertive"],
            "n_assertive_uncited": analysis["n_assertive_uncited"],
            "mean_support_ratio": analysis["mean_support_ratio"],
            "supported_sentence_rate": analysis["supported_sentence_rate"],
                        "warnings": res.warnings,
            "timing": res.timing,
            "sentences": analysis["sentences"],
        }
        rows.append(row)
        flag = ""
        if q.is_answerable and res.abstained:
            flag = "  <- abstained on answerable"
        if not q.is_answerable and not res.abstained:
            flag = "  <- ANSWERED when it should abstain"
        print(f"[{i}/{len(queries)}] {q.qid} {q.category:15s} "
              f"abstain={str(res.abstained):5s} cites={len(res.citations)} "
              f"kw={row['keyword_recall']} {res.timing['total_ms']:.0f}ms{flag}", flush=True)

    # ---- aggregate ---------------------------------------------------------
    ans = [r for r in rows if r["answerable"]]
    abst = [r for r in rows if not r["answerable"]]

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    answered = [r for r in ans if not r["abstained"]]
    summary = {
        "n_queries": len(rows),
        "n_answerable": len(ans),
        "n_abstain_expected": len(abst),

        "evidence_hit_rate": mean([1.0 if r["evidence_retrieved"] else 0.0 for r in ans]),
        "answer_rate_on_answerable": mean([0.0 if r["abstained"] else 1.0 for r in ans]),
        "abstention_rate_on_answerable": mean([1.0 if r["abstained"] else 0.0 for r in ans]),
        "correct_abstention_rate": mean([1.0 if r["abstained"] else 0.0 for r in abst]),
        "unsupported_answer_rate_on_abstain_queries": mean(
            [0.0 if r["abstained"] else 1.0 for r in abst]),

        "keyword_recall_answered": mean([r["keyword_recall"] for r in answered]),
        "keyword_recall_all_answerable": mean([r["keyword_recall"] for r in ans]),
        "citation_validity_rate": mean([1.0 if r["citation_valid"] else 0.0 for r in rows]),
        "citation_correctness_rate_answered": mean(
            [1.0 if r["citation_correct"] else 0.0 for r in answered]),
        "citation_completeness_answered": mean(
            [r["citation_completeness"] for r in answered]),
        "answers_with_zero_citations": sum(
            1 for r in answered if r["n_citations"] == 0),
        "mean_citations_per_answer": mean([float(r["n_citations"]) for r in answered]),
        "uncited_assertive_sentence_rate": mean(
            [r["n_assertive_uncited"] / max(1, r["n_assertive_sentences"])
             for r in answered]),
        "mean_support_ratio": mean([r["mean_support_ratio"] for r in answered]),
        "supported_sentence_rate": mean([r["supported_sentence_rate"] for r in answered]),

        "latency_ms": percentiles(latencies),
        "generation_latency_ms": percentiles(gen_latencies),
    }

    by_cat: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        sub_ans = [r for r in sub if not r["abstained"]]
        by_cat[cat] = {
            "n": len(sub),
            "abstention_rate": mean([1.0 if r["abstained"] else 0.0 for r in sub]),
            "evidence_hit_rate": mean(
                [1.0 if r["evidence_retrieved"] else 0.0 for r in sub
                 if r["evidence_retrieved"] is not None]),
            "keyword_recall": mean([r["keyword_recall"] for r in sub_ans]),
            "citation_correctness": mean(
                [1.0 if r["citation_correct"] else 0.0 for r in sub_ans
                 if r["citation_correct"] is not None]),
            "mean_support_ratio": mean([r["mean_support_ratio"] for r in sub_ans]),
        }

    config_block = {
        "embed_model": a.embed_model, "method": a.method, "fusion": a.fusion,
        "dense_weight": a.dense_weight, "rerank": cfg.rerank.enabled,
        "reranker": cfg.rerank.model_name if cfg.rerank.enabled else None,
        "generator": cfg.generation.model_name, "top_k": a.top_k,
        "temperature": cfg.generation.temperature,
        "support_threshold": a.support_threshold,
        "index_dir": str(cfg.paths.index_dir),
    }

    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    (outdir / f"generation_{a.tag}_raw.json").write_text(json.dumps(
        {"environment": environment(), "config": config_block,
         "summary": summary, "by_category": by_cat, "per_query": rows}, indent=2))

    with open(outdir / f"generation_{a.tag}_per_query.csv", "w", newline="") as f:
        cols = ["qid", "category", "answerable", "abstained", "evidence_retrieved",
                "keyword_recall", "citation_valid", "citation_correct",
                "citation_completeness", "n_citations", "n_assertive_sentences",
                "n_assertive_uncited", "mean_support_ratio", "supported_sentence_rate"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\n=== SUMMARY ===")
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k:44s} p50={v['p50']:.1f} p95={v['p95']:.1f} p99={v['p99']:.1f}")
        else:
            print(f"  {k:44s} {v}")
    print("\n=== BY CATEGORY ===")
    print(f"  {'category':16s} {'n':>3s} {'abstain':>8s} {'evid_hit':>9s} "
          f"{'kw_recall':>10s} {'cite_corr':>10s} {'support':>8s}")
    for c, v in by_cat.items():
        print(f"  {c:16s} {v['n']:3d} {str(v['abstention_rate']):>8s} "
              f"{str(v['evidence_hit_rate']):>9s} {str(v['keyword_recall']):>10s} "
              f"{str(v['citation_correctness']):>10s} {str(v['mean_support_ratio']):>8s}")
    print(f"\nwrote {outdir / f'generation_{a.tag}_raw.json'}")
    print("GENERATION_EVAL_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
