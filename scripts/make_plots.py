#!/usr/bin/env python3
"""Render the evaluation figures from the committed results files.

Every figure is generated from `results/*.json` rather than from numbers typed
into the script, so a plot cannot drift away from the data it claims to show.
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
INK, GRID = "#222222", "#dddddd"
BLUE, ORANGE, GREY, RED = "#3d6fb4", "#d9822b", "#9aa0a6", "#c0392b"


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=11, color=INK, pad=10)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.tick_params(labelsize=8, colors=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def fig_retrieval_comparison() -> None:
    """Quality of the main retrieval configurations, on one axis."""
    runs = {}
    for suite in ("dense", "hybrid", "final"):
        for r in load(f"retrieval_{suite}_raw.json")["runs"]:
            runs[r["config"]["name"]] = r["aggregate"]
    picks = [("bm25_only", "BM25 only"), ("dense_minilm_c220", "Dense MiniLM\n(baseline)"),
             ("dense_bge_c220", "Dense BGE"), ("final_weighted_0.5", "Hybrid BGE+BM25"),
             ("final_weighted_0.5_rerank10", "Hybrid + rerank")]
    picks = [(k, l) for k, l in picks if k in runs]
    metrics = [("recall@5", "Recall@5", BLUE), ("mrr", "MRR", ORANGE),
               ("ndcg@10", "nDCG@10", GREY)]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    width, x = 0.26, range(len(picks))
    for i, (key, label, colour) in enumerate(metrics):
        vals = [runs[k].get(key, 0) for k, _ in picks]
        pos = [p + (i - 1) * width for p in x]
        bars = ax.bar(pos, vals, width, label=label, color=colour)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", fontsize=7, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels([l for _, l in picks], fontsize=8)
    ax.set_ylim(0, 0.85)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    _style(ax, "Retrieval quality by configuration (52 answerable queries)", "score")
    fig.tight_layout()
    fig.savefig(OUT / "retrieval_comparison.png", dpi=160)
    plt.close(fig)


def fig_significance() -> None:
    """Effect sizes with 95% intervals. An interval crossing zero is not a finding."""
    files = [("compare_minilm_vs_bge.json", "MiniLM → BGE\n(encoder)"),
             ("compare_bm25_vs_hybrid.json", "BM25 → hybrid\n(weak stage)"),
             ("compare_rerank_minilm.json", "rerank off → on\n(weak stage)"),
             ("compare_rerank_bge.json", "rerank off → on\n(strong stage)"),
             ("compare_dense_vs_hybrid.json", "dense → hybrid\n(strong stage)")]
    rows = []
    for name, label in files:
        p = ROOT / "results" / name
        if not p.exists():
            continue
        m = json.loads(p.read_text())["metrics"]["recall@5"]
        rows.append((label, m["difference"], m["ci95_low"], m["ci95_high"],
                     m["significant"]))

    fig, ax = plt.subplots(figsize=(8, 4.0))
    ys = range(len(rows))
    for y, (label, diff, lo, hi, sig) in zip(ys, rows):
        colour = BLUE if sig else GREY
        ax.plot([lo, hi], [y, y], color=colour, linewidth=2.4, solid_capstyle="round")
        ax.plot([diff], [y], "o", color=colour, markersize=7)
        ax.text(hi + 0.008, y, "significant" if sig else "not distinguishable",
                va="center", fontsize=7.5, color=colour)
    ax.axvline(0, color=RED, linewidth=1.1, linestyle="--")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(-0.14, 0.36)
    _style(ax, "Change in Recall@5 with 95% bootstrap intervals (52 paired queries)",
           "")
    ax.set_xlabel("absolute change in Recall@5", fontsize=9, color=INK)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    fig.tight_layout()
    fig.savefig(OUT / "significance_intervals.png", dpi=160)
    plt.close(fig)


def fig_rerank_tradeoff() -> None:
    """The quality/latency trade at increasing candidate depth, both stages."""
    weak = {r["config"]["name"]: r for r in load("retrieval_rerank_raw.json")["runs"]}
    strong = {r["config"]["name"]: r for r in load("retrieval_final_raw.json")["runs"]}
    series = [
        ("weak first stage (MiniLM)", ORANGE,
         [("rerank_off", 0), ("rerank_in10", 10), ("rerank_in20", 20),
          ("rerank_in30", 30), ("rerank_in50", 50)], weak),
        ("strong first stage (BGE)", BLUE,
         [("final_weighted_0.5", 0), ("final_weighted_0.5_rerank10", 10),
          ("final_weighted_0.5_rerank20", 20), ("final_weighted_0.5_rerank30", 30),
          ("final_weighted_0.5_rerank50", 50)], strong),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0))
    for label, colour, pts, src in series:
        pts = [(k, d) for k, d in pts if k in src]
        depths = [d for _, d in pts]
        ax1.plot(depths, [src[k]["aggregate"]["recall@5"] for k, _ in pts],
                 "o-", color=colour, label=label, linewidth=1.8, markersize=5)
        ax2.plot(depths, [src[k]["latency_ms"]["p50"] for k, _ in pts],
                 "o-", color=colour, label=label, linewidth=1.8, markersize=5)
    _style(ax1, "Quality vs candidate depth", "Recall@5")
    ax1.set_xlabel("candidates scored by the cross-encoder", fontsize=8, color=INK)
    ax1.legend(frameon=False, fontsize=7.5)
    _style(ax2, "Latency cost vs candidate depth", "p50 latency (ms)")
    ax2.set_xlabel("candidates scored by the cross-encoder", fontsize=8, color=INK)
    ax2.set_yscale("log")
    ax2.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "reranking_tradeoff.png", dpi=160)
    plt.close(fig)


def fig_category_breakdown() -> None:
    """Where the system is strong and weak, by question type."""
    gen = load("generation_main_raw.json")["by_category"]
    final = {r["config"]["name"]: r for r in load("retrieval_final_raw.json")["runs"]}
    by_cat = final["final_weighted_0.5"]["by_category"]
    cats = [c for c in ("numerical", "direct_lookup", "exact_term", "multi_hop",
                        "multi_document", "semantic") if c in by_cat]

    fig, ax = plt.subplots(figsize=(9, 4.2))
    width, x = 0.38, range(len(cats))
    r5 = [by_cat[c]["recall@5"] for c in cats]
    ev = [gen[c]["evidence_hit_rate"] or 0 for c in cats]
    b1 = ax.bar([p - width / 2 for p in x], r5, width, label="Recall@5 (retrieval)",
                color=BLUE)
    b2 = ax.bar([p + width / 2 for p in x], ev, width,
                label="Evidence hit rate (end-to-end)", color=ORANGE)
    for bars, vals in ((b1, r5), (b2, ev)):
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", fontsize=7, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax, "Performance by question type (5–15 queries each; indicative only)",
           "score")
    fig.tight_layout()
    fig.savefig(OUT / "category_breakdown.png", dpi=160)
    plt.close(fig)


def fig_latency_budget() -> None:
    """Where the time actually goes."""
    rep = load("latency_report.json")["scenarios"]
    names = [("retrieval_bm25", "BM25"), ("retrieval_dense", "Dense"),
             ("retrieval_hybrid", "Hybrid"),
             ("retrieval_hybrid_rerank10", "Hybrid\n+rerank@10"),
             ("retrieval_hybrid_rerank30", "Hybrid\n+rerank@30"),
             ("end_to_end_with_generation", "End-to-end\n(generation)")]
    names = [(k, l) for k, l in names if k in rep]
    vals = [rep[k]["total"]["p50"] for k, _ in names]

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    colours = [BLUE] * 3 + [ORANGE] * 2 + [RED]
    bars = ax.bar(range(len(vals)), vals, 0.6, color=colours[: len(vals)])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15,
                f"{v:,.1f} ms" if v < 1000 else f"{v / 1000:,.1f} s",
                ha="center", fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([l for _, l in names], fontsize=8)
    _style(ax, "p50 latency by stage (log scale)", "milliseconds")
    fig.tight_layout()
    fig.savefig(OUT / "latency_budget.png", dpi=160)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    figures = [fig_retrieval_comparison, fig_significance, fig_rerank_tradeoff,
               fig_category_breakdown, fig_latency_budget]
    made = []
    for fn in figures:
        try:
            fn()
            made.append(fn.__name__)
        except Exception as e:                                  # noqa: BLE001
            print(f"  ! {fn.__name__} failed: {type(e).__name__}: {e}")
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.relative_to(ROOT)}  ({p.stat().st_size // 1024} KB)")
    if len(made) != len(figures):
        return 1
    print("PLOTS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
