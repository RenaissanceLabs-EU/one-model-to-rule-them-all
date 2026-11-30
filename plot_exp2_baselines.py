#!/usr/bin/env python3
"""Generate publication-grade Figure for Experiment 2 (Head-to-Head Router Baselines)."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"
RES_PATH = os.path.join(OUT_DIR, "exp2_baselines_results.json")
FIG_PATH = os.path.join(OUT_DIR, "paper", "figures", "fig_exp2_baselines.png")


def main():
    with open(RES_PATH, encoding="utf-8") as f:
        data = json.load(f)

    b2a = data["benchmark_2a_hub_catalog"]
    b2b = data["benchmark_2b_user_queries"]["methods"]

    plt.rcParams.update({
        "font.family": "serif",
        "axes.facecolor": "#fbf8f1",
        "figure.facecolor": "#f5efe0",
        "axes.edgecolor": "#4a3f35",
        "axes.labelcolor": "#261f1a",
        "xtick.color": "#261f1a",
        "ytick.color": "#261f1a",
        "grid.color": "#d8ccb8",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)

    # Panel A: Hub Catalog 43-Pipeline Routing (Accuracy vs Log Latency Pareto)
    pts_a = [
        ("Flat Dense Centroid", b2a["flat_dense_centroid"]["p50_ms"], b2a["flat_dense_centroid"]["top1"] * 100, "#7f8c8d", "D"),
        ("4-Lvl Hierarchy (13.6MB)", b2a["four_level_hier_tfidf"]["p50_ms"], b2a["four_level_hier_tfidf"]["top1"] * 100, "#2d6a4f", "^"),
        ("Hybrid (Hier + Dense)", b2a["hybrid_hier_plus_dense"]["p50_ms"], b2a["hybrid_hier_plus_dense"]["top1"] * 100, "#1b4332", "*"),
        ("Flat Dense 1-NN (3.2GB)", b2a["flat_dense_1nn_potion"]["p50_ms_at_3_28m"], b2a["flat_dense_1nn_potion"]["top1"] * 100, "#9e2a2b", "o"),
        ("LLM-as-Router (Qwen3-0.6B)", b2a["llm_as_router_qwen3_0_6b"]["p50_ms"], b2a["llm_as_router_qwen3_0_6b"]["top1"] * 100, "#b07d2b", "s"),
    ]
    for label, lat, acc, col, mk in pts_a:
        sz = 190 if mk == "*" else 100
        ax1.scatter([max(lat, 0.02)], [acc], s=sz, color=col, marker=mk, zorder=5, edgecolors="#261f1a", linewidths=0.8, label=f"{label} ({acc:.1f}%)")
        dx = 1.25 if lat < 30 else 0.55
        dy = 1.6 if "Hybrid" in label else (-3.2 if "Centroid" in label else 1.4)
        ax1.annotate(
            f"{acc:.1f}%",
            xy=(max(lat, 0.02), acc),
            xytext=(max(lat, 0.02) * dx, acc + dy),
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )
    ax1.set_xscale("log")
    ax1.set_ylim(10, 104)
    ax1.set_xlabel("Median Routing Latency p50 (ms, log scale)")
    ax1.set_ylabel("43-Pipeline Top-1 Accuracy (%)")
    ax1.set_title("A. Hub Catalog Routing: Accuracy vs. Latency Pareto", fontweight="bold", pad=10)
    ax1.grid(True, which="both")
    ax1.legend(loc="lower left", frameon=True, facecolor="#fbf8f1", edgecolor="#c5b49a", fontsize=7.6)

    # Panel B: 160 Natural-Language User Queries (Fine-Grained, Implicit, Multilingual)
    slices = ["A_finegrained", "B_implicit_noisy", "C_multilingual", "overall"]
    slice_labels = ["Fine-Grained\n(n=80)", "Implicit/Noisy\n(n=40)", "Multilingual\n(n=40)", "Overall\n(n=160)"]
    m_specs = [
        ("hier_tfidf", "4-Lvl TF-IDF (0.4ms)", "#6c9a8b"),
        ("dense_multilingual", "Multilingual Dense", "#9e2a2b"),
        ("hybrid_hier_dense", "Hybrid (Hier+Dense)", "#2d6a4f"),
        ("llm_qwen3_0_6b", "Qwen3-0.6B LLM", "#b07d2b"),
    ]
    x = np.arange(len(slices))
    w = 0.19
    for k, (mkey, mlabel, col) in enumerate(m_specs):
        vals = [
            b2b[mkey]["per_slice_top1"]["A_finegrained"] * 100,
            b2b[mkey]["per_slice_top1"]["B_implicit_noisy"] * 100,
            b2b[mkey]["per_slice_top1"]["C_multilingual"] * 100,
            b2b[mkey]["overall_top1"] * 100,
        ]
        bars = ax2.bar(x + (k - 1.5) * w, vals, width=w, color=col, edgecolor="#261f1a", linewidth=0.6, label=mlabel)
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.2,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#261f1a",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(slice_labels, fontsize=8.5)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Pipeline Top-1 Accuracy (%)")
    ax2.set_title("B. 160 Real-World User Queries by Difficulty Slice", fontweight="bold", pad=10)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper center", frameon=True, facecolor="#fbf8f1", edgecolor="#c5b49a", fontsize=7.8, ncol=2)

    fig.suptitle(
        "Experiment 2: Head-to-Head Router Baselines (Hierarchy vs. Dense Retrieval vs. Hybrid vs. LLM-as-Router)",
        fontsize=11.5,
        fontweight="bold",
        color="#261f1a",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    fig.savefig(FIG_PATH, dpi=220)
    plt.close(fig)
    print(f"WROTE -> {FIG_PATH}", flush=True)


if __name__ == "__main__":
    main()
