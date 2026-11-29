#!/usr/bin/env python3
"""Generate 4 publication-grade figures for 'One Model to Rule Them All'."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"
FIG_DIR = os.path.join(OUT_DIR, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

PAPER = "#fdfaf3"
PANEL = "#f6f0e2"
INK = "#1c1a17"
MUTED = "#6b6357"
GRID = "#e2d9c8"
GREEN = "#1f6f43"
GOLD = "#9a7a48"
SLATE = "#4a607a"
RUST = "#a84c35"
BLUE = "#2c5d8f"
PURPLE = "#6d4c7d"


def setup():
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def fig1_scaling_and_hub(ev):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor(PAPER)

    N = np.logspace(2, 7, 200)
    flat_ops = N
    hier_b10 = 10.0 * np.ceil(np.log(N) / np.log(10.0))
    hier_b8 = 8.0 * np.ceil(np.log(N) / np.log(8.0))

    ax1.plot(N, flat_ops, color=RUST, linewidth=2.4, label="Flat Router: O(N)")
    ax1.plot(N, hier_b10, color=GREEN, linewidth=2.4, label="Hierarchical Router (b=10): O(b log_b N)")
    ax1.plot(N, hier_b8, color=BLUE, linewidth=1.8, linestyle="--", label="Hierarchical Router (b=8)")
    ax1.axvline(3.278e6, color=GOLD, linestyle=":", linewidth=1.8)
    ax1.scatter([3.278e6], [3.278e6], color=RUST, s=55, zorder=5)
    ax1.scatter([3.278e6], [70], color=GREEN, s=65, zorder=5)
    ax1.annotate(
        "HF Hub (3.28M models)\nFlat: 3.28M vs Tree: ~70 ops\n(46,800x reduction)",
        xy=(3.278e6, 70), xytext=(8e3, 1.2e3),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4),
        fontsize=8.4, fontweight="bold", color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PANEL, edgecolor=GOLD),
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Candidate Models on Hub (N, log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Routing Decision Operations (log scale)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Divide-and-Conquer Routing Complexity", fontsize=11.2, fontweight="bold", loc="left", pad=10)
    ax1.grid(True, which="both", color=GRID, linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.4, loc="upper left")

    # Panel B: Real HF Hub Modality distribution
    mod_names = {
        "text": "Text & Language\n(12 pipelines)",
        "vision": "Vision & 3D\n(11 pipelines)",
        "rl_robotics": "RL & Robotics\n(2 pipelines)",
        "multimodal": "Multimodal / Omni\n(7 pipelines)",
        "audio": "Audio & Speech\n(5 pipelines)",
        "video": "Video\n(3 pipelines)",
        "tabular_timeseries": "Tabular & Time-Series\n(3 pipelines)",
    }
    mc = ev["hub_stats"]["modality_hub_counts"]
    items = sorted(mc.items(), key=lambda kv: kv[1])
    y = np.arange(len(items))
    vals = [v for _, v in items]
    lbls = [mod_names.get(k, k) for k, _ in items]
    cols = [PURPLE, SLATE, GOLD, BLUE, RUST, GOLD, GREEN]
    ax2.barh(y, vals, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax2.text(v * 1.12, i, "%s" % f"{v:,}", va="center", ha="left", fontsize=8.6, fontweight="bold", color=INK)
    ax2.set_xscale("log")
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls, fontsize=8.7)
    ax2.set_xlabel("Tagged Hugging Face Models (log scale)", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(1e3, 3.5e6)
    ax2.set_title("B. Real HF Hub Omni-Modal Taxonomy (1.15M Tagged / 3.28M Total)", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="x", which="both", color=GRID, linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)

    fig.suptitle("One Model to Rule Them All: Logarithmic Scaling Over the 3.28M-Model Hugging Face Hub", fontsize=12.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "fig1_hub_and_scaling.png")
    plt.savefig(out, dpi=200, facecolor=PAPER)
    plt.close()
    print("Saved", out)


def fig2_hub_routing_eval(ev):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor(PAPER)

    # Panel A: Level-1 Per-Modality Accuracy + Meta-Decision Router
    l1 = ev["level1_per_modality"]
    entries = [
        ("Meta-Decision Hub\n(10 decision pipes)", 100.0 * ev["meta_decision_hub_router"]["top1_accuracy"], GREEN),
        ("RL & Robotics (b=2)", 100.0 * l1["rl_robotics"]["accuracy"], BLUE),
        ("Video (b=3)", 100.0 * l1["video"]["accuracy"], SLATE),
        ("Audio (b=5)", 100.0 * l1["audio"]["accuracy"], GOLD),
        ("Vision & 3D (b=11)", 100.0 * l1["vision"]["accuracy"], RUST),
        ("Multimodal (b=7)", 100.0 * l1["multimodal"]["accuracy"], PURPLE),
        ("Text & Lang (b=12)", 100.0 * l1["text"]["accuracy"], BLUE),
        ("Tabular & TS (b=3)", 100.0 * l1["tabular_timeseries"]["accuracy"], SLATE),
    ]
    entries.reverse()
    y = np.arange(len(entries))
    ax1.barh(y, [v for _, v, _ in entries], color=[c for _, _, c in entries], height=0.62)
    for i, (_, v, _) in enumerate(entries):
        ax1.text(v + 0.8, i, "%.1f%%" % v, va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax1.axvline(100.0 * ev["end_to_end_hierarchical"]["top1_accuracy"], color=INK, linestyle="--", linewidth=1.3, label="Overall 43-pipe Top-1 (90.7%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([n for n, _, _ in entries], fontsize=8.7)
    ax1.set_xlabel("Held-Out Routing Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax1.set_xlim(70, 104)
    ax1.set_title("A. Held-Out Accuracy per Modality Router (n=4,214)", fontsize=11.2, fontweight="bold", loc="left", pad=10)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.4, loc="lower right")

    # Panel B: Selective Accuracy vs Coverage curve
    sel = ev["end_to_end_hierarchical"]["selective_accuracy"]
    covs = [100.0] + [100.0 * sel[k]["coverage"] for k in ["0.5", "0.7", "0.85", "0.9", "0.95"]]
    accs = [100.0 * ev["end_to_end_hierarchical"]["top1_accuracy"]] + [100.0 * sel[k]["accuracy"] for k in ["0.5", "0.7", "0.85", "0.9", "0.95"]]
    thrs = ["All", "0.50", "0.70", "0.85", "0.90", "0.95"]

    ax2.plot(covs, accs, color=GREEN, marker="o", markersize=7, linewidth=2.4, label="Hierarchical Router (ECE=0.0105)")
    for c, a, t in zip(covs, accs, thrs):
        dy = 0.65 if t != "0.85" else -1.1
        ax2.annotate("τ=%s\n(%.1f%%)" % (t, a) if t != "All" else "All\n(90.7%)", xy=(c, a), xytext=(c - 3.5, a + dy), fontsize=7.9, fontweight="bold", color=INK)
    ax2.set_xlabel("Coverage (% of queries committed without abstention)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Selective Top-1 Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(58, 105)
    ax2.set_ylim(89, 100.8)
    ax2.set_title("B. Calibrated Abstention: Accuracy vs. Coverage", fontsize=11.2, fontweight="bold", loc="left", pad=10)
    ax2.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.6, loc="lower left")

    fig.suptitle("Empirical Evaluation on 4,214 Held-Out Hugging Face Hub Models (43 Pipelines, 4 μs/query)", fontsize=12.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(FIG_DIR, "fig2_hub_routing_eval.png")
    plt.savefig(out, dpi=200, facecolor=PAPER)
    plt.close()
    print("Saved", out)


def fig3_decision_hub_taxonomy(ev):
    dc = ev["hub_stats"]["decision_hub_counts"]
    items = sorted(dc.items(), key=lambda kv: kv[1])
    y = np.arange(len(items))
    lbls = [k for k, _ in items]
    vals = [v for _, v in items]
    cols = [GOLD if "zero-shot" in k else (RUST if "image" in k or "video" in k or "audio" in k else (SLATE if "tabular" in k else GREEN)) for k in lbls]

    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    fig.patch.set_facecolor(PAPER)
    ax.barh(y, vals, color=cols, height=0.64)
    for i, v in enumerate(vals):
        ax.text(v * 1.12, i, "%s" % f"{v:,}", va="center", ha="left", fontsize=8.8, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=9.0)
    ax.set_xlabel("Decision / Classification / Ranking Models on HF Hub (log scale)", fontsize=9.8, fontweight="bold")
    ax.set_xlim(500, 4e5)
    ax.set_title(
        "The 207,877 Decision Models on Hugging Face (Meta-Decision Router: 96.2% Top-1 · 99.5% Top-3)",
        fontsize=10.6, fontweight="bold", loc="left", pad=10,
    )
    ax.grid(axis="x", which="both", color=GRID, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, "fig3_decision_hub_taxonomy.png")
    plt.savefig(out, dpi=200, facecolor=PAPER)
    plt.close()
    print("Saved", out)


def fig4_frozen_proof():
    # Copy our already-verified museum-grade Gemma 4 + 3-Specialist Router figure!
    import shutil
    src = "/Users/birger/RenaissanceLabs/swedish-decision-gemma4/fused/assets/gemma4_and_router_results.png"
    dst = os.path.join(FIG_DIR, "fig4_frozen_specialist_proof.png")
    shutil.copy2(src, dst)
    print("Copied", dst)


def main():
    setup()
    ev = json.load(open(os.path.join(OUT_DIR, "hub_router_eval.json"), encoding="utf-8"))
    fig1_scaling_and_hub(ev)
    fig2_hub_routing_eval(ev)
    fig3_decision_hub_taxonomy(ev)
    fig4_frozen_proof()


if __name__ == "__main__":
    main()
