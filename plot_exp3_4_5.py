#!/usr/bin/env python3
"""Generate publication-grade figures for Experiments 3, 4, and 5."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"
FIG_DIR = os.path.join(OUT_DIR, "paper", "figures")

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


def plot_exp3_and_5():
    with open(os.path.join(OUT_DIR, "exp3_hybrid_220_results.json"), encoding="utf-8") as f:
        e3 = json.load(f)
    with open(os.path.join(OUT_DIR, "exp1_5_results.json"), encoding="utf-8") as f:
        e5 = json.load(f)["exp5_beam_and_temporal"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=220)

    # Panel A: Exp 3 220-Task Breakdown (5 Slices)
    labels = [
        "Fine-Grained\n(n=80)",
        "Implicit/Noisy\n(n=40)",
        "Multilingual\n(n=40)",
        "Omni-Modal\nDisambig (n=30)",
        "OOD AUROC\n(n=190)",
    ]
    vals = [
        e3["slice_a_finegrained"]["pipeline_top1"] * 100,
        e3["slice_b_implicit_noisy"]["pipeline_top1"] * 100,
        e3["slice_c_multilingual"]["pipeline_top1"] * 100,
        e3["slice_d_omni_disambiguation"]["omni_modal_l0_acc"] * 100,
        e3["slice_e_ood_abstention"]["id_vs_ood_auroc"] * 100,
    ]
    cols = ["#2d6a4f", "#52796f", "#1b4332", "#b07d2b", "#9e2a2b"]
    bars = ax1.bar(np.arange(len(labels)), vals, width=0.58, color=cols, edgecolor="#261f1a", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Accuracy / AUROC (%)")
    ax1.set_title("A. Exp 3: 220-Task Hybrid Stress Test (97.6% @ conf≥0.5)", fontweight="bold", pad=10)
    ax1.grid(True, axis="y")

    # Panel B: Exp 5 Beam-Search Recovery (No Modality Token) + Temporal Insertion Callout
    beams = e5["beam_search_no_modality_token"]["beams"]
    ks = [1, 2, 3, 7]
    top1 = [beams[f"beam_k{k}"]["top1_accuracy"] * 100 for k in ks]
    top3 = [beams[f"beam_k{k}"]["top3_accuracy"] * 100 for k in ks]
    x = np.arange(len(ks))
    ax2.plot(x, top3, marker="o", lw=2.4, color="#2d6a4f", label="Top-3 Pipeline Accuracy")
    ax2.plot(x, top1, marker="^", lw=2.2, color="#9e2a2b", linestyle="--", label="Top-1 Pipeline Accuracy")
    for i, (t1, t3) in enumerate(zip(top1, top3)):
        ax2.text(i, t3 + 0.6, f"{t3:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1b4332")
        ax2.text(i, t1 - 1.5, f"{t1:.2f}%", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#9e2a2b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"k={k}\n({'greedy' if k==1 else 'full' if k==7 else 'beam'})" for k in ks], fontsize=8.5)
    ax2.set_ylim(71, 95)
    ax2.set_ylabel("Accuracy without Modality Tokens (%)")
    ax2.set_title("B. Exp 5: Beam Recovery & Zero-Retrain Insertion", fontweight="bold", pad=10)
    ax2.grid(True)
    ax2.legend(loc="center right", frameon=True, facecolor="#fbf8f1", edgecolor="#c5b49a", fontsize=8.2)

    tmp = e5["temporal_leaf_insertion"]
    ax2.text(
        0.03,
        0.06,
        f"Temporal Holdout (post-{tmp['cutoff_date']}, n={tmp['n_future_test']:,}):\n"
        f"Zero-retrain Top-3 = {tmp['zero_retrain_top3']*100:.1f}% | 1k leaves inserted in {tmp['insert_1000_leaves_ms']:.1f} ms\n"
        f"({tmp['speedup_vs_retrain']:,.0f}× faster than {tmp['full_retrain_sec']:.1f}s full retrain)",
        transform=ax2.transAxes,
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e9f5ec", edgecolor="#2d6a4f"),
    )

    fig.suptitle(
        "Experiments 3 & 5: 220-Task Stress Test, OOD Abstention, Beam Recovery & Dynamic Hub Evolution",
        fontsize=11.3,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(FIG_DIR, "fig_exp3_5_ood_and_evolution.png")
    fig.savefig(p, dpi=220)
    plt.close(fig)
    print(f"WROTE -> {p}", flush=True)


def plot_exp4():
    with open(os.path.join(OUT_DIR, "exp4_end_to_end_results.json"), encoding="utf-8") as f:
        e4 = json.load(f)

    ov = e4["overall"]
    pp = e4["per_pipeline"]
    pipes = ["text-ranking", "sentence-similarity", "zero-shot-classification", "text-generation"]
    plabels = ["Text\nRanking", "Cross-Lingual\nSimilarity", "Zero-Shot\nClassification", "Math/Code\nGeneration", "Overall\n(n=80)"]

    mono = [pp[p]["monolithic_acc"] * 100 for p in pipes] + [ov["monolithic_acc"] * 100]
    routed = [pp[p]["routed_acc"] * 100 for p in pipes] + [ov["routed_acc"] * 100]
    oracle = [pp[p]["oracle_acc"] * 100 for p in pipes] + [ov["oracle_acc"] * 100]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=220)

    x = np.arange(len(plabels))
    w = 0.25
    b1 = ax1.bar(x - w, mono, width=w, color="#9e2a2b", edgecolor="#261f1a", lw=0.7, label="Monolithic Generalist (Qwen3-0.6B)")
    b2 = ax1.bar(x, routed, width=w, color="#2d6a4f", edgecolor="#261f1a", lw=0.7, label="Routed Specialist (One-Model Router)")
    b3 = ax1.bar(x + w, oracle, width=w, color="#b07d2b", edgecolor="#261f1a", lw=0.7, label="Oracle Specialist (Upper Bound)")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(plabels, fontsize=8.2)
    ax1.set_ylim(0, 132)
    ax1.set_ylabel("End-to-End Downstream Accuracy (%)")
    ax1.set_title("A. Downstream Accuracy: Monolithic vs. Routed vs. Oracle", fontweight="bold", pad=10)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper center", frameon=True, facecolor="#fbf8f1", edgecolor="#c5b49a", fontsize=7.6)

    # Panel B: Efficiency (Mean Latency ms & Mean Active Parameters M)
    metrics = ["Mean Latency\n(ms / task)", "Mean Active\nParams (M)"]
    mono_eff = [ov["monolithic_mean_ms"], ov["monolithic_params_m"]]
    routed_eff = [ov["routed_mean_ms"], ov["routed_mean_params_m"]]
    x2 = np.arange(len(metrics))
    w2 = 0.30
    bm = ax2.bar(x2 - w2 / 2, mono_eff, width=w2, color="#9e2a2b", edgecolor="#261f1a", lw=0.8, label="Monolithic Qwen3-0.6B")
    br = ax2.bar(x2 + w2 / 2, routed_eff, width=w2, color="#2d6a4f", edgecolor="#261f1a", lw=0.8, label="Routed Specialist (incl. router)")
    for bar in bm:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 12, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#9e2a2b")
    for bar in br:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 12, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b4332")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=9)
    ax2.set_ylim(0, max(mono_eff) * 1.25)
    ax2.set_ylabel("Cost (ms or Million Parameters)")
    ax2.set_title(
        f"B. Efficiency: {ov['speedup_vs_monolithic']:.1f}× Faster & {ov['param_reduction_factor']:.1f}× Fewer Active Params",
        fontweight="bold",
        pad=10,
    )
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", frameon=True, facecolor="#fbf8f1", edgecolor="#c5b49a", fontsize=8.2)

    fig.suptitle(
        f"Experiment 4: Live End-to-End Execution on 80 Verifiable Tasks (Routed {ov['routed_acc']*100:.1f}% vs. Monolithic {ov['monolithic_acc']*100:.1f}%, Regret {ov['routing_regret']*100:.1f}%)",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p = os.path.join(FIG_DIR, "fig_exp4_end_to_end.png")
    fig.savefig(p, dpi=220)
    plt.close(fig)
    print(f"WROTE -> {p}", flush=True)


if __name__ == "__main__":
    plot_exp3_and_5()
    plot_exp4()
