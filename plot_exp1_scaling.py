#!/usr/bin/env python3
"""Generate publication-grade Figure for Experiment 1 (Empirical Scaling Law, N = 10^2 -> 3.28M)."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "/Users/birger/RenaissanceLabs/one-model-router"
RES_PATH = os.path.join(OUT_DIR, "exp1_scaling_results.json")
FIG_PATH = os.path.join(OUT_DIR, "paper", "figures", "fig_exp1_scaling_law.png")


def main():
    with open(RES_PATH, encoding="utf-8") as f:
        data = json.load(f)

    rows = data["scaling_law"]
    Ns = [r["N"] for r in rows]
    flat_ms = [r["flat_dense"]["p50_ms"] for r in rows]
    two_ms = [r["two_level"]["p50_ms"] for r in rows]
    four_ms = [r["four_level_btree"]["p50_ms"] for r in rows]

    flat_ram = [r["flat_dense"]["ram_fp32_mb"] for r in rows]
    flat_int8_ram = [r["flat_dense"]["ram_int8_mb"] for r in rows]
    four_ram = [r["four_level_btree"]["ram_mb"] for r in rows]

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)

    # Panel A: Routing Latency vs Catalog Scale N (log-log)
    ax1.plot(Ns, flat_ms, marker="o", lw=2.4, color="#9e2a2b", label="Flat Dense Scan (256-d, O(N))")
    ax1.plot(Ns, two_ms, marker="s", lw=2.0, color="#b07d2b", linestyle="--", label="2-Level Modality Partition (O(N/7))")
    ax1.plot(Ns, four_ms, marker="^", lw=2.6, color="#2d6a4f", label="4-Level Hierarchy + B-Tree (O(log N))")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Hugging Face Hub Catalog Size N (models)")
    ax1.set_ylabel("Median Routing Latency p50 (ms)")
    ax1.set_title("A. Routing Latency Scaling (10² → 3.28M Models)", fontweight="bold", pad=10)
    ax1.grid(True, which="both")
    ax1.legend(loc="upper left", frameon=True, facecolor="#fbf8f1", edgecolor="#c5b49a", fontsize=8.5)

    # Annotate speedup at 3.28M
    sp = rows[-1]["speedup_4lvl_vs_flat"]
    ax1.annotate(
        f"{sp:.0f}× faster\n({four_ms[-1]:.2f} ms vs {flat_ms[-1]:.1f} ms)",
        xy=(Ns[-1], four_ms[-1]),
        xytext=(Ns[-2] * 0.25, four_ms[-1] * 4.5),
        arrowprops=dict(arrowstyle="->", color="#2d6a4f", lw=1.4),
        fontsize=8.5,
        fontweight="bold",
        color="#1b4332",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e9f5ec", edgecolor="#2d6a4f"),
    )

    # Panel B: Router RAM Footprint vs Catalog Scale N (log-log)
    ax2.plot(Ns, flat_ram, marker="o", lw=2.4, color="#9e2a2b", label="Flat Dense Index (FP32, O(N·d))")
    ax2.plot(Ns, flat_int8_ram, marker="D", lw=1.8, color="#c97b63", linestyle=":", label="Flat Dense Index (int8, O(N·d))")
    ax2.plot(Ns, four_ram, marker="^", lw=2.6, color="#2d6a4f", label="4-Level Hierarchical Router (13.6 MB, O(1))")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Hugging Face Hub Catalog Size N (models)")
    ax2.set_ylabel("In-Memory Router Footprint (MB)")
    ax2.set_title("B. Memory Footprint Scaling (10² → 3.28M Models)", fontweight="bold", pad=10)
    ax2.grid(True, which="both")
    ax2.legend(loc="upper left", frameon=True, facecolor="#fbf8f1", edgecolor="#c5b49a", fontsize=8.5)

    ram_red = rows[-1]["ram_reduction_vs_flat_fp32"]
    ax2.annotate(
        f"{ram_red:.0f}× smaller RAM\n(13.6 MB vs {flat_ram[-1]:,.0f} MB)",
        xy=(Ns[-1], four_ram[-1]),
        xytext=(Ns[-2] * 0.12, four_ram[-1] * 0.18),
        arrowprops=dict(arrowstyle="->", color="#2d6a4f", lw=1.4),
        fontsize=8.5,
        fontweight="bold",
        color="#1b4332",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e9f5ec", edgecolor="#2d6a4f"),
    )

    fig.suptitle(
        "Experiment 1: Divide-and-Conquer Empirical Scaling Law across the 3.28M Hugging Face Hub",
        fontsize=12,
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
