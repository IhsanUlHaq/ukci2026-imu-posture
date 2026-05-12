"""
subject_placement_consistency.py — Per-subject IMU placement consistency heatmap.

Shows that T9 + Thoracic Euler AngleX remains the best placement across
individual participants (not just in aggregate), supporting the claim that
T9 is universally superior.

For each participant, ranks T1/T6/T9 by mean RMSE over their trials.
Outputs a heatmap: rows = participants, columns = placements, colour = RMSE rank (1=best).

Outputs
-------
paper/figures/per_subject_placement.pdf

CLI
---
  python -m src.subject_placement_consistency [--results-dir DIR] [--output DIR]
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd

from . import config

warnings.filterwarnings("ignore")

BEST_METHOD = "thoracic_euler_anglex"


def run_subject_consistency(
    results_dir: Optional[str] = None,
    figures_dir: Optional[str] = None,
) -> None:
    if results_dir is None:
        results_dir = config.BASE_RESULTS_ROOT
    if figures_dir is None:
        figures_dir = os.path.join(config.PROJECT_ROOT, "paper", "figures")
    os.makedirs(figures_dir, exist_ok=True)

    detail_path = os.path.join(results_dir, "phase_metrics_detailed.csv")
    if not os.path.exists(detail_path):
        print(f"  WARNING: {detail_path} not found; skipping per-subject plot.")
        return

    df = pd.read_csv(detail_path)

    # Filter to best method
    if "method" in df.columns:
        df = df[df["method"] == BEST_METHOD]

    if df.empty:
        print("  WARNING: No data for best method; skipping.")
        return

    # Aggregate RMSE per (participant × placement)
    group_cols = ["participant_id", "placement"]
    avail = [c for c in group_cols if c in df.columns]
    if len(avail) < 2:
        print("  WARNING: Missing columns; skipping per-subject plot.")
        return

    rmse_col = "rmse_mean" if "rmse_mean" in df.columns else "rmse"
    pivot = (
        df.groupby(avail)[rmse_col]
        .mean()
        .unstack("placement")
    )

    # Ensure T1/T6/T9 column order
    for col in ["T1", "T6", "T9"]:
        if col not in pivot.columns:
            pivot[col] = np.nan
    pivot = pivot[["T1", "T6", "T9"]]

    # Rank by RMSE per participant (1 = lowest RMSE = best)
    rank_df = pivot.rank(axis=1, method="min")

    # Sort participants by participant ID
    pivot   = pivot.sort_index()
    rank_df = rank_df.sort_index()

    # ── RMSE heatmap ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(8, 5.5), gridspec_kw={"width_ratios": [1, 1]})

    cmap_rmse = plt.cm.RdYlGn_r
    cmap_rank = mcolors.ListedColormap(["#2CA02C", "#FFA500", "#D62728"])

    # Left: RMSE values
    im1 = axes[0].imshow(pivot.values, cmap=cmap_rmse,
                         aspect="auto", vmin=8, vmax=22)
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(["T1", "T6", "T9"], fontsize=9)
    axes[0].set_yticks(range(len(pivot)))
    axes[0].set_yticklabels(
        [f"P{int(p.split('-')[-1]):02d}" if '-' in str(p) else str(p)
         for p in pivot.index],
        fontsize=7
    )
    axes[0].set_title("Mean RMSE (°)", fontsize=9, pad=6)
    axes[0].set_xlabel("Placement", fontsize=8)
    axes[0].set_ylabel("Participant", fontsize=8)
    cbar1 = plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=7)

    for i in range(len(pivot)):
        for j, col in enumerate(["T1", "T6", "T9"]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                axes[0].text(j, i, f"{val:.1f}", ha="center", va="center",
                             fontsize=6, color="black" if val < 17 else "white")

    # Right: Rank (1=best=green)
    im2 = axes[1].imshow(rank_df.values, cmap=cmap_rank,
                         aspect="auto", vmin=0.5, vmax=3.5)
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["T1", "T6", "T9"], fontsize=9)
    axes[1].set_yticks(range(len(rank_df)))
    axes[1].set_yticklabels(
        [f"P{int(p.split('-')[-1]):02d}" if '-' in str(p) else str(p)
         for p in rank_df.index],
        fontsize=7
    )
    axes[1].set_title("Rank (1 = best)", fontsize=9, pad=6)
    axes[1].set_xlabel("Placement", fontsize=8)

    for i in range(len(rank_df)):
        for j in range(3):
            r = rank_df.values[i, j]
            if not np.isnan(r):
                axes[1].text(j, i, str(int(r)), ha="center", va="center",
                             fontsize=7, color="white")

    # Colour bar for rank with labels
    cbar2 = plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04,
                         ticks=[1, 2, 3])
    cbar2.ax.set_yticklabels(["1st", "2nd", "3rd"], fontsize=7)

    plt.suptitle(
        "Per-Participant IMU Placement Consistency\n(Thoracic Euler AngleX)",
        fontsize=10, y=1.01,
    )
    plt.tight_layout()

    path = os.path.join(figures_dir, "per_subject_placement.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")

    # Summarise T9 consistency
    t9_best_count = (rank_df["T9"] == 1).sum()
    print(f"\n  T9 ranked 1st for {t9_best_count}/{len(rank_df)} participants")


def _cli():
    parser = argparse.ArgumentParser(description="Per-subject placement consistency heatmap")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--figures-dir", default=None)
    args = parser.parse_args()
    run_subject_consistency(results_dir=args.results_dir, figures_dir=args.figures_dir)


if __name__ == "__main__":
    _cli()
