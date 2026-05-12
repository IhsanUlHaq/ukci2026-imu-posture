"""
interrater_agreement.py — Inter-rater agreement between MediaPipe and YOLO pose estimators.

Computes for each aligned (MediaPipe, YOLO) angle pair:
  - Pearson correlation coefficient and p-value
  - RMSE and MAE
  - Intraclass Correlation Coefficient ICC(2,1) using pingouin
  - Bland-Altman bias and limits of agreement

Outputs
-------
results/interrater_agreement.csv
paper/figures/interrater_ba.pdf   — Bland-Altman plot

CLI
---
  python -m src.interrater_agreement [--data-root PATH] [--output DIR]
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import pearsonr

from . import config

_PARTICIPANT_RE = re.compile(r"^Participant-\d+$", re.IGNORECASE)
_TRIAL_RE       = re.compile(r"^Trial-(\d+)$",    re.IGNORECASE)


def _collect_paired_angles(data_root: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Walk all trials and collect synchronised (MediaPipe, YOLO) angle pairs.
    Returns (mp_vals, yolo_vals, trial_ids).
    """
    mp_all:   List[np.ndarray] = []
    yolo_all: List[np.ndarray] = []
    trial_ids: List[str] = []

    for p_dir in sorted(os.listdir(data_root)):
        if not _PARTICIPANT_RE.match(p_dir):
            continue
        p_path = os.path.join(data_root, p_dir)
        for placement in os.listdir(p_path):
            pl_path = os.path.join(p_path, placement)
            if not os.path.isdir(pl_path):
                continue
            for t_dir in sorted(os.listdir(pl_path)):
                m = _TRIAL_RE.match(t_dir)
                if not m:
                    continue
                trial_path = os.path.join(pl_path, t_dir)
                mp_csv   = os.path.join(trial_path, "mediapipe_angles.csv")
                yolo_csv = os.path.join(trial_path, "yolo_angles.csv")

                if not (os.path.exists(mp_csv) and os.path.exists(yolo_csv)):
                    continue

                mp_df   = pd.read_csv(mp_csv)
                yolo_df = pd.read_csv(yolo_csv)

                if "trunk_angle_degrees" not in mp_df.columns:
                    continue
                if "trunk_angle_degrees" not in yolo_df.columns:
                    continue

                # Align by frame count (min overlap)
                n = min(len(mp_df), len(yolo_df))
                if n < 10:
                    continue

                mp_vals   = mp_df["trunk_angle_degrees"].values[:n]
                yolo_vals = yolo_df["trunk_angle_degrees"].values[:n]

                # Remove rows where either is NaN
                mask = ~(np.isnan(mp_vals) | np.isnan(yolo_vals))
                if mask.sum() < 10:
                    continue

                mp_all.append(mp_vals[mask])
                yolo_all.append(yolo_vals[mask])
                tid = f"{p_dir}/{placement}/Trial-{m.group(1)}"
                trial_ids.extend([tid] * mask.sum())

    if not mp_all:
        return np.array([]), np.array([]), []

    return np.concatenate(mp_all), np.concatenate(yolo_all), trial_ids


def compute_icc(mp_vals: np.ndarray, yolo_vals: np.ndarray) -> Dict:
    """Compute ICC(2,1) using pingouin."""
    n = len(mp_vals)
    icc_df = pg.intraclass_corr(
        data=pd.DataFrame({
            "subject":  np.arange(n),
            "rater":    ["MediaPipe"] * n + ["YOLO"] * n,
            "score":    np.concatenate([mp_vals, yolo_vals]),
        }),
        targets="subject", raters="rater", ratings="score",
    )
    icc21 = icc_df[icc_df["Type"] == "ICC2"].iloc[0]
    return {
        "icc":    float(icc21["ICC"]),
        "ci_lo":  float(icc21["CI95%"][0]),
        "ci_hi":  float(icc21["CI95%"][1]),
        "p_value": float(icc21["pval"]),
    }


def bland_altman_stats(
    mp_vals: np.ndarray, yolo_vals: np.ndarray
) -> Dict:
    diff   = mp_vals - yolo_vals
    mean_v = (mp_vals + yolo_vals) / 2.0
    bias   = float(np.mean(diff))
    sd     = float(np.std(diff, ddof=1))
    loa_lo = bias - 1.96 * sd
    loa_hi = bias + 1.96 * sd
    return {
        "bias":   bias,
        "sd":     sd,
        "loa_lo": loa_lo,
        "loa_hi": loa_hi,
        "mean_vals": mean_v,
        "diff":      diff,
    }


def plot_bland_altman(
    mp_vals: np.ndarray,
    yolo_vals: np.ndarray,
    ba: Dict,
    output_dir: str,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4))

    ax.scatter(ba["mean_vals"], ba["diff"],
               alpha=0.25, s=6, color="#4878CF", rasterized=True)

    ax.axhline(ba["bias"],   color="#D62728", linewidth=1.5, linestyle="-",
               label=f"Bias = {ba['bias']:.1f}°")
    ax.axhline(ba["loa_hi"], color="#D62728", linewidth=1.0, linestyle="--",
               label=f"+1.96 SD = {ba['loa_hi']:.1f}°")
    ax.axhline(ba["loa_lo"], color="#D62728", linewidth=1.0, linestyle="--",
               label=f"−1.96 SD = {ba['loa_lo']:.1f}°")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")

    ax.set_xlabel("Mean of MediaPipe & YOLO (°)", fontsize=10)
    ax.set_ylabel("MediaPipe − YOLO (°)", fontsize=10)
    ax.set_title("Bland-Altman: MediaPipe vs YOLO Reference", fontsize=10)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.8)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    path = os.path.join(output_dir, "interrater_ba.pdf")
    fig.savefig(path, bbox_inches="tight", dpi=300)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


def run_interrater_agreement(
    data_root: Optional[str] = None,
    output_dir: Optional[str] = None,
    figures_dir: Optional[str] = None,
) -> pd.DataFrame:
    resolved_root = config.resolve_data_root(data_root)
    if output_dir  is None:
        output_dir  = config.BASE_RESULTS_ROOT
    if figures_dir is None:
        figures_dir = os.path.join(config.PROJECT_ROOT, "paper", "figures")

    os.makedirs(output_dir,  exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print(f"\nCollecting MediaPipe vs YOLO angle pairs from {resolved_root} ...")
    mp_vals, yolo_vals, _ = _collect_paired_angles(resolved_root)

    if len(mp_vals) == 0:
        print("  WARNING: No paired angle data found.")
        return pd.DataFrame()

    print(f"  → {len(mp_vals):,} paired observations")

    r, p_r    = pearsonr(mp_vals, yolo_vals)
    rmse      = float(np.sqrt(np.mean((mp_vals - yolo_vals) ** 2)))
    mae       = float(np.mean(np.abs(mp_vals - yolo_vals)))
    ba        = bland_altman_stats(mp_vals, yolo_vals)

    try:
        icc_res = compute_icc(mp_vals[:5000], yolo_vals[:5000])  # subsample for speed
    except Exception as e:
        print(f"  ICC computation failed: {e}")
        icc_res = {"icc": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_value": np.nan}

    result = {
        "n_pairs":   len(mp_vals),
        "pearson_r": round(r, 4),
        "p_value":   round(float(p_r), 6),
        "rmse_deg":  round(rmse, 3),
        "mae_deg":   round(mae, 3),
        "bias_deg":  round(ba["bias"], 3),
        "sd_diff":   round(ba["sd"], 3),
        "loa_lower": round(ba["loa_lo"], 3),
        "loa_upper": round(ba["loa_hi"], 3),
        "icc_2_1":   round(icc_res["icc"], 4),
        "icc_ci_lo": round(icc_res["ci_lo"], 4),
        "icc_ci_hi": round(icc_res["ci_hi"], 4),
        "icc_p":     round(icc_res["p_value"], 6),
    }

    df = pd.DataFrame([result])
    csv_path = os.path.join(output_dir, "interrater_agreement.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    print(f"\n── Inter-Rater Agreement (MediaPipe vs YOLO) ───────────────────")
    print(f"  Pearson r = {result['pearson_r']:.4f}  (p={result['p_value']:.4g})")
    print(f"  RMSE = {result['rmse_deg']:.2f}°  MAE = {result['mae_deg']:.2f}°")
    print(f"  Bias = {result['bias_deg']:.2f}°  LoA: [{result['loa_lower']:.2f}, {result['loa_upper']:.2f}]°")
    print(f"  ICC(2,1) = {result['icc_2_1']:.4f}  95% CI [{result['icc_ci_lo']:.4f}, {result['icc_ci_hi']:.4f}]")

    plot_bland_altman(mp_vals, yolo_vals, ba, figures_dir)
    return df


def _cli():
    parser = argparse.ArgumentParser(description="MediaPipe vs YOLO inter-rater agreement")
    parser.add_argument("--data-root",    default=None)
    parser.add_argument("--output",       default=None)
    parser.add_argument("--figures-dir",  default=None)
    args = parser.parse_args()
    run_interrater_agreement(
        data_root=args.data_root,
        output_dir=args.output,
        figures_dir=args.figures_dir,
    )


if __name__ == "__main__":
    _cli()
