"""
compare_models.py — Consolidate all classifier results and run paired Wilcoxon tests.

Reads per-fold CSVs from results/ and produces:
  results/comparison_summary.csv   — all models × all tasks, mean ± SD
  results/wilcoxon_pairwise.csv    — paired Wilcoxon vs a reference classifier (15 folds;
                                      default reference="kNN", the current best 4-class
                                      classifier after the 25-feature flat-baseline fix)
  report/figures/eda_model_comparison.pdf

CLI
---
  python -m src.compare_models [--results DIR] [--output DIR]
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from . import config
from .statistical_tests import rank_biserial_r

warnings.filterwarnings("ignore")

WONG = {
    "blue": "#56B4E9", "orange": "#E69F00", "green": "#009E73",
    "red": "#D55E00", "purple": "#CC79A7", "grey": "#999999",
}


def _load_all_fold_results(results_dir: str, flat_baseline_dir: str | None = None) -> pd.DataFrame:
    """Load all per-fold CSV files and return a unified long DataFrame.

    `flat_baseline_dir` lets the flat-baseline per-fold file (LR/SVM/kNN/RF/GB)
    be sourced from a different directory than the boosted/MLP results, useful
    if you rerun `ml_classifier.py` into a separate output directory rather
    than overwriting the checked-in `results/ml_results_per_fold.csv` in
    `results_dir`.
    """
    rows: List[pd.DataFrame] = []
    flat_dir = flat_baseline_dir or results_dir

    def _add(path: str, clf_col: str):
        if os.path.exists(path):
            df = pd.read_csv(path)
            if clf_col not in df.columns and "model" in df.columns:
                df = df.rename(columns={"model": clf_col})
            rows.append(df)

    _add(os.path.join(flat_dir, "ml_results_per_fold.csv"),            "classifier")
    _add(os.path.join(results_dir, "ml_results_tuned_per_fold.csv"),   "classifier")
    _add(os.path.join(results_dir, "xgboost_results_per_fold.csv"),    "classifier")
    _add(os.path.join(results_dir, "lgbm_results_per_fold.csv"),       "classifier")
    mlp_path = os.path.join(results_dir, "mlp_results_per_fold.csv")
    if os.path.exists(mlp_path):
        mlp = pd.read_csv(mlp_path)
        mlp["classifier"] = "MLP"
        rows.append(mlp)

    # Hierarchical — reshape to match
    hier_path = os.path.join(results_dir, "hierarchical_results.csv")
    if os.path.exists(hier_path):
        h = pd.read_csv(hier_path)
        h = h.rename(columns={"subject": "subject"})
        h["classifier"] = "Hierarchical"
        h["task"] = "phase_class"
        rows.append(h[["classifier", "task", "fold", "subject", "n_test",
                        "accuracy", "precision", "recall", "f1", "auc_roc"]])

    # IMU-only: always prefix the classifier name. imu_only_results.csv has its
    # own per-classifier "classifier" column (e.g. "kNN", "SVM_RBF") that would
    # otherwise collide with the identically-named video-based classifiers
    # above once concatenated, silently blending two different feature sources
    # under one label.
    imu_path = os.path.join(results_dir, "imu_only_results.csv")
    if os.path.exists(imu_path):
        imu = pd.read_csv(imu_path)
        if "classifier" not in imu.columns:
            imu["classifier"] = "IMU-only"
        else:
            imu["classifier"] = "IMU-only_" + imu["classifier"].astype(str)
        rows.append(imu)

    if not rows:
        raise FileNotFoundError(f"No per-fold CSV files found in {results_dir}")

    all_df = pd.concat(rows, ignore_index=True)
    # Standardise classifier column name variations
    if "model" in all_df.columns and "classifier" not in all_df.columns:
        all_df = all_df.rename(columns={"model": "classifier"})
    return all_df


def build_summary(all_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in ["accuracy", "f1", "auc_roc"] if c in all_df.columns]
    summary = (
        all_df.groupby(["classifier", "task"])[metric_cols]
        .agg(["mean", "std"]).reset_index()
    )
    summary.columns = [f"{a}_{b}" if b else a for a, b in summary.columns]
    return summary


def run_wilcoxon(all_df: pd.DataFrame, task: str = "phase_class",
                  reference: str = "kNN") -> pd.DataFrame:
    """Paired Wilcoxon signed-rank vs `reference` classifier on the given task.

    `reference` should be the actual best-performing, currently-reported
    classifier for this task (e.g. "kNN" for the 4-class task after the
    25-feature flat-baseline fix), not a classifier absent from the paper.
    """
    df4 = all_df[all_df["task"] == task].copy()
    ref = df4[df4["classifier"] == reference].sort_values("fold")
    if ref.empty:
        print(f"  No '{reference}' results found for Wilcoxon test.")
        return pd.DataFrame()

    ref_acc = ref["accuracy"].values
    rows = []
    for clf in df4["classifier"].unique():
        if clf == reference:
            continue
        sub = df4[df4["classifier"] == clf].sort_values("fold")
        if len(sub) != len(ref_acc):
            continue
        clf_acc = sub["accuracy"].values
        try:
            stat, p = wilcoxon(ref_acc, clf_acc)
        except Exception:
            stat, p = np.nan, np.nan
        r_val = rank_biserial_r(ref_acc, clf_acc)
        delta = ref_acc.mean() - clf_acc.mean()
        rows.append({
            "reference":  reference,
            "classifier": clf,
            "ref_mean":   round(ref_acc.mean(), 4),
            "clf_mean":   round(clf_acc.mean(), 4),
            "delta_pp":   round(delta * 100, 2),
            "wilcoxon_W": round(stat, 1) if not np.isnan(stat) else np.nan,
            "p_value":    round(p, 4) if not np.isnan(p) else np.nan,
            "effect_size_r": round(r_val, 4) if r_val is not None and not np.isnan(r_val) else np.nan,
            "sig":        (p < 0.05) if not np.isnan(p) else False,
        })

    return pd.DataFrame(rows).sort_values("clf_mean", ascending=False)


def plot_model_comparison(summary: pd.DataFrame, out_dir: str) -> None:
    df4 = summary[summary["task"] == "phase_class"].copy()
    if df4.empty:
        return

    df4 = df4.sort_values("accuracy_mean", ascending=True)
    y    = np.arange(len(df4))
    means = df4["accuracy_mean"].values * 100
    stds  = df4["accuracy_std"].values * 100

    bar_colours = []
    for clf in df4["classifier"]:
        if clf == "Hierarchical":
            bar_colours.append(WONG["green"])
        elif "tuned" in clf.lower() or clf in ("xgboost", "lightgbm", "MLP"):
            bar_colours.append(WONG["blue"])
        else:
            bar_colours.append(WONG["grey"])

    fig, ax = plt.subplots(figsize=(9, max(5, len(df4) * 0.45)))
    bars = ax.barh(y, means, xerr=stds, color=bar_colours, alpha=0.85,
                   edgecolor="black", linewidth=0.4,
                   error_kw={"elinewidth": 1.2, "capsize": 3, "ecolor": "black"})
    ax.set_yticks(y)
    ax.set_yticklabels(df4["classifier"].values, fontsize=9)
    ax.set_xlabel("4-class LOSO accuracy (%)", fontsize=10)
    ax.set_title("4-class accuracy comparison — all classifiers\n"
                 "(mean ± SD over 15 LOSO folds)", fontweight="bold")

    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        ax.text(mean + std + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{mean:.1f}%", va="center", fontsize=8)

    import matplotlib.patches as mpatches
    legend_handles = [
        mpatches.Patch(color=WONG["green"], label="Hierarchical (proposed)"),
        mpatches.Patch(color=WONG["blue"],  label="Optuna-tuned / boosting"),
        mpatches.Patch(color=WONG["grey"],  label="Fixed-hyperparameter baseline"),
    ]
    ax.legend(handles=legend_handles, fontsize=8, loc="lower right")
    ax.set_xlim(0, max(means) + max(stds) + 12)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"eda_model_comparison.{ext}"),
                    dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved eda_model_comparison")


def run_comparison(
    results_dir: str | None = None,
    output_dir: str | None = None,
    flat_baseline_dir: str | None = None,
    reference: str = "kNN",
    wilcoxon_output_name: str = "wilcoxon_pairwise.csv",
) -> None:
    if results_dir is None:
        results_dir = config.BASE_RESULTS_ROOT
    if output_dir is None:
        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "report", "figures",
        )
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n══ Model Comparison ══════════════════════════════════════════════")
    all_df  = _load_all_fold_results(results_dir, flat_baseline_dir=flat_baseline_dir)
    summary = build_summary(all_df)
    wilcox  = run_wilcoxon(all_df, task="phase_class", reference=reference)

    summary.to_csv(os.path.join(results_dir, "comparison_summary.csv"), index=False)
    print(f"  Saved comparison_summary.csv")
    if not wilcox.empty:
        wilcox.to_csv(os.path.join(results_dir, wilcoxon_output_name), index=False)
        print(f"  Saved {wilcoxon_output_name}")

    # Print 4-class table
    df4 = summary[summary["task"] == "phase_class"].sort_values(
        "accuracy_mean", ascending=False
    )
    print(f"\n── 4-class phase_class accuracy (mean ± SD) ──────────────────────")
    for _, row in df4.iterrows():
        print(f"  {row['classifier']:<22}  "
              f"Acc={row['accuracy_mean']:.4f}±{row['accuracy_std']:.4f}  "
              f"F1={row['f1_mean']:.4f}±{row['f1_std']:.4f}")

    if not wilcox.empty:
        print(f"\n── Wilcoxon vs {reference} ──────────────────────────────────────")
        for _, row in wilcox.iterrows():
            ref_sign = "↑" if row["delta_pp"] > 0 else "↓"
            print(f"  {row['classifier']:<22}  "
                  f"Δ={row['delta_pp']:+.2f}pp  W={row['wilcoxon_W']}  p={row['p_value']}  "
                  f"r={row['effect_size_r']}  "
                  f"{'*sig*' if row['sig'] else ''} "
                  f"({reference} {ref_sign})")

    plot_model_comparison(summary, output_dir)
    print("\nComparison complete.")


def _cli():
    parser = argparse.ArgumentParser(description="Consolidate results and run comparisons")
    parser.add_argument("--results", default=None)
    parser.add_argument("--output",  default=None)
    parser.add_argument("--flat-baseline-dir", default=None,
                         help="Directory to source the flat-baseline (LR/SVM/kNN/RF/GB) "
                              "per-fold CSV from, if different from --results")
    parser.add_argument("--reference", default="kNN",
                         help="Classifier to use as the Wilcoxon comparison reference")
    parser.add_argument("--wilcoxon-output", default="wilcoxon_pairwise.csv")
    args = parser.parse_args()
    run_comparison(results_dir=args.results, output_dir=args.output,
                   flat_baseline_dir=args.flat_baseline_dir,
                   reference=args.reference,
                   wilcoxon_output_name=args.wilcoxon_output)


if __name__ == "__main__":
    _cli()
