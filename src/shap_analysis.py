"""
shap_analysis.py — SHAP explainability for RF and XGBoost classifiers.

Computes SHAP values averaged over LOSO folds and generates:
  - Beeswarm summary plots (all features, per task)
  - Bar plots (mean |SHAP|, per task)

Outputs (paper/figures/)
------------------------
shap_task_type.pdf
shap_load_condition.pdf
shap_phase_class.pdf

CLI
---
  python -m src.shap_analysis [--features FILE] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config
from .ml_classifier import FEATURE_COLS, TASKS
from .enhanced_features import NEW_FEATURE_COLS

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# Consistent colour palette (colourblind-safe, Wong 2011)
PALETTE = {
    "task_type":     "#009E73",
    "load_condition": "#E69F00",
    "phase_class":   "#56B4E9",
}


def _feature_label(col: str) -> str:
    """Human-readable feature label for plots."""
    mapping = {
        "peak_angle_deg":          "Peak angle (°)",
        "mean_angle_deg":          "Mean angle (°)",
        "onset_angle_deg":         "Onset angle (°)",
        "offset_angle_deg":        "Offset angle (°)",
        "duration_sec":            "Duration (s)",
        "time_to_peak_sec":        "Time to peak (s)",
        "time_from_peak_sec":      "Time from peak (s)",
        "symmetry_ratio":          "Symmetry ratio",
        "peak_angular_vel_deg_s":  "Peak angular vel. (°/s)",
        "mean_angular_vel_deg_s":  "Mean angular vel. (°/s)",
        "flexion_velocity_deg_s":  "Flexion velocity (°/s)",
        "extension_velocity_deg_s": "Extension velocity (°/s)",
        "prop_above_30":           "Prop. > 30°",
        "prop_above_45":           "Prop. > 45°",
        "prop_above_60":           "Prop. > 60°",
        "time_above_30_sec":       "Time > 30° (s)",
        "time_above_60_sec":       "Time > 60° (s)",
        "angle_time_integral":     "Angle–time integral (°·s)",
        "velocity_asymmetry_ratio": "Velocity asymmetry",
        "angle_skewness":          "Angle skewness",
        "angle_kurtosis":          "Angle kurtosis",
        "mean_jerk_deg_s3":        "Mean jerk (°/s³)",
        "peak_jerk_deg_s3":        "Peak jerk (°/s³)",
        "rms_velocity_deg_s":      "RMS velocity (°/s)",
        "hold_duration_ratio":     "Hold duration ratio",
    }
    return mapping.get(col, col.replace("_", " ").title())


def _compute_shap_for_task(
    X: np.ndarray,
    phase_labels: pd.Series,
    groups: np.ndarray,
    task_key: str,
    task_cfg: Dict,
    feature_names: List[str],
) -> np.ndarray:
    """Compute mean absolute SHAP values over LOSO folds (n_features,)."""
    logo = LeaveOneGroupOut()

    if task_cfg["map"] is not None:
        y_str = phase_labels.map(task_cfg["map"]).values
    else:
        y_str = phase_labels.values

    le = LabelEncoder()
    y  = le.fit_transform(y_str)

    shap_accum = np.zeros(len(feature_names))
    n_folds    = 0

    for train_idx, _ in logo.split(X, y, groups):
        X_tr = X[train_idx]
        y_tr = y[train_idx]

        sc      = StandardScaler()
        X_tr_sc = sc.fit_transform(X_tr)

        rf = RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf.fit(X_tr_sc, y_tr)

        explainer  = shap.TreeExplainer(rf)
        shap_vals  = explainer.shap_values(X_tr_sc)   # list of (n, F) per class or (n, F)

        if isinstance(shap_vals, list):
            # Multi-class: average absolute SHAP across classes → (n, F)
            abs_shap = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
        elif shap_vals.ndim == 3:
            # (n, F, n_classes) format from some shap versions
            abs_shap = np.abs(shap_vals).mean(axis=2)
        elif shap_vals.ndim == 2:
            abs_shap = np.abs(shap_vals)
        else:
            abs_shap = np.abs(shap_vals)

        # abs_shap is (n, F); take mean over samples
        mean_row = abs_shap.mean(axis=0)
        if mean_row.shape != shap_accum.shape:
            # Fallback: flatten to n_features
            mean_row = mean_row.reshape(len(feature_names))
        shap_accum += mean_row
        n_folds    += 1

    return shap_accum / max(n_folds, 1)


def plot_shap_bar(
    mean_abs_shap: np.ndarray,
    feature_names: List[str],
    task_key: str,
    task_label: str,
    output_dir: str,
) -> None:
    """Horizontal bar chart of mean |SHAP| values, top-15 features."""
    labels = [_feature_label(f) for f in feature_names]
    order  = np.argsort(mean_abs_shap)[::-1][:15][::-1]  # top 15, ascending for horizontal bar

    fig, ax = plt.subplots(figsize=(6, 4.5))
    colour  = PALETTE.get(task_key, "#4878CF")
    ax.barh(
        [labels[i] for i in order],
        [mean_abs_shap[i] for i in order],
        color=colour, edgecolor="white", linewidth=0.5,
    )
    ax.set_xlabel("Mean |SHAP value|", fontsize=10)
    ax.set_title(f"Feature Importance (SHAP) — {task_label}", fontsize=10, pad=8)
    ax.tick_params(axis="both", labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    fname = os.path.join(output_dir, f"shap_{task_key}.pdf")
    fig.savefig(fname, bbox_inches="tight", dpi=300)
    fig.savefig(fname.replace(".pdf", ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {fname}")


def run_shap_analysis(
    df: pd.DataFrame,
    output_dir: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """Run SHAP analysis for all 3 tasks, save figures."""
    if output_dir is None:
        output_dir = os.path.join(config.PROJECT_ROOT, "paper", "figures")
    os.makedirs(output_dir, exist_ok=True)

    avail  = [c for c in FEATURE_COLS if c in df.columns]
    avail += [c for c in NEW_FEATURE_COLS if c in df.columns and c not in avail]
    df = df.dropna(subset=avail)

    X = df[avail].values.astype(float)
    le_group = LabelEncoder()
    groups   = le_group.fit_transform(df["participant_id"].values)

    results: Dict[str, np.ndarray] = {}
    task_labels = {
        "task_type":      "Squat vs Bend",
        "load_condition": "Load Condition",
        "phase_class":    "4-Class Phase",
    }

    for task_key, task_cfg in TASKS.items():
        print(f"\nComputing SHAP for: {task_cfg['description']} ...")
        mean_shap = _compute_shap_for_task(
            X, df["phase_label"], groups,
            task_key=task_key, task_cfg=task_cfg,
            feature_names=avail,
        )
        results[task_key] = mean_shap
        plot_shap_bar(mean_shap, avail, task_key, task_labels[task_key], output_dir)

    # Save SHAP values as CSV for supplementary material
    shap_df = pd.DataFrame(
        {task: vals for task, vals in results.items()},
        index=[_feature_label(f) for f in avail],
    )
    shap_df.index.name = "feature"
    csv_path = os.path.join(
        os.path.dirname(output_dir), "..", "results", "shap_values.csv"
    )
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    shap_df.to_csv(os.path.abspath(csv_path))
    print(f"\nSaved SHAP values: {os.path.abspath(csv_path)}")

    return results


def _cli():
    parser = argparse.ArgumentParser(description="SHAP explainability analysis")
    parser.add_argument("--features",   default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    feat_path = args.features or os.path.join(
        config.BASE_RESULTS_ROOT, "biomech_features_enhanced_detailed.csv"
    )
    if not os.path.exists(feat_path):
        feat_path = os.path.join(config.BASE_RESULTS_ROOT, "biomech_features_detailed.csv")
    df = pd.read_csv(feat_path)
    run_shap_analysis(df, output_dir=args.output_dir)


if __name__ == "__main__":
    _cli()
