"""
ml_classifier.py — Machine learning classification of manual lifting postures.

Uses the biomechanical features from biomech_features.py to train and evaluate
classifiers on three progressively harder classification tasks:

  Task 1 — Task type  : squat (safe) vs bend (unsafe)             [binary]
  Task 2 — Load status: noload vs loaded                           [binary]
  Task 3 — Phase class: squat_noload / bend_noload /               [4-class]
                        squat_loaded / bend_loaded

Classifiers evaluated
---------------------
  Logistic Regression, Random Forest, Gradient Boosting, SVM (RBF), k-NN

Evaluation
----------
  Leave-One-Subject-Out (LOSO) cross-validation (15 folds — one per participant).
  Each fold: train on 14 participants (~500 samples), test on 1 (~35 samples).

  Metrics per fold: accuracy, macro-precision, macro-recall, macro-F1
  Aggregated over folds: mean ± SD of each metric
  Binary tasks also report AUC-ROC.
  Confusion matrices from the best classifier per task.

Feature importance
------------------
  Random Forest permutation importance (averaged over LOSO folds).

Outputs
-------
  results/ml_results_summary.csv       — mean ± SD per classifier × task
  results/ml_results_per_fold.csv      — per-subject LOSO fold results
  results/ml_feature_importance.csv    — RF mean permutation importance
  results/ml_confusion_matrices.csv    — normalised confusion matrices (best clf)
  results/ml_feature_correlations.csv  — Spearman correlation matrix of features

CLI
---
  python -m src.ml_classifier [--features FILE] [--output DIR] [--no-save]
"""

from __future__ import annotations

import argparse
import logging
import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from . import config
from .enhanced_features import NEW_FEATURE_COLS

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42

# ── Feature columns used for classification ───────────────────────────────────
FEATURE_COLS = [
    "peak_angle_deg",
    "mean_angle_deg",
    "onset_angle_deg",
    "offset_angle_deg",
    "duration_sec",
    "time_to_peak_sec",
    "time_from_peak_sec",
    "symmetry_ratio",
    "peak_angular_vel_deg_s",
    "mean_angular_vel_deg_s",
    "flexion_velocity_deg_s",
    "extension_velocity_deg_s",
    "prop_above_30",
    "prop_above_45",
    "prop_above_60",
    "time_above_30_sec",
    "time_above_60_sec",
    "angle_time_integral",
]

# ── Classification tasks ──────────────────────────────────────────────────────
TASKS = {
    "task_type": {
        "description": "Safe squat vs unsafe bend (2-class)",
        "map": {
            "squat_noload": "squat",
            "squat_loaded": "squat",
            "bend_noload":  "bend",
            "bend_loaded":  "bend",
        },
        "binary": True,
        "pos_label": "bend",
    },
    "load_condition": {
        "description": "Unloaded vs loaded (2-class)",
        "map": {
            "squat_noload": "noload",
            "bend_noload":  "noload",
            "squat_loaded": "loaded",
            "bend_loaded":  "loaded",
        },
        "binary": True,
        "pos_label": "loaded",
    },
    "phase_class": {
        "description": "4-class phase label",
        "map": None,   # use phase_label directly
        "binary": False,
    },
}

# ── Classifiers ───────────────────────────────────────────────────────────────
def _build_classifiers() -> Dict:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_STATE, C=1.0
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=4, random_state=RANDOM_STATE
        ),
        "SVM_RBF": SVC(
            kernel="rbf", probability=True, random_state=RANDOM_STATE, C=1.0
        ),
        "kNN": KNeighborsClassifier(n_neighbors=5),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Data preparation
# ══════════════════════════════════════════════════════════════════════════════

def prepare_dataset(df: pd.DataFrame) -> Tuple[np.ndarray, pd.Series, np.ndarray]:
    """
    Return (X, phase_labels, groups) for downstream LOSO evaluation.

    X       — (N, F) feature matrix (not yet scaled; scaling done per fold)
    phase_labels — raw phase_label column (source for all task targets)
    groups  — integer participant IDs for LeaveOneGroupOut
    """
    avail  = [c for c in FEATURE_COLS if c in df.columns]
    avail += [c for c in NEW_FEATURE_COLS if c in df.columns and c not in avail]
    X     = df[avail].values.astype(float)

    le = LabelEncoder()
    groups = le.fit_transform(df["participant_id"].values)

    return X, df["phase_label"], groups


# ══════════════════════════════════════════════════════════════════════════════
# LOSO evaluation
# ══════════════════════════════════════════════════════════════════════════════

def loso_evaluate(
    X: np.ndarray,
    phase_labels: pd.Series,
    groups: np.ndarray,
    clf_name: str,
    clf,
    task_key: str,
    task_cfg: Dict,
) -> Tuple[List[Dict], np.ndarray, List[str]]:
    """
    Run Leave-One-Subject-Out CV for one classifier × task combination.

    Returns
    -------
    fold_rows   — list of per-fold metric dicts
    conf_mat    — cumulative normalised confusion matrix
    class_names — class label strings
    """
    logo = LeaveOneGroupOut()

    # Build target vector from phase labels
    if task_cfg["map"] is not None:
        y_str = phase_labels.map(task_cfg["map"]).values
    else:
        y_str = phase_labels.values

    le    = LabelEncoder()
    y     = le.fit_transform(y_str)
    class_names = list(le.classes_)
    is_binary   = task_cfg["binary"]

    fold_rows: List[Dict] = []
    conf_mat_accum = np.zeros((len(class_names), len(class_names)), dtype=float)

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        # Participant being held out
        held_out_group = groups[test_idx[0]]

        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Fit scaler on training fold only
        scaler   = StandardScaler()
        X_tr_sc  = scaler.fit_transform(X_tr)
        X_te_sc  = scaler.transform(X_te)

        # Fit and predict
        clf.fit(X_tr_sc, y_tr)
        y_pred    = clf.predict(X_te_sc)
        y_prob    = clf.predict_proba(X_te_sc) if hasattr(clf, "predict_proba") else None

        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_te, y_pred, average="macro", zero_division=0)
        f1   = f1_score(y_te, y_pred, average="macro", zero_division=0)

        auc = np.nan
        if y_prob is not None:
            try:
                if is_binary:
                    pos_enc = int(le.transform([task_cfg["pos_label"]])[0])
                    y_binary = (y_te == pos_enc).astype(int)
                    auc = roc_auc_score(y_binary, y_prob[:, pos_enc])
                else:
                    auc = roc_auc_score(
                        y_te, y_prob, multi_class="ovr", average="macro"
                    )
            except Exception:
                auc = np.nan

        fold_rows.append({
            "task":        task_key,
            "classifier":  clf_name,
            "fold":        fold_idx,
            "subject":     f"Participant-{held_out_group + 1:02d}",
            "n_test":      len(y_te),
            "accuracy":    acc,
            "precision":   prec,
            "recall":      rec,
            "f1":          f1,
            "auc_roc":     auc,
        })

        # Accumulate confusion matrix (normalised by true-class counts)
        cm = confusion_matrix(y_te, y_pred, labels=list(range(len(class_names))))
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        conf_mat_accum += cm_norm

    conf_mat_mean = conf_mat_accum / len(fold_rows)
    return fold_rows, conf_mat_mean, class_names


# ══════════════════════════════════════════════════════════════════════════════
# Permutation feature importance (Random Forest, averaged over LOSO folds)
# ══════════════════════════════════════════════════════════════════════════════

def compute_rf_importance(
    X: np.ndarray,
    phase_labels: pd.Series,
    groups: np.ndarray,
    task_key: str,
    task_cfg: Dict,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Compute Random Forest impurity-based feature importances averaged over
    LOSO folds.  Returns a DataFrame sorted by mean importance.
    """
    logo = LeaveOneGroupOut()

    if task_cfg["map"] is not None:
        y_str = phase_labels.map(task_cfg["map"]).values
    else:
        y_str = phase_labels.values

    le = LabelEncoder()
    y  = le.fit_transform(y_str)

    importance_matrix = []

    for train_idx, _ in logo.split(X, y, groups):
        X_tr = X[train_idx]
        y_tr = y[train_idx]

        scaler  = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)

        rf = RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        )
        rf.fit(X_tr_sc, y_tr)
        importance_matrix.append(rf.feature_importances_)

    imp_arr = np.array(importance_matrix)  # (n_folds, n_features)
    imp_df  = pd.DataFrame({
        "feature":        feature_names,
        "importance_mean": imp_arr.mean(axis=0),
        "importance_std":  imp_arr.std(axis=0),
        "task":           task_key,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return imp_df


# ══════════════════════════════════════════════════════════════════════════════
# Master runner
# ══════════════════════════════════════════════════════════════════════════════

def run_all_classifications(
    df: pd.DataFrame,
    output_dir: Optional[str] = None,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run all tasks × classifiers with LOSO CV.

    Returns
    -------
    (summary_df, fold_df, importance_df)
    """
    if output_dir is None:
        output_dir = config.BASE_RESULTS_ROOT

    avail_features  = [c for c in FEATURE_COLS if c in df.columns]
    avail_features += [c for c in NEW_FEATURE_COLS if c in df.columns and c not in avail_features]
    X, phase_labels, groups = prepare_dataset(df)

    all_fold_rows: List[Dict] = []
    all_conf_mats: Dict = {}
    all_importance: List[pd.DataFrame] = []

    for task_key, task_cfg in TASKS.items():
        print(f"\n── Task: {task_cfg['description']} ─────────────────────────────")
        classifiers = _build_classifiers()

        for clf_name, clf in classifiers.items():
            fold_rows, conf_mat, class_names = loso_evaluate(
                X, phase_labels, groups,
                clf_name=clf_name, clf=clf,
                task_key=task_key, task_cfg=task_cfg,
            )
            all_fold_rows.extend(fold_rows)
            all_conf_mats[(task_key, clf_name)] = (conf_mat, class_names)

            # Brief per-classifier summary
            fdf   = pd.DataFrame(fold_rows)
            acc_m = fdf["accuracy"].mean()
            f1_m  = fdf["f1"].mean()
            auc_m = fdf["auc_roc"].mean()
            auc_s = f"  AUC={auc_m:.3f}" if not np.isnan(auc_m) else ""
            print(f"  {clf_name:<22}  Acc={acc_m:.3f}  F1={f1_m:.3f}{auc_s}")

        # Feature importance for this task (RF only)
        imp_df = compute_rf_importance(
            X, phase_labels, groups,
            task_key=task_key, task_cfg=task_cfg,
            feature_names=avail_features,
        )
        all_importance.append(imp_df)

    fold_df       = pd.DataFrame(all_fold_rows)
    importance_df = pd.concat(all_importance, ignore_index=True)

    # ── Aggregate summary (mean ± SD over folds) ──────────────────────────────
    metric_cols = ["accuracy", "precision", "recall", "f1", "auc_roc"]
    summary_df = (
        fold_df.groupby(["task", "classifier"])[metric_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_df.columns = [
        f"{a}_{b}" if b else a for a, b in summary_df.columns
    ]
    summary_df = summary_df.sort_values(["task", "f1_mean"], ascending=[True, False])

    # ── Confusion matrix CSV (best classifier per task by F1) ─────────────────
    cm_rows: List[Dict] = []
    for task_key in TASKS:
        task_fold_df = fold_df[fold_df["task"] == task_key]
        best_clf = (
            task_fold_df.groupby("classifier")["f1"]
            .mean().idxmax()
        )
        conf_mat, class_names = all_conf_mats[(task_key, best_clf)]
        for i, true_cls in enumerate(class_names):
            for j, pred_cls in enumerate(class_names):
                cm_rows.append({
                    "task":           task_key,
                    "classifier":     best_clf,
                    "true_class":     true_cls,
                    "predicted_class": pred_cls,
                    "normalised_freq": round(conf_mat[i, j], 4),
                })
    conf_df = pd.DataFrame(cm_rows)

    # ── Feature correlation matrix ────────────────────────────────────────────
    corr_df = df[avail_features].corr(method="spearman").round(3)

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)

        summary_df.to_csv(os.path.join(output_dir, "ml_results_summary.csv"),     index=False)
        fold_df.to_csv(   os.path.join(output_dir, "ml_results_per_fold.csv"),    index=False)
        importance_df.to_csv(os.path.join(output_dir, "ml_feature_importance.csv"), index=False)
        conf_df.to_csv(   os.path.join(output_dir, "ml_confusion_matrices.csv"), index=False)
        corr_df.to_csv(   os.path.join(output_dir, "ml_feature_correlations.csv"))

        for fn in ["ml_results_summary.csv", "ml_results_per_fold.csv",
                   "ml_feature_importance.csv", "ml_confusion_matrices.csv",
                   "ml_feature_correlations.csv"]:
            print(f"Saved: {os.path.join(output_dir, fn)}")

    _print_summary(summary_df, importance_df, conf_df)
    return summary_df, fold_df, importance_df


# ══════════════════════════════════════════════════════════════════════════════
# Console output
# ══════════════════════════════════════════════════════════════════════════════

def _print_summary(
    summary_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    conf_df: pd.DataFrame,
) -> None:
    print("\n\n══ LOSO Classification Results ═══════════════════════════════════════")

    for task_key, task_cfg in TASKS.items():
        print(f"\n  Task: {task_cfg['description']}")
        print(f"  {'Classifier':<22}  {'Acc':>6}  {'F1':>6}  {'AUC':>6}")
        print("  " + "─" * 44)
        tdf = summary_df[summary_df["task"] == task_key].copy()
        for _, row in tdf.iterrows():
            auc_s = f"{row['auc_roc_mean']:.3f}" if not np.isnan(row.get("auc_roc_mean", float("nan"))) else "  N/A"
            print(f"  {row['classifier']:<22}  {row['accuracy_mean']:.3f}  {row['f1_mean']:.3f}  {auc_s}")

    # Best classifier per task
    print("\n── Best Classifier per Task (highest macro-F1) ───────────────────────")
    for task_key, task_cfg in TASKS.items():
        tdf  = summary_df[summary_df["task"] == task_key]
        best = tdf.loc[tdf["f1_mean"].idxmax()]
        print(f"  {task_cfg['description']}")
        print(f"    → {best['classifier']}  Acc={best['accuracy_mean']:.3f}±{best['accuracy_std']:.3f}"
              f"  F1={best['f1_mean']:.3f}±{best['f1_std']:.3f}")

    # Top features per task
    print("\n── Top 5 Features by RF Importance ──────────────────────────────────")
    for task_key in TASKS:
        top5 = importance_df[importance_df["task"] == task_key].head(5)
        print(f"\n  {TASKS[task_key]['description']}")
        for _, r in top5.iterrows():
            print(f"    {r['feature']:<35}  {r['importance_mean']:.4f} ± {r['importance_std']:.4f}")

    # Confusion matrices
    print("\n── Confusion Matrices (best classifier, normalised by true class) ────")
    for task_key in TASKS:
        sub = conf_df[conf_df["task"] == task_key]
        if sub.empty:
            continue
        clf  = sub["classifier"].iloc[0]
        pivot = sub.pivot(index="true_class", columns="predicted_class",
                          values="normalised_freq")
        print(f"\n  {TASKS[task_key]['description']}  [{clf}]")
        print(pivot.to_string())


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="LOSO ML classification of manual lifting phases"
    )
    parser.add_argument(
        "--features",
        default=None,
        help="Path to biomech_features_detailed.csv (default: results/)",
    )
    parser.add_argument("--output",  default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    feat_path = args.features or os.path.join(
        config.BASE_RESULTS_ROOT, "biomech_features_detailed.csv"
    )
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Features file not found: {feat_path}")

    df = pd.read_csv(feat_path)
    run_all_classifications(
        df,
        output_dir=args.output,
        save_csv=not args.no_save,
    )


if __name__ == "__main__":
    _cli()
