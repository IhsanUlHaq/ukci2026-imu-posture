"""
hierarchical_classifier.py — Staged hierarchical ML pipeline for 4-class posture classification.

Architecture
------------
Stage 1: Squat vs Bend classifier  (binary — collapses load condition)
              ↓                           ↓
Stage 2a: Squat → Load classifier   Stage 2b: Bend → Load classifier
          (trained on squat phases only)  (trained on bend phases only)

All stages use Leave-One-Subject-Out (LOSO) cross-validation.
Inner 5-fold CV is used for hyperparameter tuning of RF and LR within each fold.

Expected improvement: the 96.2% Stage-1 accuracy bounds the cascade error ceiling,
and Stage-2 trains on phase-homogeneous subsets → reduced intra-class variance.

Outputs
-------
results/hierarchical_results.csv      — per-fold 4-class metrics + per-stage breakdown
results/hierarchical_summary.csv      — mean ± SD aggregated over LOSO folds
results/hierarchical_confusion.csv    — normalised 4-class confusion matrix

CLI
---
  python -m src.hierarchical_classifier [--features FILE] [--output DIR]
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import optuna
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.preprocessing import label_binarize, LabelEncoder, StandardScaler

from . import config

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE    = 42
N_OPTUNA_TRIALS = 40   # Bayesian search trials per inner optimisation

FEATURE_COLS = [
    "peak_angle_deg", "mean_angle_deg", "onset_angle_deg", "offset_angle_deg",
    "duration_sec", "time_to_peak_sec", "time_from_peak_sec", "symmetry_ratio",
    "peak_angular_vel_deg_s", "mean_angular_vel_deg_s",
    "flexion_velocity_deg_s", "extension_velocity_deg_s",
    "prop_above_30", "prop_above_45", "prop_above_60",
    "time_above_30_sec", "time_above_60_sec", "angle_time_integral",
    "velocity_asymmetry_ratio", "angle_skewness", "angle_kurtosis",
    "mean_jerk_deg_s3", "peak_jerk_deg_s3",
    "rms_velocity_deg_s", "hold_duration_ratio",
]

PHASE_LABELS_4CLASS = ["squat_noload", "squat_loaded", "bend_noload", "bend_loaded"]


def _optuna_objective_lr(trial, X_tr, y_tr, cv):
    C   = trial.suggest_float("C", 1e-3, 100.0, log=True)
    clf = LogisticRegression(C=C, max_iter=2000, random_state=RANDOM_STATE)
    return float(cross_val_score(clf, X_tr, y_tr, cv=cv,
                                  scoring="f1_macro", n_jobs=-1).mean())


def _optuna_objective_rf(trial, X_tr, y_tr, cv):
    n_est = trial.suggest_int("n_estimators", 50, 400)
    depth = trial.suggest_int("max_depth", 2, 20)
    msl   = trial.suggest_int("min_samples_leaf", 1, 5)
    mf    = trial.suggest_categorical("max_features", ["sqrt", "log2"])
    clf   = RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                    min_samples_leaf=msl, max_features=mf,
                                    random_state=RANDOM_STATE, n_jobs=-1)
    return float(cross_val_score(clf, X_tr, y_tr, cv=cv,
                                  scoring="f1_macro", n_jobs=-1).mean())


def _best_binary_clf(X_tr, y_tr) -> object:
    """
    Bayesian (Optuna TPE) hyperparameter search for RF and LR.
    Picks the model with the highest inner 5-fold macro-F1.
    """
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # LR study
    study_lr = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_lr.optimize(lambda t: _optuna_objective_lr(t, X_tr, y_tr, inner_cv),
                      n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    best_C  = study_lr.best_params["C"]
    best_lr = LogisticRegression(C=best_C, max_iter=2000, random_state=RANDOM_STATE)
    best_lr.fit(X_tr, y_tr)

    # RF study
    study_rf = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study_rf.optimize(lambda t: _optuna_objective_rf(t, X_tr, y_tr, inner_cv),
                      n_trials=N_OPTUNA_TRIALS, show_progress_bar=False)
    p       = study_rf.best_params
    best_rf = RandomForestClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    best_rf.fit(X_tr, y_tr)

    if study_rf.best_value >= study_lr.best_value:
        return best_rf
    return best_lr


def _run_hierarchical_fold(
    X_all: np.ndarray,
    phase_labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Run one LOSO fold through the hierarchical pipeline.

    Returns
    -------
    y_true_4class : (n_test,) ground truth 4-class integer codes
    y_pred_4class : (n_test,) predicted 4-class integer codes
    stage_metrics : dict with stage-1 and stage-2 breakdowns
    """
    # ── Map labels ─────────────────────────────────────────────────────────────
    task_type_map = {
        "squat_noload": "squat", "squat_loaded": "squat",
        "bend_noload":  "bend",  "bend_loaded":  "bend",
    }
    load_map = {
        "squat_noload": "noload", "squat_loaded": "loaded",
        "bend_noload":  "noload", "bend_loaded":  "loaded",
    }

    y_task   = np.array([task_type_map.get(l, "unknown") for l in phase_labels])
    y_load   = np.array([load_map.get(l, "unknown")      for l in phase_labels])
    le4      = LabelEncoder()
    y4       = le4.fit_transform(phase_labels)

    X_tr, X_te = X_all[train_idx], X_all[test_idx]
    y_task_tr, y_task_te = y_task[train_idx], y_task[test_idx]
    y_load_tr, y_load_te = y_load[train_idx], y_load[test_idx]
    y4_tr,     y4_te     = y4[train_idx],     y4[test_idx]

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)

    # ── Stage 1: squat vs bend ─────────────────────────────────────────────────
    le_task  = LabelEncoder()
    y_task_tr_enc = le_task.fit_transform(y_task_tr)
    y_task_te_enc = le_task.transform(y_task_te)

    clf1 = _best_binary_clf(X_tr_sc, y_task_tr_enc)
    s1_pred_enc = clf1.predict(X_te_sc)
    s1_pred     = le_task.inverse_transform(s1_pred_enc)

    s1_acc = accuracy_score(y_task_te_enc, s1_pred_enc)

    # ── Stage 2a: load condition for squat samples ─────────────────────────────
    squat_train_mask = y_task_tr == "squat"
    bend_train_mask  = y_task_tr == "bend"

    le_load = LabelEncoder()
    le_load.fit(["noload", "loaded"])

    # Stage 2a and 2b are independent; build them in parallel when both are needed
    stage2_data: Dict[str, tuple] = {}
    if np.sum(squat_train_mask) >= 4:
        stage2_data["squat"] = (X_tr_sc[squat_train_mask],
                                le_load.transform(y_load_tr[squat_train_mask]))
    if np.sum(bend_train_mask) >= 4:
        stage2_data["bend"]  = (X_tr_sc[bend_train_mask],
                                le_load.transform(y_load_tr[bend_train_mask]))

    if len(stage2_data) > 1:
        keys    = list(stage2_data.keys())
        trained = Parallel(n_jobs=2, prefer="threads")(
            delayed(_best_binary_clf)(stage2_data[k][0], stage2_data[k][1])
            for k in keys
        )
        stage2_clfs = dict(zip(keys, trained))
    elif stage2_data:
        key = next(iter(stage2_data))
        stage2_clfs = {key: _best_binary_clf(stage2_data[key][0], stage2_data[key][1])}
    else:
        stage2_clfs = {}

    clf2a = stage2_clfs.get("squat")
    clf2b = stage2_clfs.get("bend")

    # ── Combine predictions ───────────────────────────────────────────────────
    y_pred_4class_str = np.empty(len(test_idx), dtype=object)

    for i in range(len(test_idx)):
        task_pred = s1_pred[i]
        if task_pred == "squat":
            if clf2a is not None:
                load_pred = le_load.inverse_transform(clf2a.predict(X_te_sc[[i]]))[0]
            else:
                load_pred = "noload"
            y_pred_4class_str[i] = f"squat_{load_pred}"
        else:
            if clf2b is not None:
                load_pred = le_load.inverse_transform(clf2b.predict(X_te_sc[[i]]))[0]
            else:
                load_pred = "noload"
            y_pred_4class_str[i] = f"bend_{load_pred}"

    # Re-encode to integers for confusion matrix
    y_pred_4class = le4.transform(
        [l if l in le4.classes_ else le4.classes_[0] for l in y_pred_4class_str]
    )

    stage_metrics = {
        "stage1_accuracy": s1_acc,
    }

    return y4_te, y_pred_4class, stage_metrics, le4.classes_


def _compute_fold_metrics(
    X: np.ndarray,
    phase_labels: np.ndarray,
    groups: np.ndarray,
    le_group_classes: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    fold_idx: int,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """Run one LOSO fold and return (fold_row, cm_norm, class_names)."""
    held_out = le_group_classes[groups[test_idx[0]]]
    y_true, y_pred, stage_m, class_names = _run_hierarchical_fold(
        X, phase_labels, train_idx, test_idx
    )
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)

    n_cls = len(class_names)
    if n_cls > 2:
        y_true_bin = label_binarize(y_true, classes=list(range(n_cls)))
        y_pred_bin = label_binarize(y_pred, classes=list(range(n_cls)))
        auc = roc_auc_score(y_true_bin, y_pred_bin, multi_class="ovr", average="macro")
    else:
        auc = np.nan

    fold_row = {
        "fold":            fold_idx,
        "subject":         held_out,
        "n_test":          len(y_true),
        "accuracy":        acc,
        "precision":       prec,
        "recall":          rec,
        "f1":              f1,
        "auc_roc":         auc,
        "stage1_accuracy": stage_m["stage1_accuracy"],
    }
    cm      = confusion_matrix(y_true, y_pred, labels=list(range(4)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    return fold_row, cm_norm, class_names


def run_hierarchical_classification(
    df: pd.DataFrame,
    output_dir: Optional[str] = None,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run full hierarchical LOSO evaluation.

    Returns
    -------
    (summary_df, fold_df)
    """
    if output_dir is None:
        output_dir = config.BASE_RESULTS_ROOT

    avail = [c for c in FEATURE_COLS if c in df.columns]
    if len(avail) < 18:
        raise ValueError(f"Need at least 18 features; found {len(avail)}. "
                         "Run enhanced_features.py first.")

    # Filter to rows with valid phase labels
    df = df[df["phase_label"].isin(PHASE_LABELS_4CLASS)].copy()
    df = df.dropna(subset=avail)

    X = df[avail].values.astype(float)
    phase_labels = df["phase_label"].values

    le_group = LabelEncoder()
    groups   = le_group.fit_transform(df["participant_id"].values)

    logo        = LeaveOneGroupOut()
    fold_splits = list(enumerate(logo.split(X, phase_labels, groups)))

    print(f"\n── Hierarchical Classifier (LOSO, {len(np.unique(groups))} subjects) ──")
    print(f"  Features: {len(avail)}  |  Samples: {len(df)}")

    # Run all LOSO folds in parallel (loky backend; inner nested calls fall back
    # to sequential automatically to avoid process over-subscription)
    fold_outputs = Parallel(n_jobs=-1, prefer="processes")(
        delayed(_compute_fold_metrics)(
            X, phase_labels, groups, le_group.classes_,
            train_idx, test_idx, fold_idx,
        )
        for fold_idx, (train_idx, test_idx) in fold_splits
    )

    # Collect results in fold order and print progress
    fold_rows: List[Dict] = []
    conf_mat_accum  = np.zeros((4, 4), dtype=float)
    class_names_global = None

    for fold_row, cm_norm, class_names in sorted(fold_outputs, key=lambda x: x[0]["fold"]):
        if class_names_global is None:
            class_names_global = class_names
        fold_rows.append(fold_row)
        conf_mat_accum += cm_norm
        print(f"  Fold {fold_row['fold']+1:2d} ({fold_row['subject']}): "
              f"Acc={fold_row['accuracy']:.3f}  F1={fold_row['f1']:.3f}  "
              f"Stage1={fold_row['stage1_accuracy']:.3f}")

    fold_df    = pd.DataFrame(fold_rows)
    summary_df = fold_df[["accuracy", "precision", "recall", "f1", "auc_roc",
                           "stage1_accuracy"]].agg(["mean", "std"]).T.reset_index()
    summary_df.columns = ["metric", "mean", "std"]

    conf_mat_mean = conf_mat_accum / len(fold_rows)

    print(f"\n  ── Hierarchical Results ────────────────────────────────────────")
    print(f"  Acc  = {fold_df['accuracy'].mean():.3f} ± {fold_df['accuracy'].std():.3f}")
    print(f"  F1   = {fold_df['f1'].mean():.3f} ± {fold_df['f1'].std():.3f}")
    print(f"  Stage1 = {fold_df['stage1_accuracy'].mean():.3f} ± {fold_df['stage1_accuracy'].std():.3f}")

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)

        fold_df.to_csv(os.path.join(output_dir, "hierarchical_results.csv"), index=False)
        summary_df.to_csv(os.path.join(output_dir, "hierarchical_summary.csv"), index=False)

        # Confusion matrix CSV
        if class_names_global is not None:
            cm_rows = []
            for i, tc in enumerate(class_names_global):
                for j, pc in enumerate(class_names_global):
                    cm_rows.append({
                        "true_class": tc,
                        "predicted_class": pc,
                        "normalised_freq": round(conf_mat_mean[i, j], 4),
                    })
            pd.DataFrame(cm_rows).to_csv(
                os.path.join(output_dir, "hierarchical_confusion.csv"), index=False
            )

        for fn in ["hierarchical_results.csv", "hierarchical_summary.csv",
                   "hierarchical_confusion.csv"]:
            p = os.path.join(output_dir, fn)
            if os.path.exists(p):
                print(f"Saved: {p}")

    return summary_df, fold_df


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Hierarchical LOSO classifier")
    parser.add_argument("--features", default=None,
                        help="Path to biomech_features_enhanced_detailed.csv")
    parser.add_argument("--output", default=None)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    feat_path = args.features or os.path.join(
        config.BASE_RESULTS_ROOT, "biomech_features_enhanced_detailed.csv"
    )
    if not os.path.exists(feat_path):
        # Fall back to basic features
        feat_path = os.path.join(config.BASE_RESULTS_ROOT, "biomech_features_detailed.csv")

    df = pd.read_csv(feat_path)
    run_hierarchical_classification(df, output_dir=args.output, save_csv=not args.no_save)


if __name__ == "__main__":
    _cli()
