"""
xgboost_classifier.py — XGBoost and LightGBM classification with Optuna HPO.

Runs the same 3-task LOSO evaluation as ml_classifier.py but replaces
sklearn GradientBoostingClassifier with XGBoost and LightGBM, each tuned
via Bayesian optimisation (Optuna, 30 trials per inner-CV objective).

Outputs
-------
results/xgboost_results_per_fold.csv
results/xgboost_results_summary.csv
results/lgbm_results_per_fold.csv
results/lgbm_results_summary.csv

CLI
---
  python -m src.xgboost_classifier [--features FILE] [--output DIR] [--n-trials N]
"""

from __future__ import annotations

import argparse
import logging
import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config
from .ml_classifier import FEATURE_COLS, TASKS

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

RANDOM_STATE  = 42
N_OPTUNA_TRIALS = 30   # reduced from 50 for faster runtime; increase for final runs
INNER_CV_FOLDS  = 5


# ── Optuna objective factories ────────────────────────────────────────────────

def _xgb_objective(trial, X_tr, y_tr, n_classes):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 50, 300),
        "max_depth":         trial.suggest_int("max_depth", 2, 8),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "use_label_encoder": False,
        "eval_metric":       "mlogloss" if n_classes > 2 else "logloss",
        "random_state":      RANDOM_STATE,
        "n_jobs":            1,        # GPU handles parallelism; n_jobs>1 conflicts with device='cuda'
        "verbosity":         0,
        "device":            "cuda",
        "tree_method":       "hist",   # required for CUDA in XGBoost 3.x
    }
    if n_classes > 2:
        params["objective"] = "multi:softprob"
        params["num_class"] = n_classes
    clf = xgb.XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=INNER_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for tr_idx, val_idx in cv.split(X_tr, y_tr):
        clf.fit(X_tr[tr_idx], y_tr[tr_idx], verbose=False)
        pred = clf.predict(X_tr[val_idx])
        scores.append(f1_score(y_tr[val_idx], pred, average="macro", zero_division=0))
    return float(np.mean(scores))


def _lgb_objective(trial, X_tr, y_tr, n_classes):
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 50, 300),
        "max_depth":         trial.suggest_int("max_depth", 2, 8),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
        "random_state":      RANDOM_STATE,
        "n_jobs":            -1,
        "verbose":           -1,
        "objective":         "multiclass" if n_classes > 2 else "binary",
        "num_class":         n_classes if n_classes > 2 else None,
    }
    if params["num_class"] is None:
        del params["num_class"]
    clf = lgb.LGBMClassifier(**params)
    cv = StratifiedKFold(n_splits=INNER_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for tr_idx, val_idx in cv.split(X_tr, y_tr):
        clf.fit(X_tr[tr_idx], y_tr[tr_idx])
        pred = clf.predict(X_tr[val_idx])
        scores.append(f1_score(y_tr[val_idx], pred, average="macro", zero_division=0))
    return float(np.mean(scores))


# ── LOSO fold runner ──────────────────────────────────────────────────────────

def _loso_evaluate_boosting(
    X: np.ndarray,
    phase_labels: pd.Series,
    groups: np.ndarray,
    task_key: str,
    task_cfg: Dict,
    model_type: str,
    n_trials: int,
) -> Tuple[List[Dict], np.ndarray, List[str]]:
    logo = LeaveOneGroupOut()

    if task_cfg["map"] is not None:
        y_str = phase_labels.map(task_cfg["map"]).values
    else:
        y_str = phase_labels.values

    le = LabelEncoder()
    y  = le.fit_transform(y_str)
    class_names = list(le.classes_)
    n_classes   = len(class_names)
    is_binary   = task_cfg["binary"]

    fold_rows: List[Dict] = []
    conf_mat_accum = np.zeros((n_classes, n_classes), dtype=float)

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        held_out = groups[test_idx[0]]
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        scaler  = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        # Optuna study
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        obj_fn = (
            (lambda t: _xgb_objective(t, X_tr_sc, y_tr, n_classes))
            if model_type == "xgboost"
            else (lambda t: _lgb_objective(t, X_tr_sc, y_tr, n_classes))
        )
        study.optimize(obj_fn, n_trials=n_trials, show_progress_bar=False)
        best_params = study.best_params

        # Rebuild best model
        if model_type == "xgboost":
            extra = {"use_label_encoder": False, "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
                     "verbosity": 0, "random_state": RANDOM_STATE, "n_jobs": 1,
                     "device": "cuda", "tree_method": "hist"}
            if n_classes > 2:
                extra["objective"] = "multi:softprob"
                extra["num_class"] = n_classes
            clf = xgb.XGBClassifier(**{**best_params, **extra})
        else:
            extra = {"verbose": -1, "random_state": RANDOM_STATE, "n_jobs": -1,
                     "objective": "multiclass" if n_classes > 2 else "binary"}
            if n_classes > 2:
                extra["num_class"] = n_classes
            clf = lgb.LGBMClassifier(**{**best_params, **extra})

        clf.fit(X_tr_sc, y_tr)
        y_pred = clf.predict(X_te_sc)
        y_prob = clf.predict_proba(X_te_sc) if hasattr(clf, "predict_proba") else None

        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_te, y_pred, average="macro", zero_division=0)
        f1   = f1_score(y_te, y_pred, average="macro", zero_division=0)

        auc = np.nan
        if y_prob is not None:
            try:
                if is_binary:
                    pos_enc = int(le.transform([task_cfg["pos_label"]])[0])
                    auc = roc_auc_score((y_te == pos_enc).astype(int), y_prob[:, pos_enc])
                else:
                    auc = roc_auc_score(y_te, y_prob, multi_class="ovr", average="macro")
            except Exception:
                auc = np.nan

        fold_rows.append({
            "model":       model_type,
            "task":        task_key,
            "fold":        fold_idx,
            "subject":     f"Participant-{held_out + 1:02d}",
            "n_test":      len(y_te),
            "accuracy":    acc,
            "precision":   prec,
            "recall":      rec,
            "f1":          f1,
            "auc_roc":     auc,
        })

        cm = confusion_matrix(y_te, y_pred, labels=list(range(n_classes)))
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        conf_mat_accum += cm_norm

        print(f"    Fold {fold_idx+1:2d}: Acc={acc:.3f}  F1={f1:.3f}")

    return fold_rows, conf_mat_accum / max(len(fold_rows), 1), class_names


# ── Main runner ───────────────────────────────────────────────────────────────

def run_boosting_classification(
    df: pd.DataFrame,
    output_dir: Optional[str] = None,
    n_trials: int = N_OPTUNA_TRIALS,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run XGBoost and LightGBM LOSO evaluation. Returns (xgb_summary, lgb_summary)."""
    if output_dir is None:
        output_dir = config.BASE_RESULTS_ROOT

    avail = [c for c in FEATURE_COLS if c in df.columns]
    # Also pick up enhanced features if available
    from .enhanced_features import NEW_FEATURE_COLS
    avail += [c for c in NEW_FEATURE_COLS if c in df.columns and c not in avail]

    df = df.dropna(subset=avail)
    X  = df[avail].values.astype(float)

    le_group = LabelEncoder()
    groups   = le_group.fit_transform(df["participant_id"].values)

    metric_cols = ["accuracy", "precision", "recall", "f1", "auc_roc"]
    xgb_summary = lgb_summary = pd.DataFrame()

    for model_type in ["xgboost", "lightgbm"]:
        print(f"\n══ {model_type.upper()} (Optuna n_trials={n_trials}) ══════════════════")
        model_fold_rows: List[Dict] = []
        for task_key, task_cfg in TASKS.items():
            print(f"  Task: {task_cfg['description']}")
            fold_rows, _, _ = _loso_evaluate_boosting(
                X, df["phase_label"], groups,
                task_key=task_key, task_cfg=task_cfg,
                model_type=model_type, n_trials=n_trials,
            )
            model_fold_rows.extend(fold_rows)

        fold_df = pd.DataFrame(model_fold_rows)
        summary_df = (
            fold_df.groupby(["model", "task"])[metric_cols]
            .agg(["mean", "std"]).reset_index()
        )
        summary_df.columns = [f"{a}_{b}" if b else a for a, b in summary_df.columns]

        if save_csv:
            os.makedirs(output_dir, exist_ok=True)
            prefix = "xgboost" if model_type == "xgboost" else "lgbm"
            fold_path = os.path.join(output_dir, f"{prefix}_results_per_fold.csv")
            sum_path  = os.path.join(output_dir, f"{prefix}_results_summary.csv")
            fold_df.to_csv(fold_path, index=False)
            summary_df.to_csv(sum_path, index=False)
            print(f"Saved: {fold_path}")
            print(f"Saved: {sum_path}")

        print(f"\n── {model_type.upper()} Summary ──")
        for _, row in summary_df.iterrows():
            print(f"  {row['task']:<18} Acc={row['accuracy_mean']:.3f}±{row['accuracy_std']:.3f}  "
                  f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f}")

        if model_type == "xgboost":
            xgb_summary = summary_df
        else:
            lgb_summary = summary_df

    return xgb_summary, lgb_summary


def _cli():
    parser = argparse.ArgumentParser(description="XGBoost + LightGBM LOSO classifier")
    parser.add_argument("--features", default=None)
    parser.add_argument("--output",   default=None)
    parser.add_argument("--n-trials", type=int, default=N_OPTUNA_TRIALS)
    parser.add_argument("--no-save",  action="store_true")
    args = parser.parse_args()

    feat_path = args.features or os.path.join(
        config.BASE_RESULTS_ROOT, "biomech_features_enhanced_detailed.csv"
    )
    if not os.path.exists(feat_path):
        feat_path = os.path.join(config.BASE_RESULTS_ROOT, "biomech_features_detailed.csv")
    df = pd.read_csv(feat_path)
    run_boosting_classification(df, output_dir=args.output,
                                n_trials=args.n_trials, save_csv=not args.no_save)


if __name__ == "__main__":
    _cli()
