"""
mlp_classifier.py — PyTorch MLP classifier with LOSO cross-validation.

Architecture
------------
Input(F) → BatchNorm → Linear(64) → ReLU → Dropout(0.3)
         → Linear(32) → ReLU → Dropout(0.2) → Linear(n_classes)

Training: Adam (lr=1e-3), early stopping (patience=20 epochs), up to 300 epochs.
StandardScaler fit on training fold only (no leakage).

Outputs
-------
results/mlp_results_per_fold.csv
results/mlp_results_summary.csv

CLI
---
  python -m src.mlp_classifier [--features FILE] [--output DIR] [--epochs N]
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder, StandardScaler

from . import config
from .ml_classifier import FEATURE_COLS, TASKS
from .enhanced_features import NEW_FEATURE_COLS

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PoseNet(nn.Module):
    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(n_features),
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def _train_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    max_epochs: int = 300,
    patience: int = 20,
    lr: float = 1e-3,
) -> PoseNet:
    torch.manual_seed(RANDOM_STATE)
    model = PoseNet(X_tr.shape[1], n_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    Xt = torch.FloatTensor(X_tr).to(DEVICE)
    yt = torch.LongTensor(y_tr).to(DEVICE)
    Xv = torch.FloatTensor(X_val).to(DEVICE)
    yv = torch.LongTensor(y_val).to(DEVICE)

    best_val_loss = float("inf")
    best_state    = None
    no_improve    = 0

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(Xt), yt)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(Xv), yv).item()

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve    = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _loso_evaluate_mlp(
    X: np.ndarray,
    phase_labels: pd.Series,
    groups: np.ndarray,
    task_key: str,
    task_cfg: Dict,
    max_epochs: int,
) -> List[Dict]:
    from sklearn.model_selection import train_test_split

    logo = LeaveOneGroupOut()

    if task_cfg["map"] is not None:
        y_str = phase_labels.map(task_cfg["map"]).values
    else:
        y_str = phase_labels.values

    le = LabelEncoder()
    y  = le.fit_transform(y_str)
    n_classes   = len(le.classes_)
    is_binary   = task_cfg["binary"]

    fold_rows: List[Dict] = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        held_out = groups[test_idx[0]]
        X_tr_full, X_te = X[train_idx], X[test_idx]
        y_tr_full, y_te = y[train_idx], y[test_idx]

        # Split train into train+val (80/20 stratified)
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_tr_full, y_tr_full, test_size=0.2,
                stratify=y_tr_full, random_state=RANDOM_STATE
            )
        except ValueError:
            X_tr, X_val, y_tr, y_val = X_tr_full, X_tr_full[:5], y_tr_full, y_tr_full[:5]

        scaler   = StandardScaler()
        X_tr_sc  = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        X_te_sc  = scaler.transform(X_te)

        model = _train_fold(X_tr_sc, y_tr, X_val_sc, y_val,
                            n_classes=n_classes, max_epochs=max_epochs)

        model.eval()
        with torch.no_grad():
            logits = model(torch.FloatTensor(X_te_sc).to(DEVICE)).cpu().numpy()
        y_pred = logits.argmax(axis=1)
        y_prob = torch.softmax(torch.FloatTensor(logits), dim=1).numpy()

        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_te, y_pred, average="macro", zero_division=0)
        f1   = f1_score(y_te, y_pred, average="macro", zero_division=0)

        auc = np.nan
        try:
            if is_binary:
                pos_enc = int(le.transform([task_cfg["pos_label"]])[0])
                auc = roc_auc_score((y_te == pos_enc).astype(int), y_prob[:, pos_enc])
            else:
                auc = roc_auc_score(y_te, y_prob, multi_class="ovr", average="macro")
        except Exception:
            auc = np.nan

        fold_rows.append({
            "task":       task_key,
            "fold":       fold_idx,
            "subject":    f"Participant-{held_out + 1:02d}",
            "n_test":     len(y_te),
            "accuracy":   acc,
            "precision":  prec,
            "recall":     rec,
            "f1":         f1,
            "auc_roc":    auc,
        })

        print(f"    Fold {fold_idx+1:2d}: Acc={acc:.3f}  F1={f1:.3f}")

    return fold_rows


def run_mlp_classification(
    df: pd.DataFrame,
    output_dir: Optional[str] = None,
    max_epochs: int = 300,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if output_dir is None:
        output_dir = config.BASE_RESULTS_ROOT

    avail  = [c for c in FEATURE_COLS if c in df.columns]
    avail += [c for c in NEW_FEATURE_COLS if c in df.columns and c not in avail]

    df = df.dropna(subset=avail)
    X  = df[avail].values.astype(float)

    le_group = LabelEncoder()
    groups   = le_group.fit_transform(df["participant_id"].values)

    print(f"\n══ MLP Classifier (device={DEVICE}, max_epochs={max_epochs}) ══════════")
    print(f"  Features: {len(avail)}  |  Samples: {len(df)}")

    all_fold_rows: List[Dict] = []
    for task_key, task_cfg in TASKS.items():
        print(f"\n  Task: {task_cfg['description']}")
        fold_rows = _loso_evaluate_mlp(
            X, df["phase_label"], groups,
            task_key=task_key, task_cfg=task_cfg,
            max_epochs=max_epochs,
        )
        all_fold_rows.extend(fold_rows)

    fold_df = pd.DataFrame(all_fold_rows)
    metric_cols = ["accuracy", "precision", "recall", "f1", "auc_roc"]
    summary_df  = (
        fold_df.groupby("task")[metric_cols]
        .agg(["mean", "std"]).reset_index()
    )
    summary_df.columns = [f"{a}_{b}" if b else a for a, b in summary_df.columns]

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)
        fp = os.path.join(output_dir, "mlp_results_per_fold.csv")
        sp = os.path.join(output_dir, "mlp_results_summary.csv")
        fold_df.to_csv(fp, index=False)
        summary_df.to_csv(sp, index=False)
        print(f"\nSaved: {fp}")
        print(f"Saved: {sp}")

    print("\n── MLP Summary ──────────────────────────────────────────────────")
    for _, row in summary_df.iterrows():
        print(f"  {row['task']:<18}  "
              f"Acc={row['accuracy_mean']:.3f}±{row['accuracy_std']:.3f}  "
              f"F1={row['f1_mean']:.3f}±{row['f1_std']:.3f}")

    return summary_df, fold_df


def _cli():
    parser = argparse.ArgumentParser(description="MLP LOSO classifier")
    parser.add_argument("--features", default=None)
    parser.add_argument("--output",   default=None)
    parser.add_argument("--epochs",   type=int, default=300)
    parser.add_argument("--no-save",  action="store_true")
    args = parser.parse_args()

    feat_path = args.features or os.path.join(
        config.BASE_RESULTS_ROOT, "biomech_features_enhanced_detailed.csv"
    )
    if not os.path.exists(feat_path):
        feat_path = os.path.join(config.BASE_RESULTS_ROOT, "biomech_features_detailed.csv")
    df = pd.read_csv(feat_path)
    run_mlp_classification(df, output_dir=args.output,
                           max_epochs=args.epochs, save_csv=not args.no_save)


if __name__ == "__main__":
    _cli()
