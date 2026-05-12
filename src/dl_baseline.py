"""
dl_baseline.py — 1D-CNN deep learning baseline for lifting phase classification.

Operates on raw trunk-angle phase windows (MediaPipe-derived), resampled to a
fixed length of L=64 samples. LOSO 15-fold cross-validation, matching the
scheme used by all other classifiers. Saves results/dl_cnn_results.csv.

Architecture (PyTorch):
    Conv1d(1→32, k=7) → ReLU → MaxPool1d(2) →
    Conv1d(32→64, k=5) → ReLU → AdaptiveAvgPool1d(1) →
    Linear(64→64) → ReLU → Dropout(0.3) → Linear(64→4)
"""

import os
import warnings
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT    = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

WINDOW_LEN   = 64    # fixed length per phase window (samples at 30 Hz → ~2.1 s)
RANDOM_STATE = 42
BATCH_SIZE   = 32
MAX_EPOCHS   = 200
PATIENCE     = 15
POSE_EST     = "mediapipe"

LABELS_4CLASS = ["squat_noload", "squat_loaded", "bend_noload", "bend_loaded"]


# ── Data loading ──────────────────────────────────────────────────────────────

def _iter_trial_dirs(data_root: str):
    """Yield (participant_id, placement, trial_num, trial_dir) for all trials."""
    for participant in sorted(os.listdir(data_root)):
        p_dir = os.path.join(data_root, participant)
        if not os.path.isdir(p_dir) or not participant.startswith("Participant"):
            continue
        for placement in ["T1", "T6", "T9"]:
            pl_dir = os.path.join(p_dir, placement)
            if not os.path.isdir(pl_dir):
                continue
            for trial in sorted(os.listdir(pl_dir)):
                if not trial.startswith("Trial"):
                    continue
                try:
                    trial_num = int(trial.split("-")[1])
                except (IndexError, ValueError):
                    continue
                yield participant, placement, trial_num, os.path.join(pl_dir, trial)


def _load_raw_windows(data_root: str) -> pd.DataFrame:
    """
    Load per-phase raw angle windows from data files.

    Returns DataFrame with columns:
        participant_id, placement, trial_num, phase_id, phase_label,
        raw_window (numpy array of floats, length up to WINDOW_LEN)
    """
    rows = []

    for participant_id, placement, trial_num, trial_dir in _iter_trial_dirs(data_root):
        angles_csv = os.path.join(trial_dir, f"{POSE_EST}_angles.csv")
        phases_csv = os.path.join(trial_dir, "phase_labels.csv")

        if not os.path.exists(angles_csv) or not os.path.exists(phases_csv):
            continue

        video_df  = pd.read_csv(angles_csv)
        phases_df = pd.read_csv(phases_csv)

        angles = video_df["trunk_angle_degrees"].values

        for _, phase in phases_df.iterrows():
            label = str(phase["label"])
            if label not in LABELS_4CLASS:
                continue

            onset_f  = int(phase["onset_frame"])
            offset_f = int(phase["offset_frame"])
            onset_f  = max(0, min(onset_f,  len(angles) - 1))
            offset_f = max(0, min(offset_f, len(angles) - 1))
            if offset_f <= onset_f:
                continue

            seg = angles[onset_f : offset_f + 1].astype(float)
            rows.append({
                "participant_id": participant_id,
                "placement":      placement,
                "trial_num":      trial_num,
                "phase_id":       int(phase["phase_id"]),
                "phase_label":    label,
                "raw_window":     seg,
            })

    return pd.DataFrame(rows)


def _resample_window(seg: np.ndarray, length: int = WINDOW_LEN) -> np.ndarray:
    """Resample segment to fixed length via linear interpolation."""
    if len(seg) == length:
        return seg
    x_orig = np.linspace(0, 1, len(seg))
    x_new  = np.linspace(0, 1, length)
    return np.interp(x_new, x_orig, seg)


def _prepare_arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (X, y) arrays from the DataFrame.
    X: (N, WINDOW_LEN, 1) float32
    y: (N,) int32 class indices
    """
    label_map = {l: i for i, l in enumerate(LABELS_4CLASS)}
    X_list, y_list = [], []

    for _, row in df.iterrows():
        win = _resample_window(row["raw_window"])
        # Z-score normalise per window
        mu, sigma = np.mean(win), np.std(win)
        if sigma > 0:
            win = (win - mu) / sigma
        X_list.append(win.astype(np.float32))
        y_list.append(label_map[row["phase_label"]])

    X = np.array(X_list)[:, :, np.newaxis]   # (N, 64, 1)
    y = np.array(y_list, dtype=np.int32)
    return X, y


# ── Model definition (PyTorch) ────────────────────────────────────────────────

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class CNN1D(nn.Module):
    def __init__(self, n_classes: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.fc(self.conv(x))


def _train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_b)
    return total_loss / len(loader.dataset)


def _eval_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            total_loss += criterion(model(X_b), y_b).item() * len(y_b)
    return total_loss / len(loader.dataset)


# ── LOSO CV ───────────────────────────────────────────────────────────────────

def _loso_cnn(df: pd.DataFrame) -> List[Dict]:
    """Run LOSO 15-fold CNN CV. Returns list of per-fold result dicts."""
    from sklearn.metrics import f1_score, roc_auc_score
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")

    subjects = sorted(df["participant_id"].unique())
    rows = []

    for fold, subj in enumerate(subjects):
        train_df = df[df["participant_id"] != subj]
        test_df  = df[df["participant_id"] == subj]

        X_train, y_train = _prepare_arrays(train_df)
        X_test,  y_test  = _prepare_arrays(test_df)

        if len(X_train) < 4 or len(X_test) == 0:
            continue

        # PyTorch expects (N, C, L): channels first
        Xt = torch.from_numpy(X_train.transpose(0, 2, 1))  # (N, 1, 64)
        yt = torch.from_numpy(y_train).long()
        Xv = torch.from_numpy(X_test.transpose(0, 2, 1))
        yv = torch.from_numpy(y_test).long()

        # Train/val split within training fold (15% val)
        n_val  = max(1, int(0.15 * len(Xt)))
        idx    = torch.randperm(len(Xt), generator=torch.Generator().manual_seed(RANDOM_STATE))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        tr_loader  = DataLoader(TensorDataset(Xt[tr_idx], yt[tr_idx]),
                                batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(TensorDataset(Xt[val_idx], yt[val_idx]),
                                batch_size=BATCH_SIZE)

        torch.manual_seed(RANDOM_STATE)
        model     = CNN1D(n_classes=len(LABELS_4CLASS)).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        best_val_loss = float("inf")
        best_state    = None
        no_improve    = 0

        for epoch in range(MAX_EPOCHS):
            _train_epoch(model, tr_loader, criterion, optimizer, device)
            val_loss = _eval_loss(model, val_loader, criterion, device)
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_improve    = 0
            else:
                no_improve += 1
            if no_improve >= PATIENCE:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            logits  = model(Xv.to(device))
            y_proba = F.softmax(logits, dim=1).cpu().numpy()
            y_pred  = np.argmax(y_proba, axis=1)

        acc = float(np.mean(y_pred == y_test))
        f1  = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        try:
            auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))
        except ValueError:
            auc = float("nan")

        print(f"  Fold {fold:2d} ({subj}): acc={acc:.3f}  f1={f1:.3f}  auc={auc:.3f}  "
              f"(stopped ep {epoch+1})")
        rows.append({
            "fold":      fold,
            "subject":   subj,
            "n_test":    len(y_test),
            "accuracy":  round(acc, 4),
            "f1":        round(f1,  4),
            "auc_roc":   round(auc, 4),
        })

    return rows


# ── Main ──────────────────────────────────────────────────────────────────────

def run_dl_baseline(
    data_root:  Optional[str] = None,
    output_dir: Optional[str] = None,
) -> pd.DataFrame:
    if data_root is None:
        data_root = DATA_ROOT
    if output_dir is None:
        output_dir = RESULTS_DIR

    print("Loading raw phase windows …")
    df = _load_raw_windows(data_root)
    print(f"  {len(df)} phases from {df['participant_id'].nunique()} subjects")

    if df.empty:
        print("No data found — aborting.")
        return pd.DataFrame()

    # Use T9 placement only (best validated, consistent with feature pipeline)
    df_t9 = df[df["placement"] == "T9"].copy()
    print(f"  T9 only: {len(df_t9)} phases")

    print("\nRunning 1D-CNN LOSO …")
    fold_rows = _loso_cnn(df_t9)

    if not fold_rows:
        print("No fold results — aborting.")
        return pd.DataFrame()

    results_df = pd.DataFrame(fold_rows)

    mean_acc = results_df["accuracy"].mean()
    std_acc  = results_df["accuracy"].std()
    mean_f1  = results_df["f1"].mean()
    std_f1   = results_df["f1"].std()
    mean_auc = results_df["auc_roc"].mean()
    std_auc  = results_df["auc_roc"].std()

    print(f"\n1D-CNN (T9, LOSO):")
    print(f"  accuracy : {mean_acc:.3f} ± {std_acc:.3f}")
    print(f"  F1       : {mean_f1:.3f} ± {std_f1:.3f}")
    print(f"  AUC      : {mean_auc:.3f} ± {std_auc:.3f}")

    # Append summary row
    summary = pd.DataFrame([{
        "fold": "mean", "subject": "all", "n_test": results_df["n_test"].sum(),
        "accuracy": round(mean_acc, 4), "f1": round(mean_f1, 4),
        "auc_roc": round(mean_auc, 4),
    }])
    out_df = pd.concat([results_df, summary], ignore_index=True)

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "dl_cnn_results.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return out_df


if __name__ == "__main__":
    run_dl_baseline()
