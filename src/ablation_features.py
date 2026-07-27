"""
ablation_features.py — 18-feature vs 25-feature LOSO ablation study.

Compares hierarchical cascade and LR baseline classifiers trained with
the original 18 biomechanical features vs the augmented 25-feature set.
Saves results/ablation_features.csv.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import cross_val_score
from typing import List, Tuple, Dict

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.statistical_tests import rank_biserial_r

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR  = os.path.join(PROJECT_ROOT, "results")

RANDOM_STATE = 42

# ── Feature sets ──────────────────────────────────────────────────────────────

FEATURES_18 = [
    "peak_angle_deg", "mean_angle_deg", "onset_angle_deg", "offset_angle_deg",
    "duration_sec", "time_to_peak_sec", "time_from_peak_sec", "symmetry_ratio",
    "peak_angular_vel_deg_s", "mean_angular_vel_deg_s",
    "flexion_velocity_deg_s", "extension_velocity_deg_s",
    "prop_above_30", "prop_above_45", "prop_above_60",
    "time_above_30_sec", "time_above_60_sec", "angle_time_integral",
]

FEATURES_7_NEW = [
    "velocity_asymmetry_ratio", "angle_skewness", "angle_kurtosis",
    "mean_jerk_deg_s3", "peak_jerk_deg_s3", "rms_velocity_deg_s",
    "hold_duration_ratio",
]

FEATURES_25 = FEATURES_18 + FEATURES_7_NEW


# ── LOSO helpers ──────────────────────────────────────────────────────────────

def _loso_folds(df: pd.DataFrame):
    subjects = df["participant_id"].unique()
    for subj in sorted(subjects):
        train = df[df["participant_id"] != subj]
        test  = df[df["participant_id"] == subj]
        yield subj, train, test


def _hierarchical_loso(df: pd.DataFrame, features: List[str]) -> List[float]:
    """
    Two-stage hierarchical cascade (squat/bend → load condition) with LOSO.
    Returns per-fold 4-class accuracy list.
    """
    le_stage1 = LabelEncoder()
    le_load   = LabelEncoder()

    accs = []
    for _, train, test in _loso_folds(df):
        X_train = train[features].values
        X_test  = test[features].values

        # Stage 1: squat vs bend
        y1_train = (train["phase_label"].str.startswith("squat")).astype(int).values
        y1_test  = (test["phase_label"].str.startswith("squat")).astype(int).values

        scaler1 = StandardScaler().fit(X_train)
        clf1 = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
        clf1.fit(scaler1.transform(X_train), y1_train)
        y1_pred = clf1.predict(scaler1.transform(X_test))

        # Stage 2: per-task load classifier
        preds_4class = []
        for i, (is_squat_pred, row) in enumerate(zip(y1_pred, test.itertuples())):
            task_str = "squat" if is_squat_pred else "bend"
            train_sub = train[train["phase_label"].str.startswith(task_str)]
            if len(train_sub) < 4:
                preds_4class.append("unknown")
                continue
            y2_train = (train_sub["phase_label"].str.endswith("loaded")).astype(int).values
            X2_train = train_sub[features].values
            scaler2 = StandardScaler().fit(X2_train)
            clf2 = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
            clf2.fit(scaler2.transform(X2_train), y2_train)
            test_row = np.array([[getattr(row, f) for f in features]])
            is_loaded = clf2.predict(scaler2.transform(test_row))[0]
            label = f"{task_str}_{'loaded' if is_loaded else 'noload'}"
            preds_4class.append(label)

        true_4class = test["phase_label"].values
        acc = np.mean(np.array(preds_4class) == true_4class)
        accs.append(acc)

    return accs


def _lr_loso(df: pd.DataFrame, features: List[str]) -> List[float]:
    """Flat LR on 4-class label with LOSO. Returns per-fold accuracy list."""
    accs = []
    le = LabelEncoder()
    all_labels = df["phase_label"].unique()
    le.fit(all_labels)

    for _, train, test in _loso_folds(df):
        X_train = train[features].values
        X_test  = test[features].values
        y_train = le.transform(train["phase_label"].values)
        y_test  = le.transform(test["phase_label"].values)

        scaler = StandardScaler().fit(X_train)
        clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        clf.fit(scaler.transform(X_train), y_train)
        acc = np.mean(clf.predict(scaler.transform(X_test)) == y_test)
        accs.append(acc)

    return accs


def _knn_loso(df: pd.DataFrame, features: List[str]) -> List[float]:
    """Flat kNN (k=5) on 4-class label with LOSO. Returns per-fold accuracy list.

    Matches the kNN definition in ml_classifier.py's _build_classifiers()
    (KNeighborsClassifier(n_neighbors=5)) — kNN is the actual best-performing
    classifier on the 4-class task after the 25-feature flat-baseline fix, so
    the feature ablation is reported against it, not the deprecated
    Hierarchical cascade.
    """
    accs = []
    le = LabelEncoder()
    all_labels = df["phase_label"].unique()
    le.fit(all_labels)

    for _, train, test in _loso_folds(df):
        X_train = train[features].values
        X_test  = test[features].values
        y_train = le.transform(train["phase_label"].values)
        y_test  = le.transform(test["phase_label"].values)

        scaler = StandardScaler().fit(X_train)
        clf = KNeighborsClassifier(n_neighbors=5)
        clf.fit(scaler.transform(X_train), y_train)
        acc = np.mean(clf.predict(scaler.transform(X_test)) == y_test)
        accs.append(acc)

    return accs


# ── Main ──────────────────────────────────────────────────────────────────────

def run_ablation(
    features_csv: str | None = None,
    output_dir: str | None = None,
) -> pd.DataFrame:
    if features_csv is None:
        features_csv = os.path.join(RESULTS_DIR, "biomech_features_enhanced_detailed.csv")
    if output_dir is None:
        output_dir = RESULTS_DIR

    df = pd.read_csv(features_csv)
    # Use the primary pose estimator (yolo); fall back to mediapipe if absent
    if "pose_estimator" in df.columns:
        estimators = df["pose_estimator"].unique()
        primary = "yolo" if "yolo" in estimators else estimators[0]
        df = df[df["pose_estimator"] == primary].copy()
    df = df.dropna(subset=FEATURES_25 + ["phase_label", "participant_id"])

    print(f"Ablation: {len(df)} phases, {df['participant_id'].nunique()} subjects")

    results = []

    for feat_set_name, feats in [("18-feature", FEATURES_18), ("25-feature", FEATURES_25)]:
        print(f"\nRunning hierarchical LOSO ({feat_set_name})...")
        hier_accs = _hierarchical_loso(df, feats)
        print(f"  Hierarchical: {np.mean(hier_accs):.3f} ± {np.std(hier_accs):.3f}")

        print(f"Running LR LOSO ({feat_set_name})...")
        lr_accs = _lr_loso(df, feats)
        print(f"  LR: {np.mean(lr_accs):.3f} ± {np.std(lr_accs):.3f}")

        print(f"Running kNN LOSO ({feat_set_name})...")
        knn_accs = _knn_loso(df, feats)
        print(f"  kNN: {np.mean(knn_accs):.3f} ± {np.std(knn_accs):.3f}")

        results.append({
            "feature_set": feat_set_name,
            "n_features": len(feats),
            "classifier": "hierarchical",
            "mean_accuracy": round(np.mean(hier_accs), 4),
            "std_accuracy": round(np.std(hier_accs), 4),
            "per_fold_accs": hier_accs,
        })
        results.append({
            "feature_set": feat_set_name,
            "n_features": len(feats),
            "classifier": "lr_flat",
            "mean_accuracy": round(np.mean(lr_accs), 4),
            "std_accuracy": round(np.std(lr_accs), 4),
            "per_fold_accs": lr_accs,
        })
        results.append({
            "feature_set": feat_set_name,
            "n_features": len(feats),
            "classifier": "knn_flat",
            "mean_accuracy": round(np.mean(knn_accs), 4),
            "std_accuracy": round(np.std(knn_accs), 4),
            "per_fold_accs": knn_accs,
        })

    # Paired Wilcoxon: 25-feat hierarchical vs 18-feat hierarchical
    hier_18 = next(r["per_fold_accs"] for r in results
                   if r["feature_set"] == "18-feature" and r["classifier"] == "hierarchical")
    hier_25 = next(r["per_fold_accs"] for r in results
                   if r["feature_set"] == "25-feature" and r["classifier"] == "hierarchical")

    lr_18 = next(r["per_fold_accs"] for r in results
                 if r["feature_set"] == "18-feature" and r["classifier"] == "lr_flat")
    lr_25 = next(r["per_fold_accs"] for r in results
                 if r["feature_set"] == "25-feature" and r["classifier"] == "lr_flat")

    knn_18 = next(r["per_fold_accs"] for r in results
                  if r["feature_set"] == "18-feature" and r["classifier"] == "knn_flat")
    knn_25 = next(r["per_fold_accs"] for r in results
                  if r["feature_set"] == "25-feature" and r["classifier"] == "knn_flat")

    try:
        w_hier, p_hier = wilcoxon(hier_25, hier_18)
    except ValueError:
        w_hier, p_hier = float("nan"), float("nan")
    try:
        w_lr, p_lr = wilcoxon(lr_25, lr_18)
    except ValueError:
        w_lr, p_lr = float("nan"), float("nan")
    try:
        w_knn, p_knn = wilcoxon(knn_25, knn_18)
    except ValueError:
        w_knn, p_knn = float("nan"), float("nan")

    r_hier = rank_biserial_r(np.array(hier_25), np.array(hier_18))
    r_lr   = rank_biserial_r(np.array(lr_25),   np.array(lr_18))
    r_knn  = rank_biserial_r(np.array(knn_25),  np.array(knn_18))

    delta_hier = np.mean(hier_25) - np.mean(hier_18)
    delta_lr   = np.mean(lr_25)   - np.mean(lr_18)
    delta_knn  = np.mean(knn_25)  - np.mean(knn_18)

    print(f"\nHierarchical 25 vs 18: Δacc={delta_hier:+.4f}  W={w_hier:.1f}  p={p_hier:.4f}  r={r_hier:.4f}")
    print(f"LR          25 vs 18: Δacc={delta_lr:+.4f}  W={w_lr:.1f}  p={p_lr:.4f}  r={r_lr:.4f}")
    print(f"kNN         25 vs 18: Δacc={delta_knn:+.4f}  W={w_knn:.1f}  p={p_knn:.4f}  r={r_knn:.4f}")

    # Build output DataFrame (without the per_fold lists)
    out_rows = []
    for r in results:
        out_rows.append({
            "feature_set":   r["feature_set"],
            "n_features":    r["n_features"],
            "classifier":    r["classifier"],
            "mean_accuracy": r["mean_accuracy"],
            "std_accuracy":  r["std_accuracy"],
        })

    # Add delta rows
    out_rows.append({
        "feature_set":   "delta (25-18)",
        "n_features":    7,
        "classifier":    "hierarchical",
        "mean_accuracy": round(delta_hier, 4),
        "std_accuracy":  round(p_hier, 4),
    })
    out_rows.append({
        "feature_set":   "delta (25-18)",
        "n_features":    7,
        "classifier":    "lr_flat",
        "mean_accuracy": round(delta_lr, 4),
        "std_accuracy":  round(p_lr, 4),
    })

    out_df = pd.DataFrame(out_rows)

    # Richer CSV with wilcoxon columns separately
    wilcoxon_rows = [
        {"comparison": "hierarchical_25_vs_18", "delta_accuracy": round(delta_hier, 4),
         "wilcoxon_W": round(w_hier, 2), "p_value": round(p_hier, 4)},
        {"comparison": "lr_flat_25_vs_18",      "delta_accuracy": round(delta_lr, 4),
         "wilcoxon_W": round(w_lr, 2),   "p_value": round(p_lr, 4)},
    ]
    _stats_by_clf = {
        "hierarchical": (w_hier, p_hier, r_hier),
        "lr_flat":      (w_lr,   p_lr,   r_lr),
        "knn_flat":     (w_knn,  p_knn,  r_knn),
    }
    ablation_df = pd.DataFrame([
        {
            "feature_set": r["feature_set"], "n_features": r["n_features"],
            "classifier": r["classifier"],
            "mean_accuracy": r["mean_accuracy"], "std_accuracy": r["std_accuracy"],
            "wilcoxon_W": (
                round(_stats_by_clf[r["classifier"]][0], 2)
                if r["feature_set"] == "25-feature" else float("nan")
            ),
            "wilcoxon_p": (
                round(_stats_by_clf[r["classifier"]][1], 4)
                if r["feature_set"] == "25-feature" else float("nan")
            ),
            "effect_size_r": (
                round(_stats_by_clf[r["classifier"]][2], 4)
                if r["feature_set"] == "25-feature" else float("nan")
            ),
        }
        for r in results
    ])

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "ablation_features.csv")
    ablation_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(ablation_df.to_string(index=False))
    return ablation_df


if __name__ == "__main__":
    run_ablation()
