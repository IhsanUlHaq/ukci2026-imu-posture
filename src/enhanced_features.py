"""
enhanced_features.py — Extends biomechanical feature set with 7 load-sensitive features.

Reads results/biomech_features_detailed.csv (18 features) and re-computes each
phase window to add:

  velocity_asymmetry_ratio   — flexion_vel / extension_vel  (loaded squats decelerate asymmetrically)
  angle_skewness             — scipy.stats.skew of angle window  (load shifts distribution)
  angle_kurtosis             — scipy.stats.kurtosis of angle window
  mean_jerk_deg_s3           — mean |d³angle/dt³|  (jerk increases with load)
  peak_jerk_deg_s3           — max  |d³angle/dt³|
  rms_velocity_deg_s         — √(mean(ω²))  (RMS angular velocity)
  hold_duration_ratio        — fraction of phase spent within ±5° of peak  (loaded plateau)

Output
------
results/biomech_features_enhanced_detailed.csv   — 25 features per phase
results/biomech_features_enhanced_summary.csv    — mean ± SD by (phase × placement)

CLI
---
  python -m src.enhanced_features [--data-root PATH] [--estimator mediapipe|yolo]
                                   [--output DIR]
"""

from __future__ import annotations

import argparse
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.stats import skew, kurtosis

from . import config
from .biomech_features import (
    _FEATURE_COLS,
    _iter_trials,
    VELOCITY_SMOOTH_FRAMES,
    summarise_biomech_features,
)
from .segment_phases import load_phase_labels

# ── 7 new feature names ───────────────────────────────────────────────────────
NEW_FEATURE_COLS = [
    "velocity_asymmetry_ratio",
    "angle_skewness",
    "angle_kurtosis",
    "mean_jerk_deg_s3",
    "peak_jerk_deg_s3",
    "rms_velocity_deg_s",
    "hold_duration_ratio",
]

ALL_FEATURE_COLS = _FEATURE_COLS + NEW_FEATURE_COLS
HOLD_BAND_DEG = 5.0  # ±5° band around peak for hold_duration_ratio


def _compute_new_features(
    times: np.ndarray,
    angles: np.ndarray,
    phase_row: pd.Series,
) -> Dict:
    """Compute the 7 new load-sensitive features for one phase window."""
    onset_f  = max(0, min(int(phase_row["onset_frame"]),  len(times) - 1))
    peak_f   = max(0, min(int(phase_row["peak_frame"]),   len(times) - 1))
    offset_f = max(0, min(int(phase_row["offset_frame"]), len(times) - 1))

    seg_times  = times[onset_f : offset_f + 1]
    seg_angles = angles[onset_f : offset_f + 1]

    if len(seg_times) < 4:
        return {k: np.nan for k in NEW_FEATURE_COLS}

    dt_arr = np.diff(seg_times)
    dt_arr = np.where(dt_arr > 0, dt_arr, 1 / 30.0)
    median_dt = float(np.median(dt_arr))

    smooth_w = min(VELOCITY_SMOOTH_FRAMES, len(seg_angles))
    smoothed = uniform_filter1d(seg_angles.astype(float), size=smooth_w, mode="nearest")

    # Angular velocity (1st derivative)
    ang_vel = np.diff(smoothed) / dt_arr  # signed

    # Angular acceleration (2nd derivative)
    dt2 = dt_arr[:-1] if len(dt_arr) > 1 else dt_arr
    dt2 = np.where(dt2 > 0, dt2, 1 / 30.0)
    ang_acc = np.diff(ang_vel) / dt2 if len(ang_vel) > 1 else np.array([0.0])

    # Jerk (3rd derivative)
    dt3 = dt2[:-1] if len(dt2) > 1 else dt2
    dt3 = np.where(dt3 > 0, dt3, 1 / 30.0)
    ang_jerk = np.diff(ang_acc) / dt3 if len(ang_acc) > 1 else np.array([0.0])

    # Sub-phase velocities (using the same convention as biomech_features.py)
    flex_idx  = peak_f - onset_f
    t_onset   = float(times[onset_f])
    t_peak    = float(times[peak_f])
    t_offset  = float(times[offset_f])
    time_to_peak   = t_peak  - t_onset
    time_from_peak = t_offset - t_peak
    peak_angle  = float(seg_angles[flex_idx])
    onset_angle = float(seg_angles[0])
    offset_angle = float(seg_angles[-1])

    flex_vel = (peak_angle - onset_angle)  / time_to_peak   if time_to_peak   > 0 else np.nan
    ext_vel  = (peak_angle - offset_angle) / time_from_peak if time_from_peak > 0 else np.nan

    vel_asym = float(flex_vel / ext_vel) if (ext_vel is not None and not np.isnan(ext_vel) and ext_vel != 0) else np.nan

    # Angle distribution statistics
    a_skew = float(skew(seg_angles))
    a_kurt = float(kurtosis(seg_angles))

    # Jerk stats
    mean_jerk = float(np.mean(np.abs(ang_jerk))) if len(ang_jerk) > 0 else np.nan
    peak_jerk = float(np.max(np.abs(ang_jerk)))  if len(ang_jerk) > 0 else np.nan

    # RMS angular velocity
    rms_vel = float(np.sqrt(np.mean(ang_vel ** 2))) if len(ang_vel) > 0 else np.nan

    # Hold duration ratio: fraction of phase within ±HOLD_BAND_DEG of peak
    hold_mask = np.abs(seg_angles - peak_angle) <= HOLD_BAND_DEG
    hold_ratio = float(np.mean(hold_mask))

    return {
        "velocity_asymmetry_ratio": vel_asym,
        "angle_skewness":           a_skew,
        "angle_kurtosis":           a_kurt,
        "mean_jerk_deg_s3":         mean_jerk,
        "peak_jerk_deg_s3":         peak_jerk,
        "rms_velocity_deg_s":       rms_vel,
        "hold_duration_ratio":      hold_ratio,
    }


def run_enhanced_features(
    data_root: Optional[str] = None,
    pose_estimator: str = "mediapipe",
    output_dir: Optional[str] = None,
    save_csv: bool = True,
) -> pd.DataFrame:
    """
    Rebuild biomechanical features from raw video files, adding 7 new columns.

    Returns the full enhanced DataFrame (N_phases × 25+ features).
    """
    resolved_root = config.resolve_data_root(data_root)
    if output_dir is None:
        output_dir = config.BASE_RESULTS_ROOT

    all_rows: List[Dict] = []
    print(f"\nBuilding enhanced features — {resolved_root}")

    for participant_id, placement, trial_num, trial_dir in _iter_trials(
        resolved_root, config.PLACEMENTS
    ):
        phases_df = load_phase_labels(trial_dir)
        if phases_df.empty:
            continue

        vid_csv = os.path.join(trial_dir, f"{pose_estimator}_angles.csv")
        if not os.path.exists(vid_csv):
            continue

        video_df = pd.read_csv(vid_csv)
        times    = video_df["timestamp_seconds"].values
        angles   = video_df["trunk_angle_degrees"].values

        for _, phase_row in phases_df.iterrows():
            from .biomech_features import extract_phase_features
            base_feats = extract_phase_features(times, angles, phase_row)
            if not base_feats:
                continue
            new_feats = _compute_new_features(times, angles, phase_row)

            all_rows.append({
                "participant_id": participant_id,
                "placement":      placement,
                "trial_num":      trial_num,
                "pose_estimator": pose_estimator,
                "phase_id":       int(phase_row["phase_id"]),
                "phase_label":    str(phase_row["label"]),
                "phase_qc":       str(phase_row.get("qc_notes", "")),
                **base_feats,
                **new_feats,
            })

    df = pd.DataFrame(all_rows)
    print(f"  → {len(df)} phase-level rows, {len(ALL_FEATURE_COLS)} features")

    if save_csv and not df.empty:
        os.makedirs(output_dir, exist_ok=True)
        det_path = os.path.join(output_dir, "biomech_features_enhanced_detailed.csv")
        df.to_csv(det_path, index=False)
        print(f"Saved: {det_path}")

        # Summary by phase × placement
        avail_m = [c for c in ALL_FEATURE_COLS if c in df.columns]
        grp_cols = ["phase_label", "placement", "pose_estimator"]
        agg = df.groupby(grp_cols)[avail_m].agg(["mean", "std"]).reset_index()
        agg.columns = [f"{a}_{b}" if b else a for a, b in agg.columns]
        sum_path = os.path.join(output_dir, "biomech_features_enhanced_summary.csv")
        agg.to_csv(sum_path, index=False)
        print(f"Saved: {sum_path}")

    return df


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Compute enhanced 25-feature set")
    parser.add_argument("--data-root",  default=None)
    parser.add_argument("--estimator",  default="mediapipe", choices=["mediapipe", "yolo"])
    parser.add_argument("--output",     default=None)
    parser.add_argument("--no-save",    action="store_true")
    args = parser.parse_args()
    run_enhanced_features(
        data_root=args.data_root,
        pose_estimator=args.estimator,
        output_dir=args.output,
        save_csv=not args.no_save,
    )


if __name__ == "__main__":
    _cli()
