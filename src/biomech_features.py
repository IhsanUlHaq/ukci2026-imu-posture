"""
biomech_features.py — Biomechanical feature extraction per protocol phase.

Extracts kinematic features from the video trunk-angle signal within each
phase window defined by segment_phases.py.  Video (MediaPipe / YOLO) is
used as the ground-truth signal; IMU data is not needed here.

Features extracted per phase
-----------------------------
Amplitude
  peak_angle_deg        — maximum trunk flexion angle in the phase
  mean_angle_deg        — mean trunk flexion angle
  onset_angle_deg       — angle at phase onset
  offset_angle_deg      — angle at phase return

Timing
  duration_sec          — total phase duration (offset − onset)
  time_to_peak_sec      — onset → peak (flexion sub-phase duration)
  time_from_peak_sec    — peak → offset (extension sub-phase duration)
  symmetry_ratio        — time_to_peak / duration  (0.5 = perfectly symmetric)

Velocity (derived from smoothed angle signal)
  peak_angular_vel_deg_s   — maximum |dθ/dt| in the phase
  mean_angular_vel_deg_s   — mean |dθ/dt| in the phase
  flexion_velocity_deg_s   — average velocity onset→peak  (positive)
  extension_velocity_deg_s — average velocity peak→offset (positive)

Ergonomic exposure (WMSD risk thresholds)
  prop_above_30         — fraction of phase frames with θ > 30°
  prop_above_45         — fraction with θ > 45°
  prop_above_60         — fraction with θ > 60°
  time_above_30_sec     — total seconds θ > 30°
  time_above_60_sec     — total seconds θ > 60°
  angle_time_integral   — ∫θ dt over the phase (cumulative exposure, °·s)

Load-effect analysis (participant-level, trial-averaged)
---------------------------------------------------------
Pairs loaded and unloaded versions of each task type:
  squat_loaded vs squat_noload
  bend_loaded  vs bend_noload

Δ features: Δpeak_angle, Δduration, Δflexion_velocity, Δextension_velocity,
            Δprop_above_30, Δangle_time_integral

Outputs
-------
results/biomech_features_detailed.csv    — per-trial × phase
results/biomech_features_summary.csv     — mean ± SD by (phase × placement)
results/load_effect_summary.csv          — load-effect Δ by (task_type × placement)

CLI
---
python -m src.biomech_features [--data-root PATH] [--estimator mediapipe|yolo]
                                [--output DIR] [--no-save]
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from . import config
from .segment_phases import PHASE_LABELS, load_phase_labels

logger = logging.getLogger(__name__)

_PARTICIPANT_RE = re.compile(r"^Participant-\d+$", re.IGNORECASE)
_TRIAL_RE       = re.compile(r"^Trial-(\d+)$",    re.IGNORECASE)

# Ergonomic risk thresholds (degrees)
THRESHOLD_LOW    = 30.0
THRESHOLD_MED    = 45.0
THRESHOLD_HIGH   = 60.0

# Smoothing window for angular velocity (frames at ~30 Hz → 5-frame ≈ 0.17 s)
VELOCITY_SMOOTH_FRAMES = 5


# ══════════════════════════════════════════════════════════════════════════════
# Per-phase feature extraction
# ══════════════════════════════════════════════════════════════════════════════

def extract_phase_features(
    times: np.ndarray,
    angles: np.ndarray,
    phase_row: pd.Series,
) -> Dict:
    """
    Compute biomechanical features for one phase from the video angle signal.

    Parameters
    ----------
    times : np.ndarray
        Full-trial timestamp array (seconds, starting from 0).
    angles : np.ndarray
        Full-trial trunk flexion angles (degrees, same length as times).
    phase_row : pd.Series
        Single row from phase_labels.csv (onset_frame, peak_frame, etc.).

    Returns
    -------
    dict of feature_name → value.
    """
    onset_f  = int(phase_row["onset_frame"])
    peak_f   = int(phase_row["peak_frame"])
    offset_f = int(phase_row["offset_frame"])

    # Guard against out-of-bounds
    n = len(times)
    onset_f  = max(0, min(onset_f,  n - 1))
    peak_f   = max(0, min(peak_f,   n - 1))
    offset_f = max(0, min(offset_f, n - 1))

    seg_times  = times[onset_f : offset_f + 1]
    seg_angles = angles[onset_f : offset_f + 1]

    if len(seg_times) < 3:
        return {}

    # ── Angular velocity via central difference on smoothed signal ────────────
    smooth_w = min(VELOCITY_SMOOTH_FRAMES, len(seg_angles))
    smoothed = uniform_filter1d(seg_angles.astype(float), size=smooth_w, mode="nearest")
    dt_arr   = np.diff(seg_times)
    dt_arr   = np.where(dt_arr > 0, dt_arr, np.median(dt_arr[dt_arr > 0]) if np.any(dt_arr > 0) else 1/30)
    ang_vel  = np.abs(np.diff(smoothed) / dt_arr)

    # ── Sub-phase slices ──────────────────────────────────────────────────────
    # Flexion sub-phase: onset → peak
    flex_idx  = peak_f  - onset_f
    # Extension sub-phase: peak → offset
    ext_start = peak_f  - onset_f
    ext_end   = offset_f - onset_f

    t_onset  = times[onset_f]
    t_peak   = times[peak_f]
    t_offset = times[offset_f]

    time_to_peak   = float(t_peak   - t_onset)
    time_from_peak = float(t_offset - t_peak)
    duration       = float(t_offset - t_onset)

    onset_angle  = float(seg_angles[0])
    peak_angle   = float(seg_angles[flex_idx])
    offset_angle = float(seg_angles[-1])

    flexion_vel   = (peak_angle - onset_angle)  / time_to_peak   if time_to_peak   > 0 else np.nan
    extension_vel = (peak_angle - offset_angle) / time_from_peak if time_from_peak > 0 else np.nan

    # ── Ergonomic exposure ────────────────────────────────────────────────────
    frame_dt = np.median(dt_arr)
    above_30   = seg_angles > THRESHOLD_LOW
    above_45   = seg_angles > THRESHOLD_MED
    above_60   = seg_angles > THRESHOLD_HIGH
    prop_30    = float(np.mean(above_30))
    prop_45    = float(np.mean(above_45))
    prop_60    = float(np.mean(above_60))
    t_above_30 = float(np.sum(above_30) * frame_dt)
    t_above_60 = float(np.sum(above_60) * frame_dt)

    # Angle-time integral (trapezoid)
    integral   = float(np.trapezoid(seg_angles, seg_times)) if len(seg_times) > 1 else np.nan

    return {
        # Amplitude
        "peak_angle_deg":          float(np.max(seg_angles)),
        "mean_angle_deg":          float(np.mean(seg_angles)),
        "onset_angle_deg":         onset_angle,
        "offset_angle_deg":        offset_angle,
        # Timing
        "duration_sec":            duration,
        "time_to_peak_sec":        time_to_peak,
        "time_from_peak_sec":      time_from_peak,
        "symmetry_ratio":          float(time_to_peak / duration) if duration > 0 else np.nan,
        # Velocity
        "peak_angular_vel_deg_s":  float(np.max(ang_vel)) if len(ang_vel) > 0 else np.nan,
        "mean_angular_vel_deg_s":  float(np.mean(ang_vel)) if len(ang_vel) > 0 else np.nan,
        "flexion_velocity_deg_s":  float(flexion_vel),
        "extension_velocity_deg_s": float(extension_vel),
        # Ergonomic exposure
        "prop_above_30":           prop_30,
        "prop_above_45":           prop_45,
        "prop_above_60":           prop_60,
        "time_above_30_sec":       t_above_30,
        "time_above_60_sec":       t_above_60,
        "angle_time_integral":     integral,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Per-trial runner
# ══════════════════════════════════════════════════════════════════════════════

def run_trial_biomech_features(
    trial_dir: str,
    participant_id: str,
    placement: str,
    trial_num: int,
    pose_estimator: str = "mediapipe",
) -> List[Dict]:
    """
    Extract biomechanical features for all phases in one trial.

    Returns a list of feature dicts (one per phase).
    """
    phases_df = load_phase_labels(trial_dir)
    if phases_df.empty:
        return []

    vid_csv = os.path.join(trial_dir, f"{pose_estimator}_angles.csv")
    if not os.path.exists(vid_csv):
        return []

    video_df = pd.read_csv(vid_csv)
    times    = video_df["timestamp_seconds"].values
    angles   = video_df["trunk_angle_degrees"].values

    rows: List[Dict] = []

    for _, phase_row in phases_df.iterrows():
        feats = extract_phase_features(times, angles, phase_row)
        if not feats:
            continue

        rows.append({
            "participant_id": participant_id,
            "placement":      placement,
            "trial_num":      trial_num,
            "pose_estimator": pose_estimator,
            "phase_id":       int(phase_row["phase_id"]),
            "phase_label":    str(phase_row["label"]),
            "phase_qc":       str(phase_row.get("qc_notes", "")),
            **feats,
        })

    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Batch runner
# ══════════════════════════════════════════════════════════════════════════════

def run_batch_biomech_features(
    data_root: Optional[str] = None,
    placements: Optional[List[str]] = None,
    pose_estimator: str = "mediapipe",
    output_dir: Optional[str] = None,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract biomechanical features across all participants and placements.

    Returns
    -------
    (detailed_df, summary_df, load_effect_df)
    """
    resolved_root = config.resolve_data_root(data_root)
    if placements is None:
        placements = config.PLACEMENTS
    if output_dir is None:
        output_dir = config.BASE_RESULTS_ROOT

    all_rows: List[Dict] = []

    print(f"\nExtracting biomechanical features — {resolved_root}")
    print(f"  Placements : {placements}")
    print(f"  Estimator  : {pose_estimator}\n")

    for participant_id, placement, trial_num, trial_dir in _iter_trials(resolved_root, placements):
        rows = run_trial_biomech_features(
            trial_dir=trial_dir,
            participant_id=participant_id,
            placement=placement,
            trial_num=trial_num,
            pose_estimator=pose_estimator,
        )
        all_rows.extend(rows)

    print(f"Extracted {len(all_rows)} phase-level feature rows from "
          f"{len(all_rows) // max(len(PHASE_LABELS), 1)} trial-phase sets")

    if not all_rows:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(all_rows)
    summary_df     = summarise_biomech_features(df)
    load_effect_df = compute_load_effects(df)

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)

        det_path = os.path.join(output_dir, "biomech_features_detailed.csv")
        df.to_csv(det_path, index=False)
        print(f"\nSaved: {det_path}")

        if not summary_df.empty:
            sum_path = os.path.join(output_dir, "biomech_features_summary.csv")
            summary_df.to_csv(sum_path, index=False)
            print(f"Saved: {sum_path}")

        if not load_effect_df.empty:
            le_path = os.path.join(output_dir, "load_effect_summary.csv")
            load_effect_df.to_csv(le_path, index=False)
            print(f"Saved: {le_path}")

        _print_summary(summary_df, load_effect_df)

    return df, summary_df, load_effect_df


# ══════════════════════════════════════════════════════════════════════════════
# Aggregation
# ══════════════════════════════════════════════════════════════════════════════

_FEATURE_COLS = [
    "peak_angle_deg", "mean_angle_deg", "duration_sec",
    "time_to_peak_sec", "time_from_peak_sec", "symmetry_ratio",
    "peak_angular_vel_deg_s", "mean_angular_vel_deg_s",
    "flexion_velocity_deg_s", "extension_velocity_deg_s",
    "prop_above_30", "prop_above_45", "prop_above_60",
    "time_above_30_sec", "time_above_60_sec", "angle_time_integral",
]


def summarise_biomech_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ± SD by (phase_label × placement × pose_estimator)."""
    if df.empty:
        return pd.DataFrame()

    group_cols = ["phase_label", "placement", "pose_estimator"]
    avail_g    = [c for c in group_cols if c in df.columns]
    avail_m    = [c for c in _FEATURE_COLS if c in df.columns]

    agg = df.groupby(avail_g)[avail_m].agg(["mean", "std"]).reset_index()
    agg.columns = [f"{a}_{b}" if b else a for a, b in agg.columns]

    phase_order = {lbl: i for i, lbl in enumerate(PHASE_LABELS)}
    agg["_ord"] = agg["phase_label"].map(phase_order).fillna(99).astype(int)
    return (agg.sort_values(["_ord", "placement"])
               .drop(columns=["_ord"])
               .reset_index(drop=True))


def compute_load_effects(df: pd.DataFrame) -> pd.DataFrame:
    """
    Quantify the effect of load by comparing loaded vs unloaded matched phases.

    Pairs:  squat_loaded vs squat_noload
            bend_loaded  vs bend_noload

    For each participant × placement, compute Δ (loaded − unloaded) for each
    feature (averaged over trials first).
    """
    if df.empty:
        return pd.DataFrame()

    # Average over trials per (participant × placement × phase_label)
    group_cols = ["participant_id", "placement", "pose_estimator", "phase_label"]
    avail_g    = [c for c in group_cols if c in df.columns]
    avail_m    = [c for c in _FEATURE_COLS if c in df.columns]

    mean_df = df.groupby(avail_g)[avail_m].mean().reset_index()

    pairs = [("squat_loaded", "squat_noload"), ("bend_loaded", "bend_noload")]
    rows: List[Dict] = []

    for loaded_lbl, noload_lbl in pairs:
        task_type = loaded_lbl.split("_")[0]   # "squat" or "bend"

        loaded_df  = mean_df[mean_df["phase_label"] == loaded_lbl].set_index(
            ["participant_id", "placement", "pose_estimator"])
        noload_df  = mean_df[mean_df["phase_label"] == noload_lbl].set_index(
            ["participant_id", "placement", "pose_estimator"])

        common_idx = loaded_df.index.intersection(noload_df.index)
        if common_idx.empty:
            continue

        delta = loaded_df.loc[common_idx, avail_m] - noload_df.loc[common_idx, avail_m]
        delta = delta.reset_index()
        delta["task_type"] = task_type
        rows.append(delta)

    if not rows:
        return pd.DataFrame()

    load_df = pd.concat(rows, ignore_index=True)

    # Summarise Δ by (task_type × placement)
    summary_cols = [c for c in avail_m if c in load_df.columns]
    group_cols2  = ["task_type", "placement", "pose_estimator"]
    avail_g2     = [c for c in group_cols2 if c in load_df.columns]

    le_summary = load_df.groupby(avail_g2)[summary_cols].agg(["mean", "std"]).reset_index()
    le_summary.columns = [f"{a}_{b}" if b else a for a, b in le_summary.columns]

    return le_summary.sort_values(avail_g2).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Console output
# ══════════════════════════════════════════════════════════════════════════════

def _print_summary(summary_df: pd.DataFrame, load_effect_df: pd.DataFrame) -> None:
    """Print readable tables for the key biomechanical findings."""
    # ── Kinematic summary ──────────────────────────────────────────────────────
    print("\n── Biomechanical Features by Phase × Placement ───────────────────────")
    print(f"{'Phase':<18} {'Placement':<10} {'Peak(°)':>10} {'Dur(s)':>8} "
          f"{'TtP(s)':>8} {'PkVel(°/s)':>12} {'>30%':>7} {'>60%':>7}")
    print("─" * 90)

    if not summary_df.empty:
        for _, row in summary_df.iterrows():
            def _f(col, fmt=".1f"):
                v = row.get(f"{col}_mean", float("nan"))
                return f"{v:{fmt}}" if not np.isnan(v) else "N/A"
            print(
                f"{row['phase_label']:<18} {row['placement']:<10} "
                f"{_f('peak_angle_deg'):>10} {_f('duration_sec'):>8} "
                f"{_f('time_to_peak_sec'):>8} {_f('peak_angular_vel_deg_s'):>12} "
                f"{float(row.get('prop_above_30_mean', float('nan')))*100:>6.1f}% "
                f"{float(row.get('prop_above_60_mean', float('nan')))*100:>6.1f}%"
            )

    # ── Load effect summary ────────────────────────────────────────────────────
    if not load_effect_df.empty:
        print("\n── Load Effect (loaded − unloaded) ───────────────────────────────────")
        print(f"{'Task type':<12} {'Placement':<10} {'ΔPeak(°)':>10} {'ΔDur(s)':>9} "
              f"{'ΔFlexVel':>10} {'>Δ30%':>9}")
        print("─" * 65)
        for _, row in load_effect_df.iterrows():
            def _g(col, fmt="+.1f"):
                v = row.get(f"{col}_mean", float("nan"))
                return f"{v:{fmt}}" if not np.isnan(v) else "N/A"
            dp30 = row.get("prop_above_30_mean", float("nan"))
            dp30_str = f"{dp30*100:+.1f}%" if not np.isnan(dp30) else "N/A"
            print(
                f"{row['task_type']:<12} {row['placement']:<10} "
                f"{_g('peak_angle_deg'):>10} {_g('duration_sec'):>9} "
                f"{_g('flexion_velocity_deg_s'):>10} {dp30_str:>9}"
            )


# ══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════════

def _iter_trials(data_root: str, placements: List[str]):
    for p_dir in sorted(os.listdir(data_root)):
        if not _PARTICIPANT_RE.match(p_dir):
            continue
        p_path = os.path.join(data_root, p_dir)
        for placement in placements:
            pl_path = os.path.join(p_path, placement)
            if not os.path.isdir(pl_path):
                continue
            for t_dir in sorted(os.listdir(pl_path)):
                m = _TRIAL_RE.match(t_dir)
                if not m:
                    continue
                yield p_dir, placement, int(m.group(1)), os.path.join(pl_path, t_dir)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Biomechanical feature extraction per protocol phase"
    )
    parser.add_argument("--data-root",  default=None)
    parser.add_argument("--estimator",  default="mediapipe",
                        choices=["mediapipe", "yolo"])
    parser.add_argument("--output",     default=None)
    parser.add_argument("--no-save",    action="store_true")
    args = parser.parse_args()

    run_batch_biomech_features(
        data_root=args.data_root,
        pose_estimator=args.estimator,
        output_dir=args.output,
        save_csv=not args.no_save,
    )


if __name__ == "__main__":
    _cli()
