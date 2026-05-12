"""
phase_metrics.py — Per-phase IMU vs video agreement metrics.

Re-uses the full-trial alignment (sync + variance scaling) but restricts
metric computation to each of the 4 protocol phases identified by
segment_phases.py:

  squat_noload  — safe knee-bend squat, no load
  bend_noload   — unsafe forward stoop, no load
  squat_loaded  — safe squat lifting Weight-1 (10 kg)
  bend_loaded   — unsafe stoop lifting Weight-2 (10 kg, from floor)

Pipeline per trial
------------------
1. Load phase_labels.csv (onset/offset times from segment_phases.py).
2. Load video angle CSV and IMU data_0.txt.
3. Parse IMU → split sensors → compute 7 angle methods.
4. Per-method cross-correlation sync against the full video signal.
5. Full-trial alignment (align_signals) → common time grid + scale factor.
6. For each phase window, slice aligned_df to [onset_sec, offset_sec] and
   compute RMSE / MAE / Pearson r / Bland-Altman stats.

Outputs
-------
results/phase_metrics_detailed.csv
    One row per (participant × placement × trial × method × phase).
results/phase_metrics_summary.csv
    Mean ± SD grouped by (phase_label × placement × method × pose_estimator).

CLI
---
python -m src.phase_metrics [--data-root PATH] [--estimator mediapipe|yolo]
                             [--output DIR] [--no-save]
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from . import config
from .alignment import align_signals, per_method_xcorr
from .imu_angles import compute_all_methods
from .imu_parser import add_elapsed_time, parse_imu_file, split_sensors
from .metrics import compute_agreement_metrics
from .segment_phases import PHASE_LABELS, load_phase_labels

logger = logging.getLogger(__name__)

_PARTICIPANT_RE = re.compile(r"^Participant-\d+$", re.IGNORECASE)
_TRIAL_RE       = re.compile(r"^Trial-(\d+)$",    re.IGNORECASE)


# ══════════════════════════════════════════════════════════════════════════════
# Per-trial worker
# ══════════════════════════════════════════════════════════════════════════════

def run_trial_phase_metrics(
    trial_dir: str,
    participant_id: str,
    placement: str,
    trial_num: int,
    pose_estimator: str = "mediapipe",
) -> List[Dict]:
    """
    Compute per-phase agreement metrics for one trial.

    Returns a list of metric dicts (one per method × phase).
    Returns an empty list if the trial cannot be processed.
    """
    # ── Phase labels ──────────────────────────────────────────────────────────
    phases_df = load_phase_labels(trial_dir)
    if phases_df.empty:
        logger.warning("No phase labels found: %s", trial_dir)
        return []

    # ── Video signal ──────────────────────────────────────────────────────────
    vid_csv = os.path.join(trial_dir, f"{pose_estimator}_angles.csv")
    if not os.path.exists(vid_csv):
        logger.warning("Missing video CSV: %s", vid_csv)
        return []

    video_df     = pd.read_csv(vid_csv)
    video_time   = video_df["timestamp_seconds"].values
    video_signal = video_df["trunk_angle_degrees"].values

    # ── IMU data ──────────────────────────────────────────────────────────────
    imu_file = os.path.join(trial_dir, "data_0.txt")
    if not os.path.exists(imu_file):
        logger.warning("Missing IMU file: %s", imu_file)
        return []

    try:
        raw_df      = parse_imu_file(imu_file)
        t_df, p_df  = split_sensors(raw_df)
        t_df        = add_elapsed_time(t_df)
        p_df        = add_elapsed_time(p_df)
        imu_angles  = compute_all_methods(t_df, p_df)
    except Exception as exc:
        logger.warning("IMU parse failed (%s): %s", trial_dir, exc)
        return []

    if imu_angles is None or imu_angles.empty:
        return []

    imu_time = imu_angles["elapsed_sec"].values

    rows: List[Dict] = []

    for method_name in config.METHOD_NAMES:
        if method_name not in imu_angles.columns:
            continue
        imu_signal = imu_angles[method_name].values
        if np.all(np.isnan(imu_signal)):
            continue

        # Per-method xcorr — each method has its own optimal sync offset
        method_offset, _, method_corr = per_method_xcorr(
            imu_time=imu_time,
            imu_signal=imu_signal,
            video_time=video_time,
            video_signal=video_signal,
        )

        # Full-trial alignment with normal and inverted signal; keep the one
        # with the higher Pearson r (same strategy as align_trial_all_methods)
        best_aln: Optional[Dict] = None
        best_r   = -999.0
        best_inv = False

        for try_inv in (False, True):
            aln = align_signals(
                imu_time=imu_time,
                imu_signal=imu_signal,
                video_time=video_time,
                video_signal=video_signal,
                time_offset=method_offset,
                inverted=try_inv,
                apply_scaling=True,
            )
            if not aln.get("success", False):
                continue
            adf = aln["aligned_df"]
            try:
                r, _ = pearsonr(adf["imu_angle_scaled"].values, adf["video_angle"].values)
            except Exception:
                r = 0.0
            if r > best_r:
                best_r   = r
                best_aln = aln
                best_inv = try_inv

        if best_aln is None:
            continue

        adf     = best_aln["aligned_df"]
        t_start = best_aln["t_start"]

        # ── Slice each phase from the aligned signal ──────────────────────────
        for _, phase_row in phases_df.iterrows():
            onset_sec  = float(phase_row["onset_sec"])
            offset_sec = float(phase_row["offset_sec"])
            label      = str(phase_row["label"])
            phase_id   = int(phase_row["phase_id"])
            qc_notes   = str(phase_row.get("qc_notes", ""))

            # aligned_df["time_seconds"] starts at 0, which corresponds to
            # t_start seconds into the original video timeline.
            onset_aligned  = onset_sec  - t_start
            offset_aligned = offset_sec - t_start

            mask      = (adf["time_seconds"] >= onset_aligned) & \
                        (adf["time_seconds"] <= offset_aligned)
            phase_adf = adf[mask]

            if len(phase_adf) < 5:
                continue

            m = compute_agreement_metrics(
                phase_adf["imu_angle_scaled"].values,
                phase_adf["video_angle"].values,
                scaled=True,
            )

            rows.append({
                "participant_id":  participant_id,
                "placement":       placement,
                "trial_num":       trial_num,
                "method":          method_name,
                "method_label":    config.METHOD_LABELS.get(method_name, method_name),
                "pose_estimator":  pose_estimator,
                "phase_id":        phase_id,
                "phase_label":     label,
                "phase_qc":        qc_notes,
                "time_offset":     float(method_offset),
                "inverted":        bool(best_inv),
                "xcorr_r":         float(method_corr),
                "scale_factor":    float(best_aln.get("scale_factor", 1.0)),
                "peak_angle_deg":  float(phase_row["peak_angle_deg"]),
                "duration_sec":    float(phase_row["duration_sec"]),
                "n_samples":       int(m["n_samples"]),
                "rmse":            m["rmse"],
                "mae":             m["mae"],
                "correlation":     m["correlation"],
                "p_value":         m["p_value"],
                "bias":            m["bias"],
                "loa_lower":       m["loa_lower"],
                "loa_upper":       m["loa_upper"],
            })

    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Batch runner
# ══════════════════════════════════════════════════════════════════════════════

def run_batch_phase_metrics(
    data_root: Optional[str] = None,
    placements: Optional[List[str]] = None,
    pose_estimator: str = "mediapipe",
    output_dir: Optional[str] = None,
    save_csv: bool = True,
) -> pd.DataFrame:
    """
    Run per-phase metrics across all participants and placements.

    Returns
    -------
    pd.DataFrame
        Detailed results (one row per participant × placement × trial × method × phase).
    """
    resolved_root = config.resolve_data_root(data_root)
    if placements is None:
        placements = config.PLACEMENTS
    if output_dir is None:
        output_dir = config.BASE_RESULTS_ROOT

    all_rows: List[Dict] = []
    trial_count = 0
    fail_count  = 0

    print(f"\nRunning per-phase metrics — {resolved_root}")
    print(f"  Placements : {placements}")
    print(f"  Estimator  : {pose_estimator}\n")

    for participant_id, placement, trial_num, trial_dir in _iter_trials(resolved_root, placements):
        trial_count += 1
        label = f"{participant_id}/{placement}/Trial-{trial_num}"

        rows = run_trial_phase_metrics(
            trial_dir=trial_dir,
            participant_id=participant_id,
            placement=placement,
            trial_num=trial_num,
            pose_estimator=pose_estimator,
        )

        if rows:
            all_rows.extend(rows)
            print(f"  [OK]  {label:40s}  {len(rows)} rows")
        else:
            fail_count += 1
            print(f"  [SKIP] {label}")

    print(f"\nFinished: {trial_count} trials, {fail_count} skipped, {len(all_rows)} metric rows")

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)
        detailed_path = os.path.join(output_dir, "phase_metrics_detailed.csv")
        df.to_csv(detailed_path, index=False)
        print(f"\nSaved: {detailed_path}")

        summary_df = summarise_phase_metrics(df)
        if not summary_df.empty:
            summary_path = os.path.join(output_dir, "phase_metrics_summary.csv")
            summary_df.to_csv(summary_path, index=False)
            print(f"Saved: {summary_path}")
            _print_summary_table(summary_df)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# Aggregation helpers
# ══════════════════════════════════════════════════════════════════════════════

def summarise_phase_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mean ± SD grouped by (phase_label × placement × method × pose_estimator).

    Rows are sorted by phase protocol order, then placement, then RMSE.
    """
    if df.empty:
        return pd.DataFrame()

    group_cols  = ["phase_label", "placement", "method", "method_label", "pose_estimator"]
    metric_cols = ["rmse", "mae", "correlation", "bias", "n_samples"]

    avail_g = [c for c in group_cols  if c in df.columns]
    avail_m = [c for c in metric_cols if c in df.columns]

    agg = df.groupby(avail_g)[avail_m].agg(["mean", "std"]).reset_index()
    agg.columns = [f"{a}_{b}" if b else a for a, b in agg.columns]

    phase_order = {lbl: i for i, lbl in enumerate(PHASE_LABELS)}
    agg["_ord"] = agg["phase_label"].map(phase_order).fillna(99).astype(int)
    agg = (
        agg.sort_values(["_ord", "placement", "rmse_mean"])
           .drop(columns=["_ord"])
           .reset_index(drop=True)
    )
    return agg


def pivot_phase_rmse(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot table: phase × placement (averaged over methods and trials).

    Useful for a quick top-level comparison.
    """
    if df.empty:
        return pd.DataFrame()
    summary = df.groupby(["phase_label", "placement"])["rmse"].mean().reset_index()
    pivot = summary.pivot(index="phase_label", columns="placement", values="rmse")
    phase_order = [l for l in PHASE_LABELS if l in pivot.index]
    return pivot.reindex(phase_order)


def pivot_best_method_per_phase(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (phase_label × placement), return the method with lowest mean RMSE.
    """
    if df.empty:
        return pd.DataFrame()
    mean_rmse = (
        df.groupby(["phase_label", "placement", "method", "method_label"])["rmse"]
          .mean()
          .reset_index()
    )
    idx = mean_rmse.groupby(["phase_label", "placement"])["rmse"].idxmin()
    return mean_rmse.loc[idx].sort_values(["phase_label", "placement"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════════

def _iter_trials(data_root: str, placements: List[str]):
    """Yield (participant_id, placement, trial_num, trial_dir) for all valid trials."""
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


def _print_summary_table(summary_df: pd.DataFrame) -> None:
    """Print a condensed summary grouped by phase."""
    print("\n── Phase Metrics Summary (mean RMSE ± SD) ────────────────────────────")
    print(f"{'Phase':<18} {'Placement':<10} {'Method':<35} {'RMSE (°)':>12} {'r':>6}")
    print("─" * 85)
    for _, row in summary_df.iterrows():
        rmse_val = row.get("rmse_mean", float("nan"))
        rmse_std = row.get("rmse_std",  float("nan"))
        r_val    = row.get("correlation_mean", float("nan"))
        rmse_str = f"{rmse_val:.2f}±{rmse_std:.2f}" if not np.isnan(rmse_std) else f"{rmse_val:.2f}"
        r_str    = f"{r_val:.3f}" if not np.isnan(r_val) else "N/A"
        print(
            f"{row['phase_label']:<18} {row['placement']:<10} "
            f"{row['method']:<35} {rmse_str:>12} {r_str:>6}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Per-phase IMU vs video agreement metrics"
    )
    parser.add_argument("--data-root",  default=None,
                        help="Root data directory (default: config.DATA_ROOT)")
    parser.add_argument("--estimator",  default="mediapipe",
                        choices=["mediapipe", "yolo"],
                        help="Pose estimator to use as video reference")
    parser.add_argument("--output",     default=None,
                        help="Output directory for CSV files (default: results/)")
    parser.add_argument("--no-save",    action="store_true",
                        help="Skip saving CSV outputs")
    args = parser.parse_args()

    run_batch_phase_metrics(
        data_root=args.data_root,
        pose_estimator=args.estimator,
        output_dir=args.output,
        save_csv=not args.no_save,
    )


if __name__ == "__main__":
    _cli()
