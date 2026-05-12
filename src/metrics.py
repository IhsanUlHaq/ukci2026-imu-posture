"""
metrics.py — Compute agreement metrics between IMU and video trunk angles.

Metrics computed:
  - RMSE (Root Mean Square Error)
  - MAE (Mean Absolute Error)
  - Pearson correlation coefficient (r) and p-value
  - Maximum absolute error
  - Mean difference (bias) — for Bland-Altman
  - Limits of agreement (±1.96 SD) — for Bland-Altman
  - Range ratio (IMU range / video range)
"""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from typing import Dict, List, Optional
from . import config


def compute_agreement_metrics(
    imu_signal: np.ndarray,
    video_signal: np.ndarray,
    scaled: bool = True,
) -> Dict:
    """
    Compute all agreement metrics between two angle signals.

    Parameters
    ----------
    imu_signal : np.ndarray
        IMU-derived angle values (degrees).
    video_signal : np.ndarray
        Video-derived angle values (degrees).
    scaled : bool
        Whether the IMU signal has been variance-scaled.

    Returns
    -------
    dict
        All metric values.
    """
    # Remove any NaN pairs
    valid = ~np.isnan(imu_signal) & ~np.isnan(video_signal)
    imu = imu_signal[valid]
    vid = video_signal[valid]

    if len(imu) < 3:
        return {
            "rmse": np.nan, "mae": np.nan, "correlation": np.nan,
            "p_value": np.nan, "max_error": np.nan, "bias": np.nan,
            "loa_lower": np.nan, "loa_upper": np.nan,
            "imu_range": np.nan, "video_range": np.nan,
            "range_ratio": np.nan, "n_samples": len(imu),
            "scaled": scaled,
        }

    # Differences
    diff = imu - vid

    # RMSE
    rmse = np.sqrt(np.mean(diff**2))

    # MAE
    mae = np.mean(np.abs(diff))

    # Pearson correlation
    try:
        r, p_val = pearsonr(imu, vid)
    except Exception:
        r, p_val = np.nan, np.nan

    # Maximum absolute error
    max_error = np.max(np.abs(diff))

    # Bland-Altman statistics
    bias = np.mean(diff)
    diff_std = np.std(diff, ddof=1)
    loa_lower = bias - 1.96 * diff_std
    loa_upper = bias + 1.96 * diff_std

    # Signal ranges
    imu_range = np.ptp(imu)
    vid_range = np.ptp(vid)
    range_ratio = imu_range / vid_range if vid_range > 0 else np.nan

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "correlation": float(r),
        "p_value": float(p_val),
        "max_error": float(max_error),
        "bias": float(bias),
        "loa_lower": float(loa_lower),
        "loa_upper": float(loa_upper),
        "imu_range": float(imu_range),
        "video_range": float(vid_range),
        "range_ratio": float(range_ratio),
        "n_samples": int(len(imu)),
        "scaled": scaled,
    }


def compute_trial_metrics(
    aligned_results: Dict[str, Dict],
    trial_label: str,
    pose_estimator: str,
    sync_method: str,
    sync_result: Dict,
) -> List[Dict]:
    """
    Compute metrics for all IMU methods in one trial.

    Parameters
    ----------
    aligned_results : dict
        Mapping method_name → alignment result dict.
    trial_label : str
        Trial label (e.g. "T1-Trial1").
    pose_estimator : str
        Pose estimator name ("mediapipe" or "yolo").
    sync_method : str
        Synchronization method ("xcorr" or "jump").
    sync_result : dict
        Synchronization result dict.

    Returns
    -------
    list of dict
        One row per method with all metrics + metadata.
    """
    rows = []

    placement = trial_label.split("-")[0]  # e.g. "T1"
    trial_num = trial_label.split("Trial")[1] if "Trial" in trial_label else "?"

    for method_name, alignment in aligned_results.items():
        if not alignment.get("success", False):
            continue

        adf = alignment["aligned_df"]

        # Compute metrics for both raw and scaled
        metrics_scaled = compute_agreement_metrics(
            adf["imu_angle_scaled"].values,
            adf["video_angle"].values,
            scaled=True,
        )
        metrics_raw = compute_agreement_metrics(
            adf["imu_angle_raw"].values,
            adf["video_angle"].values,
            scaled=False,
        )

        row = {
            "trial": trial_label,
            "placement": placement,
            "trial_num": trial_num,
            "method": method_name,
            "method_label": config.METHOD_LABELS.get(method_name, method_name),
            "pose_estimator": pose_estimator,
            "sync_method": sync_method,
            "time_offset": alignment.get("per_method_offset", sync_result.get("time_offset", np.nan)),
            "inverted": alignment.get("inverted", False),
            "per_method_xcorr": alignment.get("per_method_xcorr", np.nan),
            "scale_factor": alignment.get("scale_factor", 1.0),
            "overlap_duration": alignment.get("overlap_duration", 0),
            # Scaled metrics (primary)
            "rmse": metrics_scaled["rmse"],
            "mae": metrics_scaled["mae"],
            "correlation": metrics_scaled["correlation"],
            "p_value": metrics_scaled["p_value"],
            "max_error": metrics_scaled["max_error"],
            "bias": metrics_scaled["bias"],
            "loa_lower": metrics_scaled["loa_lower"],
            "loa_upper": metrics_scaled["loa_upper"],
            # Raw metrics
            "rmse_raw": metrics_raw["rmse"],
            "mae_raw": metrics_raw["mae"],
            "correlation_raw": metrics_raw["correlation"],
            # Range info
            "imu_range": metrics_scaled["imu_range"],
            "video_range": metrics_scaled["video_range"],
            "range_ratio": metrics_raw["range_ratio"],
            "n_samples": metrics_scaled["n_samples"],
        }

        rows.append(row)

    return rows


def aggregate_by_placement(detailed_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average metrics across trials for each placement × method combination.

    Parameters
    ----------
    detailed_df : pd.DataFrame
        Detailed results with one row per trial × method.

    Returns
    -------
    pd.DataFrame
        Averaged metrics grouped by placement and method.
    """
    group_cols = ["placement", "method", "method_label",
                  "pose_estimator", "sync_method",
                  "interp_method", "scaling_mode", "alignment_mode"]
    metric_cols = ["rmse", "mae", "correlation", "max_error",
                   "scale_factor", "rmse_raw", "correlation_raw",
                   "bias", "loa_lower", "loa_upper",
                   "imu_range", "video_range", "range_ratio"]

    if detailed_df.empty:
        return pd.DataFrame()

    # Filter to valid columns that exist
    available_groups = [c for c in group_cols if c in detailed_df.columns]
    available_metrics = [c for c in metric_cols if c in detailed_df.columns]

    grouped = detailed_df.groupby(available_groups)[available_metrics]
    summary = grouped.agg(["mean", "std"]).reset_index()

    # Flatten column names
    summary.columns = [
        f"{a}_{b}" if b else a
        for a, b in summary.columns
    ]

    return summary


def build_bland_altman_table(
    aligned_df: pd.DataFrame,
    trial_label: str,
    method_name: str,
) -> pd.DataFrame:
    """
    Build point-level Bland–Altman table from aligned data.
    
    Parameters
    ----------
    aligned_df : pd.DataFrame
        Aligned data from alignment.align_signals().
        Expected columns: time_seconds, imu_angle_raw, imu_angle_scaled, video_angle
    trial_label : str
        Trial name (e.g., "T1-Trial1")
    method_name : str
        IMU method name (e.g., "quaternion_relative")
    
    Returns
    -------
    pd.DataFrame
        Columns: ba_point_id, trial_label, method_name, time_seconds,
                 imu_angle_raw, imu_angle_scaled, video_angle,
                 x_mean, x_imu, x_video, diff, abs_diff,
                 bias, sd, loa_upper, loa_lower
    """
    ba_df = pd.DataFrame({
        'ba_point_id': np.arange(len(aligned_df), dtype=int),
        'trial_label': trial_label,
        'method_name': method_name,
        'time_seconds': aligned_df['time_seconds'].values,
        'imu_angle_raw': aligned_df['imu_angle_raw'].values,
        'imu_angle_scaled': aligned_df['imu_angle_scaled'].values,
        'video_angle': aligned_df['video_angle'].values,
    })
    
    ba_df['x_mean'] = (ba_df['imu_angle_scaled'] + ba_df['video_angle']) / 2.0
    ba_df['x_imu'] = ba_df['imu_angle_scaled']
    ba_df['x_video'] = ba_df['video_angle']
    ba_df['diff'] = ba_df['imu_angle_scaled'] - ba_df['video_angle']
    ba_df['abs_diff'] = ba_df['diff'].abs()
    
    bias = float(ba_df['diff'].mean())
    sd = float(ba_df['diff'].std(ddof=1)) if len(ba_df) > 1 else 0.0
    loa_upper = bias + 1.96 * sd
    loa_lower = bias - 1.96 * sd
    
    ba_df['bias'] = bias
    ba_df['sd'] = sd
    ba_df['loa_upper'] = loa_upper
    ba_df['loa_lower'] = loa_lower
    
    return ba_df


def select_bland_altman_outliers(
    ba_df: pd.DataFrame,
    top_n_high_error: int = 15,
    top_n_near_loa: int = 15,
    loa_band_tolerance: float = 0.5,
) -> pd.DataFrame:
    """
    Select notable BA points for mapping and interpretation.
    
    Strategy:
    1. Top N points by absolute difference (highest errors).
    2. Top N points closest to LoA boundaries (±boundary band).
    3. Remove duplicates.
    
    Parameters
    ----------
    ba_df : pd.DataFrame
        Full BA table from build_bland_altman_table().
    top_n_high_error : int
        Number of highest-error points to select.
    top_n_near_loa : int
        Number of points near LoA to select.
    loa_band_tolerance : float
        Distance tolerance from LoA boundary (degrees).
    
    Returns
    -------
    pd.DataFrame
        Subset of ba_df with selection_reason and distance_to_loa columns.
    """
    if len(ba_df) == 0:
        return ba_df.copy()
    
    # High-error points
    high_error_pts = ba_df.nlargest(top_n_high_error, 'abs_diff').copy()
    high_error_pts['selection_reason'] = 'high_absolute_error'
    high_error_pts['distance_to_loa'] = np.nan
    
    # Near-LoA points
    ba_df_tmp = ba_df.copy()
    ba_df_tmp['distance_to_loa'] = np.minimum(
        np.abs(ba_df_tmp['diff'] - ba_df_tmp['loa_upper']),
        np.abs(ba_df_tmp['diff'] - ba_df_tmp['loa_lower'])
    )
    near_loa_pts = ba_df_tmp[ba_df_tmp['distance_to_loa'] <= loa_band_tolerance].copy()
    if len(near_loa_pts) > top_n_near_loa:
        near_loa_pts = near_loa_pts.nsmallest(top_n_near_loa, 'distance_to_loa')
    near_loa_pts['selection_reason'] = 'near_limits_of_agreement'
    
    # Combine and deduplicate
    selected = pd.concat([high_error_pts, near_loa_pts], axis=0)
    selected = selected.drop_duplicates(subset=['ba_point_id'])
    selected = selected.sort_values('abs_diff', ascending=False).reset_index(drop=True)
    
    return selected


def aggregate_by_method(detailed_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average metrics across placements for each method.

    Parameters
    ----------
    detailed_df : pd.DataFrame
        Detailed results.

    Returns
    -------
    pd.DataFrame
        Averaged metrics grouped by method.
    """
    group_cols = ["method", "method_label", "pose_estimator", "sync_method",
                  "interp_method", "scaling_mode", "alignment_mode"]
    metric_cols = ["rmse", "mae", "correlation", "max_error",
                   "scale_factor", "rmse_raw", "correlation_raw"]

    available_groups = [c for c in group_cols if c in detailed_df.columns]
    available_metrics = [c for c in metric_cols if c in detailed_df.columns]

    grouped = detailed_df.groupby(available_groups)[available_metrics]
    summary = grouped.agg(["mean", "std"]).reset_index()

    summary.columns = [
        f"{a}_{b}" if b else a
        for a, b in summary.columns
    ]

    return summary
