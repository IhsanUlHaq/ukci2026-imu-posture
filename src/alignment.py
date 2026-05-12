"""
alignment.py — Align, scale, and trim IMU and video angle signals.

After synchronization provides a time offset, this module:
  1. Shifts the IMU time axis by the offset
  2. Identifies the overlapping time region
  3. Resamples both signals to a common uniform time grid (30 Hz)
  4. Optionally applies variance-based scaling to match signal amplitudes
  5. Saves the aligned data to CSV

Variance-based scaling:
    scale = std(video) / std(imu)
    imu_scaled = scale * (imu - mean(imu)) + mean(video)

This compensates for the fact that IMU-derived angles typically have a
smaller range than video-derived angles due to differences in what is
being measured (sensor tilt vs. joint angle from image landmarks).
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from typing import Dict, Optional, Tuple
from . import config


def align_signals(
    imu_time: np.ndarray,
    imu_signal: np.ndarray,
    video_time: np.ndarray,
    video_signal: np.ndarray,
    time_offset: float,
    inverted: bool = False,
    apply_scaling: bool = True,
    target_rate: float = None,
) -> Dict:
    """
    Align IMU and video signals using the computed time offset.

    Parameters
    ----------
    imu_time : np.ndarray
        IMU elapsed time (seconds).
    imu_signal : np.ndarray
        IMU angle values (degrees).
    video_time : np.ndarray
        Video timestamps (seconds).
    video_signal : np.ndarray
        Video angle values (degrees).
    time_offset : float
        Time offset: aligned_imu_time = imu_time + offset.
    inverted : bool
        If True, invert the IMU signal (multiply by -1) before alignment.
    apply_scaling : bool
        If True, apply variance-based amplitude scaling.
    target_rate : float
        Common resampling rate (Hz).

    Returns
    -------
    dict with keys:
        aligned_df : pd.DataFrame — aligned data
        scale_factor : float — applied scale factor
        overlap_duration : float — duration of overlap (seconds)
        n_samples : int — number of aligned samples
    """
    if target_rate is None:
        target_rate = config.COMMON_RATE

    # Apply inversion if needed
    imu_sig = -imu_signal if inverted else imu_signal.copy()

    # Shift IMU time
    imu_time_shifted = imu_time + time_offset

    # Find overlap region
    t_start = max(imu_time_shifted[0], video_time[0])
    t_end = min(imu_time_shifted[-1], video_time[-1])
    overlap_duration = t_end - t_start

    if overlap_duration < config.MIN_OVERLAP_SEC:
        return {
            "aligned_df": pd.DataFrame(),
            "scale_factor": 1.0,
            "overlap_duration": overlap_duration,
            "n_samples": 0,
            "success": False,
            "error": f"Overlap too short: {overlap_duration:.1f}s < {config.MIN_OVERLAP_SEC}s",
        }

    # Create common time grid
    n_samples = int(overlap_duration * target_rate)
    common_time = np.linspace(t_start, t_end, n_samples)

    # Interpolate both signals onto common time grid
    # Remove NaN before interpolation
    valid_imu = ~np.isnan(imu_sig) & ~np.isnan(imu_time_shifted)
    valid_vid = ~np.isnan(video_signal) & ~np.isnan(video_time)

    f_imu = interp1d(
        imu_time_shifted[valid_imu], imu_sig[valid_imu],
        kind="linear", fill_value="extrapolate"
    )
    f_vid = interp1d(
        video_time[valid_vid], video_signal[valid_vid],
        kind="linear", fill_value="extrapolate"
    )

    imu_resampled = f_imu(common_time)
    vid_resampled = f_vid(common_time)

    # Apply variance-based scaling
    scale_factor = 1.0
    imu_scaled = imu_resampled.copy()

    if apply_scaling:
        imu_std = np.std(imu_resampled)
        vid_std = np.std(vid_resampled)

        if imu_std > 1e-6:
            scale_factor = vid_std / imu_std
            imu_mean = np.mean(imu_resampled)
            vid_mean = np.mean(vid_resampled)
            imu_scaled = scale_factor * (imu_resampled - imu_mean) + vid_mean

    # Build aligned DataFrame
    aligned_df = pd.DataFrame({
        "time_seconds": common_time - common_time[0],  # start from 0
        "imu_angle_raw": imu_resampled,
        "imu_angle_scaled": imu_scaled,
        "video_angle": vid_resampled,
        "difference_raw": imu_resampled - vid_resampled,
        "difference_scaled": imu_scaled - vid_resampled,
    })

    return {
        "aligned_df": aligned_df,
        "scale_factor": float(scale_factor),
        "overlap_duration": float(overlap_duration),
        "n_samples": n_samples,
        "t_start": float(t_start),
        "success": True,
    }


def per_method_xcorr(
    imu_time: np.ndarray,
    imu_signal: np.ndarray,
    video_time: np.ndarray,
    video_signal: np.ndarray,
    target_rate: float = None,
    max_lag_sec: float = None,
) -> Tuple[float, bool, float]:
    """
    Run cross-correlation sync for a SINGLE IMU method against video.

    Different IMU methods produce different waveform shapes (especially
    relative vs single-sensor methods). Their peaks may be phase-shifted
    relative to each other, so each method needs its own optimal time offset.

    Returns
    -------
    (time_offset, inverted, correlation)
    """
    from scipy.signal import correlate as _correlate

    if target_rate is None:
        target_rate = config.COMMON_RATE
    if max_lag_sec is None:
        max_lag_sec = config.XCORR_MAX_LAG_SEC

    # Remove NaN
    valid_i = ~np.isnan(imu_signal) & ~np.isnan(imu_time)
    valid_v = ~np.isnan(video_signal) & ~np.isnan(video_time)

    it, isig = imu_time[valid_i], imu_signal[valid_i]
    vt, vsig = video_time[valid_v], video_signal[valid_v]

    if len(it) < 10 or len(vt) < 10:
        return 0.0, False, 0.0

    # Resample to target rate
    n_i = int((it[-1] - it[0]) * target_rate)
    n_v = int((vt[-1] - vt[0]) * target_rate)
    if n_i < 10 or n_v < 10:
        return 0.0, False, 0.0

    t_i = np.linspace(it[0], it[-1], n_i)
    t_v = np.linspace(vt[0], vt[-1], n_v)
    from scipy.interpolate import interp1d as _interp1d
    imu_r = _interp1d(it, isig, fill_value="extrapolate")(t_i)
    vid_r = _interp1d(vt, vsig, fill_value="extrapolate")(t_v)

    # Normalize
    i_std = np.std(imu_r)
    v_std = np.std(vid_r)
    if i_std < 1e-10 or v_std < 1e-10:
        return 0.0, False, 0.0
    imu_n = (imu_r - np.mean(imu_r)) / i_std
    vid_n = (vid_r - np.mean(vid_r)) / v_std

    # Cross-correlate
    xcorr = _correlate(imu_n, vid_n, mode="full")
    lags = np.arange(-(n_v - 1), n_i)

    max_lag_samples = int(max_lag_sec * target_rate)
    valid_mask = np.abs(lags) <= max_lag_samples
    if not np.any(valid_mask):
        valid_mask = np.ones(len(lags), dtype=bool)

    xcorr_v = xcorr[valid_mask]
    lags_v = lags[valid_mask]

    peak_idx = np.argmax(xcorr_v)
    trough_idx = np.argmin(xcorr_v)
    peak_corr = xcorr_v[peak_idx]
    trough_corr = xcorr_v[trough_idx]

    if peak_corr >= abs(trough_corr):
        best_lag = lags_v[peak_idx]
        best_raw = peak_corr
        inverted = False
    else:
        best_lag = lags_v[trough_idx]
        best_raw = trough_corr
        inverted = True

    time_offset = -best_lag / target_rate
    norm_factor = np.sqrt(np.sum(imu_n**2) * np.sum(vid_n**2))
    correlation = best_raw / norm_factor if norm_factor > 0 else 0.0

    return float(time_offset), bool(inverted), float(correlation)


def align_trial_all_methods(
    imu_angles: pd.DataFrame,
    video_angles: pd.DataFrame,
    sync_result: Dict,
    trial_label: str = "",
    pose_estimator: str = "mediapipe",
) -> Dict[str, Dict]:
    """
    Align all IMU methods against a video angle signal for one trial.

    Uses **per-method synchronization**: each IMU method gets its own
    cross-correlation offset against the video, because different methods
    (especially relative vs. single-sensor) produce phase-shifted waveforms
    that lock onto different xcorr lags.

    The global sync_result offset is used as a sanity check / fallback.

    Parameters
    ----------
    imu_angles : pd.DataFrame
        DataFrame with 'elapsed_sec' and columns for each IMU method.
    video_angles : pd.DataFrame
        Video angle DataFrame with 'timestamp_seconds' and 'trunk_angle_degrees'.
    sync_result : Dict
        Global synchronization result (from sync_xcorr). Used as fallback.
    trial_label : str
        Label for logging.
    pose_estimator : str
        Name of the pose estimator used.

    Returns
    -------
    dict
        Mapping method_name → alignment result dict.
    """
    if not sync_result.get("success", False):
        print(f"  [Align] Skipping {trial_label} — sync failed")
        return {}

    global_offset = sync_result["time_offset"]

    video_time = video_angles["timestamp_seconds"].values
    video_signal = video_angles["trunk_angle_degrees"].values
    imu_time = imu_angles["elapsed_sec"].values

    results = {}

    for method_name in config.METHOD_NAMES:
        if method_name not in imu_angles.columns:
            continue

        imu_signal = imu_angles[method_name].values

        if np.all(np.isnan(imu_signal)):
            continue

        # Per-method cross-correlation to find the optimal offset FOR THIS METHOD
        method_offset, method_inverted, method_corr = per_method_xcorr(
            imu_time=imu_time,
            imu_signal=imu_signal,
            video_time=video_time,
            video_signal=video_signal,
        )

        # Use per-method offset if xcorr is reasonably strong, else fall back
        if abs(method_corr) > 0.3:
            use_offset = method_offset
        else:
            use_offset = global_offset

        # Try both normal and inverted with the chosen offset
        best_alignment = None
        best_corr = -999
        best_inv = False

        for try_inverted in [False, True]:
            alignment = align_signals(
                imu_time=imu_time,
                imu_signal=imu_signal,
                video_time=video_time,
                video_signal=video_signal,
                time_offset=use_offset,
                inverted=try_inverted,
                apply_scaling=True,
            )

            if alignment.get("success", False):
                adf = alignment["aligned_df"]
                from scipy.stats import pearsonr as _pearsonr
                try:
                    r, _ = _pearsonr(
                        adf["imu_angle_scaled"].values,
                        adf["video_angle"].values,
                    )
                except Exception:
                    r = 0.0

                if r > best_corr:
                    best_corr = r
                    best_alignment = alignment
                    best_inv = try_inverted

        if best_alignment is None:
            best_alignment = align_signals(
                imu_time=imu_time,
                imu_signal=imu_signal,
                video_time=video_time,
                video_signal=video_signal,
                time_offset=global_offset,
                inverted=False,
                apply_scaling=True,
            )
            best_inv = False

        best_alignment["inverted"] = best_inv
        best_alignment["method"] = method_name
        best_alignment["pose_estimator"] = pose_estimator
        best_alignment["per_method_offset"] = use_offset
        best_alignment["per_method_xcorr"] = method_corr
        results[method_name] = best_alignment

    return results
