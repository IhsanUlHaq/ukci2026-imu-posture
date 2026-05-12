"""
sync_xcorr.py — Synchronize IMU and video signals using cross-correlation.

Cross-correlation finds the time lag that maximizes the similarity between
the two signals. Both signals are resampled to a common rate (30 Hz),
normalized (zero-mean, unit-variance), and cross-correlated. The peak
(or trough, for inverted signals) gives the optimal time offset.

This method is more robust than jump detection because it uses the entire
signal shape rather than isolated events.
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import correlate
from typing import Dict
from . import config


def resample_signal(time: np.ndarray, signal: np.ndarray,
                    target_rate: float = None) -> tuple:
    """
    Resample a signal to a uniform time grid.

    Parameters
    ----------
    time : np.ndarray
        Original timestamps (seconds).
    signal : np.ndarray
        Original signal values.
    target_rate : float
        Target sampling rate in Hz.

    Returns
    -------
    new_time : np.ndarray
        Uniform time grid.
    new_signal : np.ndarray
        Resampled signal values.
    """
    if target_rate is None:
        target_rate = config.COMMON_RATE

    # Remove any NaN entries
    valid = ~np.isnan(signal) & ~np.isnan(time)
    time = time[valid]
    signal = signal[valid]

    if len(time) < 2:
        return np.array([]), np.array([])

    t_start, t_end = time[0], time[-1]
    n_samples = int((t_end - t_start) * target_rate)

    new_time = np.linspace(t_start, t_end, n_samples)
    f = interp1d(time, signal, kind="linear", fill_value="extrapolate")
    new_signal = f(new_time)

    return new_time, new_signal


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalization."""
    std = np.std(signal)
    if std < 1e-10:
        return signal - np.mean(signal)
    return (signal - np.mean(signal)) / std


def compute_time_offset_xcorr(
    imu_time: np.ndarray,
    imu_signal: np.ndarray,
    video_time: np.ndarray,
    video_signal: np.ndarray,
    max_lag_sec: float = None,
    target_rate: float = None,
) -> Dict:
    """
    Compute time offset using cross-correlation.

    The offset represents how much to shift the IMU time axis so it
    aligns with the video time axis:
        time_aligned_imu = time_imu + offset

    Also checks if the IMU signal needs to be inverted (negative correlation).

    Parameters
    ----------
    imu_time : np.ndarray
        IMU elapsed time in seconds.
    imu_signal : np.ndarray
        IMU angle values.
    video_time : np.ndarray
        Video timestamps in seconds.
    video_signal : np.ndarray
        Video angle values.
    max_lag_sec : float
        Maximum lag to search (seconds).
    target_rate : float
        Common resampling rate (Hz).

    Returns
    -------
    dict
        time_offset, inverted, correlation, confidence, method details.
    """
    if max_lag_sec is None:
        max_lag_sec = config.XCORR_MAX_LAG_SEC
    if target_rate is None:
        target_rate = config.COMMON_RATE

    # Resample both signals to common rate
    imu_t, imu_s = resample_signal(imu_time, imu_signal, target_rate)
    vid_t, vid_s = resample_signal(video_time, video_signal, target_rate)

    if len(imu_s) < 10 or len(vid_s) < 10:
        return {
            "method": "cross_correlation",
            "time_offset": None,
            "inverted": False,
            "correlation": 0.0,
            "confidence": 0.0,
            "success": False,
            "details": "Insufficient samples after resampling",
        }

    # Normalize
    imu_norm = normalize_signal(imu_s)
    vid_norm = normalize_signal(vid_s)

    # Full cross-correlation
    xcorr = correlate(imu_norm, vid_norm, mode="full")

    # Lag array in samples
    n_imu = len(imu_norm)
    n_vid = len(vid_norm)
    lags = np.arange(-(n_vid - 1), n_imu)

    # Convert max lag to samples
    max_lag_samples = int(max_lag_sec * target_rate)

    # Restrict search to valid lag range
    valid_mask = np.abs(lags) <= max_lag_samples
    if not np.any(valid_mask):
        valid_mask = np.ones(len(lags), dtype=bool)

    xcorr_valid = xcorr[valid_mask]
    lags_valid = lags[valid_mask]

    # Find peak (positive correlation — signals move in same direction)
    peak_idx = np.argmax(xcorr_valid)
    peak_corr = xcorr_valid[peak_idx]

    # Find trough (negative correlation — inverted signal)
    trough_idx = np.argmin(xcorr_valid)
    trough_corr = xcorr_valid[trough_idx]

    # Determine if normal or inverted alignment is better
    if peak_corr >= abs(trough_corr):
        best_lag = lags_valid[peak_idx]
        best_corr_raw = peak_corr
        inverted = False
    else:
        best_lag = lags_valid[trough_idx]
        best_corr_raw = trough_corr
        inverted = True

    # Convert lag to time offset
    # correlate(a, b) at lag k means a[n] matches b[n-k]
    # To align: shift IMU LEFT by k → offset = -lag / rate
    time_offset = -best_lag / target_rate

    # Normalize correlation to [-1, 1]
    norm_factor = np.sqrt(np.sum(imu_norm**2) * np.sum(vid_norm**2))
    if norm_factor > 0:
        correlation = best_corr_raw / norm_factor
    else:
        correlation = 0.0

    # Confidence based on correlation strength
    confidence = min(1.0, abs(correlation))

    result = {
        "method": "cross_correlation",
        "time_offset": float(time_offset),
        "inverted": bool(inverted),
        "correlation": float(correlation),
        "confidence": float(confidence),
        "success": abs(correlation) > 0.3,
        "best_lag_samples": int(best_lag),
        "details": (
            f"Lag={best_lag} samples ({time_offset:.3f}s), "
            f"r={correlation:.4f}, inverted={inverted}"
        ),
    }

    return result
