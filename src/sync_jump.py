"""
sync_jump.py — Synchronize IMU and video signals using jump-detection markers.

The experimental protocol includes 2 jumps at the start and 2 at the end of
each trial, serving as temporal markers visible in both:
  - IMU: sharp spikes in acceleration magnitude
  - Video: rapid vertical displacement of hip keypoints

The time offset between IMU and video clocks is estimated by matching the
timestamps of detected jumps in both modalities.
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from typing import Tuple, Optional, List, Dict
from . import config


def detect_imu_jumps(
    thoracic: pd.DataFrame,
    threshold: float = None,
    min_distance_sec: float = None,
    prominence: float = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect jump events in IMU data from acceleration magnitude spikes.

    Parameters
    ----------
    thoracic : pd.DataFrame
        Thoracic IMU data with AccX/Y/Z and elapsed_sec columns.
    threshold : float
        Acceleration magnitude threshold (g).
    min_distance_sec : float
        Minimum time between detected jumps.
    prominence : float
        Minimum peak prominence.

    Returns
    -------
    jump_times : np.ndarray
        Elapsed time of each detected jump.
    jump_magnitudes : np.ndarray
        Acceleration magnitude at each peak.
    """
    if threshold is None:
        threshold = config.JUMP_ACC_THRESHOLD
    if min_distance_sec is None:
        min_distance_sec = config.JUMP_MIN_DISTANCE_SEC
    if prominence is None:
        prominence = config.JUMP_PROMINENCE

    # Compute acceleration magnitude
    ax = thoracic["AccX(g)"].values
    ay = thoracic["AccY(g)"].values
    az = thoracic["AccZ(g)"].values
    acc_mag = np.sqrt(ax**2 + ay**2 + az**2)

    # Estimate samples per second for min_distance conversion
    dt = np.median(np.diff(thoracic["elapsed_sec"].values))
    min_distance_samples = max(1, int(min_distance_sec / dt))

    # Find peaks above threshold
    peaks, properties = find_peaks(
        acc_mag,
        height=threshold,
        distance=min_distance_samples,
        prominence=prominence,
    )

    jump_times = thoracic["elapsed_sec"].values[peaks]
    jump_magnitudes = acc_mag[peaks]

    return jump_times, jump_magnitudes


def detect_video_jumps(
    video_angles: pd.DataFrame,
    window_sec: float = 0.3,
    threshold_factor: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect jump events in video data from rapid trunk angle changes.

    During a jump, the trunk angle changes rapidly (crouch before jump,
    then rapid extension). We detect this by looking for peaks in the
    absolute derivative of the trunk angle signal.

    Parameters
    ----------
    video_angles : pd.DataFrame
        Video angle data with 'timestamp_seconds' and 'trunk_angle_degrees'.
    window_sec : float
        Smoothing window for derivative computation.
    threshold_factor : float
        Factor × std(derivative) to set detection threshold.

    Returns
    -------
    jump_times : np.ndarray
        Timestamps of detected jumps.
    jump_scores : np.ndarray
        Derivative magnitude at each jump.
    """
    times = video_angles["timestamp_seconds"].values
    angles = video_angles["trunk_angle_degrees"].values

    # Compute derivative (change rate)
    dt = np.diff(times)
    da = np.diff(angles)
    derivative = np.abs(da / np.where(dt > 0, dt, 1e-6))

    # Smooth the derivative
    fps = video_angles["fps"].iloc[0] if "fps" in video_angles.columns else 30.0
    window = max(1, int(window_sec * fps))
    if window > 1 and len(derivative) > window:
        kernel = np.ones(window) / window
        derivative_smooth = np.convolve(derivative, kernel, mode="same")
    else:
        derivative_smooth = derivative

    # Threshold: mean + threshold_factor * std
    threshold = np.mean(derivative_smooth) + threshold_factor * np.std(derivative_smooth)

    # Minimum distance between jumps: 0.5 seconds
    min_dist = max(1, int(0.5 * fps))

    peaks, properties = find_peaks(
        derivative_smooth,
        height=threshold,
        distance=min_dist,
        prominence=np.std(derivative_smooth),
    )

    jump_times = times[peaks]  # offset by 1 due to diff
    jump_scores = derivative_smooth[peaks]

    return jump_times, jump_scores


def compute_time_offset_jump(
    imu_jump_times: np.ndarray,
    video_jump_times: np.ndarray,
    n_start_jumps: int = 2,
    n_end_jumps: int = 2,
) -> Dict:
    """
    Compute time offset between IMU and video using matched jump timestamps.

    time_video = time_imu + offset
    → offset = time_video_jump - time_imu_jump

    Parameters
    ----------
    imu_jump_times : np.ndarray
        Detected jump times in IMU elapsed seconds.
    video_jump_times : np.ndarray
        Detected jump times in video seconds.
    n_start_jumps : int
        Expected number of start marker jumps.
    n_end_jumps : int
        Expected number of end marker jumps.

    Returns
    -------
    dict
        time_offset, confidence, method details.
    """
    result = {
        "method": "jump_detection",
        "imu_jumps_detected": len(imu_jump_times),
        "video_jumps_detected": len(video_jump_times),
        "time_offset": None,
        "confidence": 0.0,
        "success": False,
        "details": "",
    }

    # Need at least 2 jumps in each signal (start markers)
    if len(imu_jump_times) < n_start_jumps:
        result["details"] = (
            f"Too few IMU jumps: {len(imu_jump_times)} < {n_start_jumps}"
        )
        return result

    if len(video_jump_times) < n_start_jumps:
        result["details"] = (
            f"Too few video jumps: {len(video_jump_times)} < {n_start_jumps}"
        )
        return result

    # Use first two jumps for alignment
    # Compute inter-jump interval for validation
    imu_interval = imu_jump_times[1] - imu_jump_times[0]
    video_interval = video_jump_times[1] - video_jump_times[0]
    interval_diff = abs(imu_interval - video_interval)

    # Offset from first jump
    offset_1 = video_jump_times[0] - imu_jump_times[0]
    # Offset from second jump
    offset_2 = video_jump_times[1] - imu_jump_times[1]

    # Average offset
    offset = (offset_1 + offset_2) / 2.0
    offset_consistency = abs(offset_1 - offset_2)

    # Confidence: lower consistency error → higher confidence
    confidence = max(0, 1.0 - offset_consistency / 1.0)

    # Cross-validate with end jumps if available
    if len(imu_jump_times) >= (n_start_jumps + n_end_jumps) and \
       len(video_jump_times) >= (n_start_jumps + n_end_jumps):
        # Use last two jumps
        end_offset_1 = video_jump_times[-2] - imu_jump_times[-2]
        end_offset_2 = video_jump_times[-1] - imu_jump_times[-1]
        end_offset = (end_offset_1 + end_offset_2) / 2.0

        # Check consistency with start offset
        start_end_diff = abs(offset - end_offset)
        if start_end_diff < 0.5:  # within 500ms
            confidence = min(1.0, confidence + 0.2)
            result["details"] = (
                f"Start offset: {offset:.3f}s, End offset: {end_offset:.3f}s, "
                f"Diff: {start_end_diff:.3f}s"
            )
        else:
            confidence *= 0.5
            result["details"] = (
                f"Start/end offset mismatch: {start_end_diff:.3f}s"
            )
    else:
        result["details"] = (
            f"Offset from start jumps only: {offset:.3f}s "
            f"(consistency: {offset_consistency:.3f}s)"
        )

    result["time_offset"] = float(offset)
    result["confidence"] = float(confidence)
    result["success"] = confidence > 0.3
    result["interval_diff_sec"] = float(interval_diff)

    return result
