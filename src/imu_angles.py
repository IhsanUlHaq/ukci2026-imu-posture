"""
imu_angles.py — Seven methods for computing trunk flexion angle from IMU data.

Methods:
  1. quaternion_relative      — Relative pitch from q_pelvic^{-1} * q_thoracic
  2. euler_anglex_diff        — AngleX(thoracic) - AngleX(pelvic)
  3. euler_angley_diff        — AngleY(thoracic) - AngleY(pelvic)
  4. accel_based              — Accelerometer inclination difference
  5. thoracic_pitch_only      — Pitch from thoracic quaternion alone
  6. thoracic_euler_anglex    — Raw AngleX from thoracic sensor
  7. thoracic_euler_angley    — Raw AngleY from thoracic sensor

All methods return a pandas Series of trunk flexion angle (degrees) indexed
by elapsed time. Zero-calibration is applied by subtracting the mean of the
first N samples (standing neutral posture).
"""

import numpy as np
import pandas as pd
from typing import Dict
from . import config


# ═══════════════════════════════════════════════════════════════════════════════
# Quaternion helper functions
# ═══════════════════════════════════════════════════════════════════════════════

def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """
    Compute quaternion conjugate (inverse for unit quaternions).
    q = [w, x, y, z] → q* = [w, -x, -y, -z]

    Parameters
    ----------
    q : np.ndarray, shape (N, 4)
        Quaternions as [w, x, y, z].

    Returns
    -------
    np.ndarray, shape (N, 4)
    """
    conj = q.copy()
    conj[:, 1:] = -conj[:, 1:]
    return conj


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Hamilton product of two quaternion arrays.
    q1 ⊗ q2 where q = [w, x, y, z].

    Parameters
    ----------
    q1, q2 : np.ndarray, shape (N, 4)

    Returns
    -------
    np.ndarray, shape (N, 4)
    """
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]

    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2

    return np.column_stack([w, x, y, z])


def quat_to_pitch(q: np.ndarray) -> np.ndarray:
    """
    Extract pitch angle (rotation about Y-axis, i.e. sagittal-plane flexion)
    from quaternion [w, x, y, z].

    pitch = asin(2 * (w*y - z*x))

    Parameters
    ----------
    q : np.ndarray, shape (N, 4)

    Returns
    -------
    np.ndarray, shape (N,) — pitch in degrees
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sin_pitch = 2.0 * (w * y - z * x)
    # Clamp to avoid NaN from numerical errors
    sin_pitch = np.clip(sin_pitch, -1.0, 1.0)
    pitch_rad = np.arcsin(sin_pitch)
    return np.degrees(pitch_rad)


def quat_to_roll(q: np.ndarray) -> np.ndarray:
    """
    Extract roll angle (rotation about X-axis) from quaternion [w, x, y, z].

    roll = atan2(2*(w*x + y*z), 1 - 2*(x^2 + y^2))

    Parameters
    ----------
    q : np.ndarray, shape (N, 4)

    Returns
    -------
    np.ndarray, shape (N,) — roll in degrees
    """
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    sin_roll = 2.0 * (w * x + y * z)
    cos_roll = 1.0 - 2.0 * (x**2 + y**2)
    return np.degrees(np.arctan2(sin_roll, cos_roll))


# ═══════════════════════════════════════════════════════════════════════════════
# Zero-calibration
# ═══════════════════════════════════════════════════════════════════════════════

def zero_calibrate(signal: np.ndarray, n_samples: int = None) -> np.ndarray:
    """
    Subtract the mean of the first n_samples (standing neutral posture).

    Parameters
    ----------
    signal : np.ndarray
        Angle time series.
    n_samples : int
        Number of initial samples to average for calibration.

    Returns
    -------
    np.ndarray — calibrated signal
    """
    if n_samples is None:
        n_samples = config.ZERO_CAL_SAMPLES
    offset = np.mean(signal[:n_samples])
    return signal - offset


# ═══════════════════════════════════════════════════════════════════════════════
# Individual angle methods
# ═══════════════════════════════════════════════════════════════════════════════

def method_quaternion_relative(thoracic: pd.DataFrame,
                                pelvic: pd.DataFrame,
                                time: np.ndarray) -> np.ndarray:
    """
    Method 1: Quaternion relative pitch.
    q_rel = q_pelvic^{-1} ⊗ q_thoracic
    Extract pitch from q_rel.
    """
    qt = thoracic[config.QUAT_COLS].values  # [w, x, y, z]
    qp = pelvic[config.QUAT_COLS].values

    # Relative quaternion: pelvic^{-1} * thoracic
    qp_inv = quat_conjugate(qp)
    q_rel = quat_multiply(qp_inv, qt)

    # Extract pitch from relative quaternion
    pitch = quat_to_pitch(q_rel)
    return zero_calibrate(pitch)


def method_euler_anglex_diff(thoracic: pd.DataFrame,
                             pelvic: pd.DataFrame,
                             time: np.ndarray) -> np.ndarray:
    """
    Method 2: Euler AngleX difference.
    θ = AngleX_thoracic - AngleX_pelvic
    """
    angle = thoracic["AngleX(°)"].values - pelvic["AngleX(°)"].values
    return zero_calibrate(angle)


def method_euler_angley_diff(thoracic: pd.DataFrame,
                             pelvic: pd.DataFrame,
                             time: np.ndarray) -> np.ndarray:
    """
    Method 3: Euler AngleY difference.
    θ = AngleY_thoracic - AngleY_pelvic
    """
    angle = thoracic["AngleY(°)"].values - pelvic["AngleY(°)"].values
    return zero_calibrate(angle)


def method_accel_based(thoracic: pd.DataFrame,
                       pelvic: pd.DataFrame,
                       time: np.ndarray) -> np.ndarray:
    """
    Method 4: Accelerometer-based inclination difference.
    θ_sensor = atan2(ax, sqrt(ay² + az²))
    θ_trunk = θ_thoracic - θ_pelvic
    """
    def accel_inclination(df):
        ax = df["AccX(g)"].values
        ay = df["AccY(g)"].values
        az = df["AccZ(g)"].values
        return np.degrees(np.arctan2(ax, np.sqrt(ay**2 + az**2)))

    angle_t = accel_inclination(thoracic)
    angle_p = accel_inclination(pelvic)
    angle = angle_t - angle_p
    return zero_calibrate(angle)


def method_thoracic_pitch_only(thoracic: pd.DataFrame,
                               pelvic: pd.DataFrame,
                               time: np.ndarray) -> np.ndarray:
    """
    Method 5: Thoracic pitch only (from quaternion, no pelvic reference).
    """
    qt = thoracic[config.QUAT_COLS].values
    pitch = quat_to_pitch(qt)
    return zero_calibrate(pitch)


def method_thoracic_euler_anglex(thoracic: pd.DataFrame,
                                 pelvic: pd.DataFrame,
                                 time: np.ndarray) -> np.ndarray:
    """
    Method 6: Raw Euler AngleX from thoracic sensor only.
    """
    angle = thoracic["AngleX(°)"].values.copy()
    return zero_calibrate(angle)


def method_thoracic_euler_angley(thoracic: pd.DataFrame,
                                 pelvic: pd.DataFrame,
                                 time: np.ndarray) -> np.ndarray:
    """
    Method 7: Raw Euler AngleY from thoracic sensor only.
    """
    angle = thoracic["AngleY(°)"].values.copy()
    return zero_calibrate(angle)


# ═══════════════════════════════════════════════════════════════════════════════
# Registry mapping method names → functions
# ═══════════════════════════════════════════════════════════════════════════════

METHOD_REGISTRY = {
    "quaternion_relative":    method_quaternion_relative,
    "euler_anglex_diff":      method_euler_anglex_diff,
    "euler_angley_diff":      method_euler_angley_diff,
    "accel_based":            method_accel_based,
    "thoracic_pitch_only":    method_thoracic_pitch_only,
    "thoracic_euler_anglex":  method_thoracic_euler_anglex,
    "thoracic_euler_angley":  method_thoracic_euler_angley,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Main entry point: compute all methods for a trial
# ═══════════════════════════════════════════════════════════════════════════════

def resample_to_common_time(thoracic: pd.DataFrame,
                            pelvic: pd.DataFrame) -> tuple:
    """
    Resample thoracic and pelvic data to a common time base so they have
    the same number of samples for element-wise operations.

    Uses linear interpolation onto the thoracic time base (which typically
    has slightly fewer samples due to Bluetooth timing variations).

    Returns
    -------
    thoracic_resampled : pd.DataFrame
    pelvic_resampled : pd.DataFrame
    common_time : np.ndarray
    """
    from scipy.interpolate import interp1d

    # Use the shorter time span as common base
    t_start = max(thoracic["elapsed_sec"].iloc[0], pelvic["elapsed_sec"].iloc[0])
    t_end = min(thoracic["elapsed_sec"].iloc[-1], pelvic["elapsed_sec"].iloc[-1])

    # Create uniform time grid at IMU sample rate
    n_samples = int((t_end - t_start) * config.IMU_SAMPLE_RATE)
    common_time = np.linspace(t_start, t_end, n_samples)

    # Interpolate both sensors onto common time
    numeric_cols = (
        config.ACC_COLS + config.GYRO_COLS +
        config.ANGLE_COLS + config.QUAT_COLS
    )

    def interpolate_df(df, cols, time_col="elapsed_sec"):
        t = df[time_col].values
        result = pd.DataFrame({"elapsed_sec": common_time})

        # Drop duplicate time values (keep last)
        unique_mask = np.concatenate([np.diff(t) > 0, [True]])
        t_clean = t[unique_mask]

        for col in cols:
            if col in df.columns:
                vals = df[col].values[unique_mask]
                # Remove NaN before interpolation
                valid = ~np.isnan(vals) & ~np.isnan(t_clean)
                if np.sum(valid) < 2:
                    result[col] = np.nan
                    continue
                f = interp1d(t_clean[valid], vals[valid],
                             kind="linear", fill_value="extrapolate",
                             assume_sorted=True)
                result[col] = f(common_time)
        return result

    thoracic_r = interpolate_df(thoracic, numeric_cols)
    pelvic_r = interpolate_df(pelvic, numeric_cols)

    # Re-normalize quaternions after interpolation
    for df in [thoracic_r, pelvic_r]:
        q = df[config.QUAT_COLS].values
        mag = np.sqrt(np.sum(q**2, axis=1, keepdims=True))
        mag[mag == 0] = 1  # avoid division by zero
        df[config.QUAT_COLS] = q / mag

    return thoracic_r, pelvic_r, common_time


def compute_all_methods(thoracic: pd.DataFrame,
                        pelvic: pd.DataFrame,
                        trial_label: str = "") -> pd.DataFrame:
    """
    Compute all 7 IMU angle methods for a trial.

    Parameters
    ----------
    thoracic : pd.DataFrame
        Thoracic sensor data with 'elapsed_sec'.
    pelvic : pd.DataFrame
        Pelvic sensor data with 'elapsed_sec'.
    trial_label : str
        Label for logging.

    Returns
    -------
    pd.DataFrame
        Columns: 'elapsed_sec' + one column per method name.
    """
    print(f"  [Angles] Computing 7 IMU methods for {trial_label}...")

    # Resample to common time base
    thoracic_r, pelvic_r, common_time = resample_to_common_time(
        thoracic, pelvic
    )

    # Compute each method
    result = pd.DataFrame({"elapsed_sec": common_time})

    for method_name, method_func in METHOD_REGISTRY.items():
        try:
            angles = method_func(thoracic_r, pelvic_r, common_time)
            result[method_name] = angles
            rng = np.ptp(angles)
            print(f"         {method_name}: range={rng:.1f}°")
        except Exception as e:
            print(f"         {method_name}: FAILED — {e}")
            result[method_name] = np.nan

    return result
