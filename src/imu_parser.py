"""
imu_parser.py — Parse raw WitMotion BWT901CL IMU data files.

Reads tab-separated .txt files containing interleaved data from two sensors
(thoracic + pelvic), splits by DeviceName, converts timestamps, and validates
data quality (gaps, quaternion magnitudes).
"""

import re
import pandas as pd
import numpy as np
from typing import Tuple, Optional
from . import config

# ─── Column-name normalisation ────────────────────────────────────────────────
# New WitMotion PC software writes human-readable headers; the canonical names
# used throughout this codebase follow the older SDK convention.  Map any new
# header encountered to the canonical equivalent so the rest of the pipeline is
# unaffected.
_COLUMN_RENAME: dict = {
    "Time":                        "time",
    "Device name":                 "DeviceName",
    "Chip Time()":                 "ChipTime()",
    "Acceleration X(g)":           "AccX(g)",
    "Acceleration Y(g)":           "AccY(g)",
    "Acceleration Z(g)":           "AccZ(g)",
    "Angular velocity X(\u00b0/s)": "AsX(\u00b0/s)",
    "Angular velocity Y(\u00b0/s)": "AsY(\u00b0/s)",
    "Angular velocity Z(\u00b0/s)": "AsZ(\u00b0/s)",
    "Angle X(\u00b0)":              "AngleX(\u00b0)",
    "Angle Y(\u00b0)":              "AngleY(\u00b0)",
    "Angle Z(\u00b0)":              "AngleZ(\u00b0)",
    "Magnetic field X(\u02aet)":   "HX(uT)",
    "Magnetic field Y(\u02aet)":   "HY(uT)",
    "Magnetic field Z(\u02aet)":   "HZ(uT)",
    "Temperature(\u2103)":         "Temperature(\u00b0C)",
    "Quaternions 0()":             "Q0()",
    "Quaternions 1()":             "Q1()",
    "Quaternions 2()":             "Q2()",
    "Quaternions 3()":             "Q3()",
}

_MAC_RE = re.compile(r"[0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5}")


def _normalize_mac(mac: str) -> str:
    """Extract the bare 17-character hex MAC address in lower-case.

    Handles both ``HC-06(00:0C:BF:0A:64:29)`` (config style) and
    ``00:0c:bf:0a:64:29`` (file style).
    """
    m = _MAC_RE.search(str(mac))
    return m.group().lower() if m else str(mac).lower()


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip BOM from the first column and apply :data:`_COLUMN_RENAME`."""
    # Strip UTF-8 BOM character that WitMotion software prepends to the first
    # column header.
    cols = list(df.columns)
    if cols and cols[0].startswith("\ufeff"):
        cols[0] = cols[0].lstrip("\ufeff")
        df.columns = cols
    df = df.rename(columns=_COLUMN_RENAME)
    return df


def _parse_best_timestamp(df: pd.DataFrame) -> pd.Series:
    """Return the most accurate available datetime Series for elapsed-time.

    Preference order:
    1. ``ChipTime()`` when it parses to a date after year 2000 (new format).
       Corrupt rows (e.g. ``2026-04-00 142:85:80``) are coerced to NaT and
       linearly interpolated so the rest of the pipeline is unaffected.
    2. ``time`` column (legacy canonical format with full ISO datetimes).
    """
    if "ChipTime()" in df.columns:
        try:
            series = pd.to_datetime(df["ChipTime()"], format="mixed", errors="coerce")
            # Accept the ChipTime column if the first valid timestamp is post-2000.
            first_valid = series.dropna()
            if len(first_valid) > 0 and first_valid.iloc[0].year > 2000:
                # Fill any NaT gaps caused by corrupt rows via linear interpolation.
                if series.isna().any():
                    ns = series.values.astype("int64", copy=True).astype(float)
                    ns[ns == pd.NaT.value] = float("nan")
                    ns_interp = pd.Series(ns).interpolate(method="linear",
                                                          limit_direction="both")
                    series = pd.to_datetime(ns_interp.astype("int64"), unit="ns")
                return series
        except Exception:
            pass
    return pd.to_datetime(df["time"], format="mixed", dayfirst=False)


def parse_imu_file(filepath: str) -> pd.DataFrame:
    """
    Read a raw IMU data file (tab-separated .txt).

    Parameters
    ----------
    filepath : str
        Path to the IMU .txt file.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with all columns, timestamps parsed.
    """
    # Read with utf-8-sig to handle optional BOM; engine='python' tolerates
    # minor format variations (trailing whitespace, mixed line endings).
    # index_col=False prevents pandas from auto-promoting the first data
    # column as the row index when data rows have a trailing tab creating
    # one more token than the header (new WitMotion software format).
    df = pd.read_csv(
        filepath,
        sep="\t",
        encoding="utf-8-sig",
        engine="python",
        index_col=False,
    )

    # Normalise column names from new WitMotion software format → canonical.
    df = _normalize_columns(df)

    # Parse best available timestamp → stored as the canonical 'time' column.
    df["time"] = _parse_best_timestamp(df)

    # Ensure numeric columns are actually numeric.
    numeric_cols = (
        config.ACC_COLS + config.GYRO_COLS +
        config.ANGLE_COLS + config.QUAT_COLS
    )
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def split_sensors(
    df: pd.DataFrame,
    thoracic_mac: Optional[str] = None,
    pelvic_mac: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a combined IMU DataFrame into thoracic and pelvic DataFrames.

    Parameters
    ----------
    df : pd.DataFrame
        Combined data from parse_imu_file().
    thoracic_mac : str, optional
        Full DeviceName string for the thoracic sensor.
        Defaults to ``config.THORACIC_MAC``.
    pelvic_mac : str, optional
        Full DeviceName string for the pelvic sensor.
        Defaults to ``config.PELVIC_MAC``.

    Returns
    -------
    thoracic : pd.DataFrame
        Data from the thoracic sensor only.
    pelvic : pd.DataFrame
        Data from the pelvic sensor only.
    """
    t_mac = thoracic_mac or config.THORACIC_MAC
    p_mac = pelvic_mac   or config.PELVIC_MAC

    # Normalise to bare lower-case hex MAC for comparison so that both the
    # 'HC-06(00:0C:BF:...)' config style and the bare '00:0c:bf:...' file
    # style resolve to the same key.
    t_mac_norm = _normalize_mac(t_mac)
    p_mac_norm = _normalize_mac(p_mac)
    device_norm = df["DeviceName"].apply(lambda x: _normalize_mac(str(x)))

    thoracic = df[device_norm == t_mac_norm].copy()
    pelvic   = df[device_norm == p_mac_norm].copy()

    if len(thoracic) == 0:
        raise ValueError(
            f"No thoracic sensor data found (MAC: {t_mac} → {t_mac_norm}). "
            f"Available devices: {df['DeviceName'].unique().tolist()}"
        )
    if len(pelvic) == 0:
        raise ValueError(
            f"No pelvic sensor data found (MAC: {p_mac} → {p_mac_norm}). "
            f"Available devices: {df['DeviceName'].unique().tolist()}"
        )

    # Reset indices
    thoracic = thoracic.reset_index(drop=True)
    pelvic   = pelvic.reset_index(drop=True)

    return thoracic, pelvic


def add_elapsed_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add an 'elapsed_sec' column computed from the phone timestamp.

    Multiple samples can share the same phone timestamp (due to Bluetooth
    buffering). We handle this by:
    1. Computing elapsed seconds from the phone timestamp
    2. Breaking ties by adding a small sub-millisecond offset within each
       group of duplicate timestamps, so the result is strictly monotonic.

    Parameters
    ----------
    df : pd.DataFrame
        Single-sensor DataFrame with 'time' column.

    Returns
    -------
    pd.DataFrame
        Same DataFrame with 'elapsed_sec' column added (strictly increasing).
    """
    t0 = df["time"].iloc[0]
    df["elapsed_sec"] = (df["time"] - t0).dt.total_seconds()

    # Make elapsed_sec strictly increasing (handle duplicate timestamps)
    elapsed = df["elapsed_sec"].values.copy()
    for i in range(1, len(elapsed)):
        if elapsed[i] <= elapsed[i - 1]:
            # Add a tiny increment (0.1 ms) to break the tie
            elapsed[i] = elapsed[i - 1] + 0.0001
    df["elapsed_sec"] = elapsed

    return df


def validate_quaternions(df: pd.DataFrame, label: str = "") -> dict:
    """
    Check quaternion magnitude (should be ~1.0) and report statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Single-sensor DataFrame with Q0..Q3 columns.
    label : str
        Label for logging (e.g. "thoracic", "pelvic").

    Returns
    -------
    dict
        Validation statistics: mean, std, min, max of quaternion magnitudes.
    """
    q = df[config.QUAT_COLS].values
    magnitudes = np.sqrt(np.sum(q ** 2, axis=1))

    stats = {
        "label": label,
        "quat_mag_mean": float(np.mean(magnitudes)),
        "quat_mag_std": float(np.std(magnitudes)),
        "quat_mag_min": float(np.min(magnitudes)),
        "quat_mag_max": float(np.max(magnitudes)),
        "samples": len(df),
    }

    return stats


def check_sampling_gaps(df: pd.DataFrame, expected_rate: float = None,
                        label: str = "") -> dict:
    """
    Check for gaps in the time series that exceed expected sample interval.

    Parameters
    ----------
    df : pd.DataFrame
        Single-sensor DataFrame with 'elapsed_sec' column.
    expected_rate : float
        Expected sampling rate in Hz.
    label : str
        Label for logging.

    Returns
    -------
    dict
        Gap analysis statistics.
    """
    if expected_rate is None:
        expected_rate = config.IMU_SAMPLE_RATE

    dt = np.diff(df["elapsed_sec"].values)
    expected_dt = 1.0 / expected_rate

    stats = {
        "label": label,
        "expected_dt_ms": expected_dt * 1000,
        "mean_dt_ms": float(np.mean(dt) * 1000),
        "std_dt_ms": float(np.std(dt) * 1000),
        "max_dt_ms": float(np.max(dt) * 1000),
        "min_dt_ms": float(np.min(dt) * 1000),
        "actual_rate_hz": float(1.0 / np.mean(dt)) if np.mean(dt) > 0 else 0,
        "n_large_gaps": int(np.sum(dt > 3 * expected_dt)),
        "duration_sec": float(df["elapsed_sec"].iloc[-1] - df["elapsed_sec"].iloc[0]),
    }

    return stats


def load_trial_imu(
    trial: "config.TrialInfo",
    thoracic_mac: Optional[str] = None,
    pelvic_mac: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Full pipeline: load, split, add elapsed time, validate.

    Parameters
    ----------
    trial : TrialInfo
        Trial configuration object.
    thoracic_mac : str, optional
        Override thoracic sensor MAC; defaults to ``config.THORACIC_MAC``.
    pelvic_mac : str, optional
        Override pelvic sensor MAC; defaults to ``config.PELVIC_MAC``.

    Returns
    -------
    thoracic : pd.DataFrame
        Thoracic sensor data with 'elapsed_sec'.
    pelvic : pd.DataFrame
        Pelvic sensor data with 'elapsed_sec'.
    validation : dict
        Data quality report.
    """
    print(f"  [IMU] Loading {trial.label}: {trial.imu_path}")

    # Parse
    raw = parse_imu_file(trial.imu_path)
    thoracic, pelvic = split_sensors(raw, thoracic_mac=thoracic_mac, pelvic_mac=pelvic_mac)

    # Add elapsed time
    thoracic = add_elapsed_time(thoracic)
    pelvic = add_elapsed_time(pelvic)

    # Validate
    quat_t = validate_quaternions(thoracic, f"{trial.label}_thoracic")
    quat_p = validate_quaternions(pelvic, f"{trial.label}_pelvic")
    gaps_t = check_sampling_gaps(thoracic, label=f"{trial.label}_thoracic")
    gaps_p = check_sampling_gaps(pelvic, label=f"{trial.label}_pelvic")

    validation = {
        "trial": trial.label,
        "thoracic_samples": len(thoracic),
        "pelvic_samples": len(pelvic),
        "thoracic_duration_sec": gaps_t["duration_sec"],
        "pelvic_duration_sec": gaps_p["duration_sec"],
        "thoracic_rate_hz": gaps_t["actual_rate_hz"],
        "pelvic_rate_hz": gaps_p["actual_rate_hz"],
        "thoracic_quat_mag_mean": quat_t["quat_mag_mean"],
        "pelvic_quat_mag_mean": quat_p["quat_mag_mean"],
        "thoracic_large_gaps": gaps_t["n_large_gaps"],
        "pelvic_large_gaps": gaps_p["n_large_gaps"],
    }

    print(f"         Thoracic: {len(thoracic)} samples, "
          f"{gaps_t['duration_sec']:.1f}s, {gaps_t['actual_rate_hz']:.1f} Hz")
    print(f"         Pelvic:   {len(pelvic)} samples, "
          f"{gaps_p['duration_sec']:.1f}s, {gaps_p['actual_rate_hz']:.1f} Hz")

    return thoracic, pelvic, validation
