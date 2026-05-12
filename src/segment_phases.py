"""
segment_phases.py — Automatic segmentation of the four-phase manual-lifting
protocol from trunk flexion angle time series.

Protocol structure (one trial)
-------------------------------
  [static_start] → jump_1 → jump_2
  → [squat_noload]   : safe knee-bend squat, no external load
  → [bend_noload]    : unsafe forward stoop,  no external load
  → [squat_loaded]   : safe squat lifting Weight-1 (10 kg, ~10 cm height)
  → [bend_loaded]    : unsafe stoop  lifting Weight-2 (10 kg, from floor)
  → jump_3 → jump_4 → [static_end]

Segmentation algorithm
----------------------
1.  Load the pre-extracted video angle CSV (mediapipe or yolo) for the trial.
2.  Run ``scipy.signal.find_peaks`` on the trunk-flexion time series using:
      * minimum peak height  : ``MIN_PEAK_HEIGHT_DEG``   (default 10°)
      * minimum inter-peak gap: ``MIN_PEAK_DISTANCE_SEC`` (default 2 s)
      * minimum prominence   : ``MIN_PEAK_PROMINENCE_DEG`` (default 8°)
3.  Expect exactly 4 peaks (one per activity phase).  QC handling:
      * < 4 peaks → label as many as found in temporal order; flag.
      * > 4 peaks → retain the 4 most prominent; flag.
4.  Determine phase onset / offset as the nearest frame below
    ``ONSET_THRESHOLD_DEG`` (default 5°) flanking each peak.
    If consecutive phases share the same low-angle valley, the valley
    minimum is used as both the offset of phase N and the onset of phase N+1.
5.  Assign fixed labels in temporal order:
      squat_noload → bend_noload → squat_loaded → bend_loaded.
6.  Save per-trial ``phase_labels.csv`` alongside the input CSV.
7.  Return an aggregate manifest DataFrame for downstream analysis.

Output columns (phase_labels.csv)
----------------------------------
  phase_id        int   1–4
  label           str   squat_noload | bend_noload | squat_loaded | bend_loaded
  description     str   human-readable activity description
  onset_sec       float onset time (seconds from start of video recording)
  peak_sec        float time of peak trunk flexion
  offset_sec      float offset time
  peak_angle_deg  float peak trunk flexion angle (degrees)
  onset_frame     int   frame index of onset
  peak_frame      int   frame index of peak
  offset_frame    int   frame index of offset
  duration_sec    float offset_sec − onset_sec
  qc_notes        str   pipe-separated QC warnings for this phase ('' if none)
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import detrend, find_peaks

from . import config
from .imu_parser import add_elapsed_time, parse_imu_file, split_sensors
from .imu_angles import compute_all_methods

logger = logging.getLogger(__name__)

# ── Phase metadata ─────────────────────────────────────────────────────────────

PHASE_LABELS: List[str] = [
    "squat_noload",
    "bend_noload",
    "squat_loaded",
    "bend_loaded",
]

PHASE_DESCRIPTIONS: Dict[str, str] = {
    "squat_noload": "Safe squat technique (knee-bend), no external load",
    "bend_noload":  "Unsafe forward stoop (lumbar-flexion), no external load",
    "squat_loaded": "Safe squat technique lifting Weight-1 (10 kg, ~10 cm height)",
    "bend_loaded":  "Unsafe forward stoop lifting Weight-2 (10 kg, from floor)",
}

# ── Detection thresholds ───────────────────────────────────────────────────────
#
# These were calibrated on the Participant-01/T6/Trial-1 signal:
#   safe-squat peak ≈ 35°, unsafe-bend peak ≈ 106°.
# Jump artefacts in the video angle signal are < 6° and are therefore
# suppressed by MIN_PEAK_HEIGHT_DEG = 10°.

MIN_PEAK_HEIGHT_DEG    = 10.0   # degrees — minimum peak height to be a phase
MIN_PEAK_DISTANCE_SEC  =  2.0   # seconds — minimum gap between consecutive peaks
MIN_PEAK_PROMINENCE_DEG =  8.0  # degrees — peak must rise ≥ this above its base
ONSET_THRESHOLD_DEG    =  5.0   # degrees — angle below which a phase is considered "off"
MIN_PHASE_DURATION_SEC =  0.5   # seconds — phases shorter than this are flagged

# ── Regex for dataset traversal ───────────────────────────────────────────────
_PARTICIPANT_RE = re.compile(r"^Participant-\d+$", re.IGNORECASE)
_TRIAL_RE       = re.compile(r"^Trial-(\d+)$",     re.IGNORECASE)


# ══════════════════════════════════════════════════════════════════════════════
# Core algorithm
# ══════════════════════════════════════════════════════════════════════════════

def detect_phases(
    times: np.ndarray,
    angles: np.ndarray,
    min_peak_height: float    = MIN_PEAK_HEIGHT_DEG,
    min_distance_sec: float   = MIN_PEAK_DISTANCE_SEC,
    min_prominence: float     = MIN_PEAK_PROMINENCE_DEG,
    onset_threshold: float    = ONSET_THRESHOLD_DEG,
    min_phase_duration: float = MIN_PHASE_DURATION_SEC,
    correct_missing_first_peak: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Detect and label the four movement phases from a trunk-flexion signal.

    Parameters
    ----------
    times : np.ndarray, shape (N,)
        Timestamps in seconds (monotonically increasing).
    angles : np.ndarray, shape (N,)
        Trunk flexion angles in degrees (≥ 0).
    min_peak_height : float
        Minimum peak height in degrees.
    min_distance_sec : float
        Minimum time separation between peaks (seconds).
    min_prominence : float
        Minimum peak prominence (degrees).
    onset_threshold : float
        Angle (degrees) below which the phase onset/offset is defined.
    min_phase_duration : float
        Minimum acceptable phase duration (seconds); shorter phases are flagged.
    correct_missing_first_peak : bool
        When True and exactly 3 peaks are found, assume the first phase
        (squat_noload) was not detected and assign labels [bend_noload,
        squat_loaded, bend_loaded] instead of [squat_noload, bend_noload,
        squat_loaded].  Set True for video-based segmentation where visual
        inspection confirmed this pattern across all affected trials.

    Returns
    -------
    phases_df : pd.DataFrame
        One row per detected phase.  Empty DataFrame if detection fails.
    qc_notes : list of str
        Quality-control warnings (empty list if all checks pass).
    """
    qc_notes: List[str] = []

    if len(times) < 10:
        qc_notes.append("signal_too_short")
        return pd.DataFrame(), qc_notes

    fps = 1.0 / np.median(np.diff(times))
    min_dist_frames = max(1, int(min_distance_sec * fps))

    # ── 1. Find candidate peaks ───────────────────────────────────────────────
    peak_indices, props = find_peaks(
        angles,
        height=min_peak_height,
        distance=min_dist_frames,
        prominence=min_prominence,
    )

    n_found = len(peak_indices)

    if n_found == 0:
        qc_notes.append("no_peaks_detected")
        return pd.DataFrame(), qc_notes

    # ── 2. QC: enforce exactly 4 peaks ───────────────────────────────────────
    if n_found != 4:
        qc_notes.append(f"expected_4_peaks_got_{n_found}")
        if n_found > 4:
            # Keep the 4 most prominent peaks, sorted chronologically
            prominences = props["prominences"]
            top4 = np.sort(np.argsort(prominences)[-4:])
            peak_indices = peak_indices[top4]
            qc_notes.append("retained_4_most_prominent_peaks")
        # If < 4 found, proceed with however many we have

    # ── 3. Compute phase boundaries ───────────────────────────────────────────
    rows: List[dict] = []
    n_phases = len(peak_indices)

    # Label assignment: when exactly 3 peaks are found and
    # correct_missing_first_peak is enabled, the squat_noload peak was
    # suppressed below the detection threshold (visually confirmed for all
    # affected video trials).  Shift labels forward by one position so the
    # three detected peaks receive [bend_noload, squat_loaded, bend_loaded].
    if n_phases == 3 and correct_missing_first_peak:
        labels = PHASE_LABELS[1:]
        qc_notes.append("first_peak_missing_labels_corrected")
    else:
        labels = PHASE_LABELS[:n_phases]

    for i, (peak_idx, label) in enumerate(zip(peak_indices, labels)):
        phase_qc: List[str] = []

        # Onset: scan backwards from peak for last sample below threshold
        onset_idx = _find_onset(angles, peak_idx, onset_threshold)

        # Offset: scan forwards from peak for first sample below threshold
        offset_idx = _find_offset(angles, peak_idx, onset_threshold)

        # ── Overlap resolution ───────────────────────────────────────────────
        # If this phase's onset overlaps with the previous phase's offset,
        # use the valley minimum between the two peaks as the shared boundary.
        if rows:
            prev_offset_idx = rows[-1]["offset_frame"]
            if onset_idx <= prev_offset_idx:
                prev_peak_idx = rows[-1]["peak_frame"]
                valley_slice = angles[prev_peak_idx:peak_idx + 1]
                valley_rel   = int(np.argmin(valley_slice))
                valley_idx   = prev_peak_idx + valley_rel
                # Update previous phase's offset
                rows[-1]["offset_frame"] = valley_idx
                rows[-1]["offset_sec"]   = float(times[valley_idx])
                rows[-1]["duration_sec"] = float(
                    times[valley_idx] - times[rows[-1]["onset_frame"]]
                )
                rows[-1]["qc_notes"] = _append_qc(
                    rows[-1]["qc_notes"], "offset_set_to_valley"
                )
                onset_idx = valley_idx
                phase_qc.append("onset_set_to_valley")

        duration = float(times[offset_idx] - times[onset_idx])
        if duration < min_phase_duration:
            phase_qc.append(f"short_phase_{duration:.2f}s")

        rows.append({
            "phase_id":       i + 1,
            "label":          label,
            "description":    PHASE_DESCRIPTIONS.get(label, ""),
            "onset_sec":      float(times[onset_idx]),
            "peak_sec":       float(times[peak_idx]),
            "offset_sec":     float(times[offset_idx]),
            "peak_angle_deg": float(angles[peak_idx]),
            "onset_frame":    int(onset_idx),
            "peak_frame":     int(peak_idx),
            "offset_frame":   int(offset_idx),
            "duration_sec":   duration,
            "qc_notes":       " | ".join(phase_qc),
        })

    phases_df = pd.DataFrame(rows)
    return phases_df, qc_notes


# ── Boundary helpers ──────────────────────────────────────────────────────────

def _find_onset(angles: np.ndarray, peak_idx: int, threshold: float) -> int:
    """Scan backwards from peak_idx; return last frame below threshold."""
    for j in range(peak_idx, -1, -1):
        if angles[j] < threshold:
            return j
    return 0  # fallback: start of signal


def _find_offset(angles: np.ndarray, peak_idx: int, threshold: float) -> int:
    """Scan forwards from peak_idx; return first frame below threshold."""
    for j in range(peak_idx, len(angles)):
        if angles[j] < threshold:
            return j
    return len(angles) - 1  # fallback: end of signal


def _append_qc(existing: str, note: str) -> str:
    """Append a QC note string, pipe-separated."""
    return f"{existing} | {note}" if existing else note


# ══════════════════════════════════════════════════════════════════════════════
# Trial-level interface
# ══════════════════════════════════════════════════════════════════════════════

def segment_trial(
    trial_dir: str,
    pose_estimator: str = "mediapipe",
    save_csv: bool = True,
    **detect_kwargs,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Segment a single trial directory into its four activity phases.

    Loads ``{pose_estimator}_angles.csv`` from *trial_dir*, runs phase
    detection, and optionally saves ``phase_labels.csv`` in the same folder.

    Parameters
    ----------
    trial_dir : str or Path
        Absolute path to e.g. ``data/Participant-01/T6/Trial-1/``.
    pose_estimator : str
        ``"mediapipe"`` or ``"yolo"``.  Controls which angle CSV is read.
    save_csv : bool
        If True, write ``phase_labels.csv`` to *trial_dir*.
    **detect_kwargs
        Forwarded to :func:`detect_phases` (override default thresholds).

    Returns
    -------
    phases_df : pd.DataFrame
        Detection results (empty on failure).
    qc_notes : list of str
        Trial-level and phase-level QC warnings.
    """
    trial_dir = Path(trial_dir)
    csv_path  = trial_dir / f"{pose_estimator}_angles.csv"

    if not csv_path.exists():
        return pd.DataFrame(), [f"missing_{pose_estimator}_csv"]

    df     = pd.read_csv(csv_path)
    times  = df["timestamp_seconds"].values
    angles = df["trunk_angle_degrees"].values

    phases_df, qc_notes = detect_phases(
        times, angles,
        correct_missing_first_peak=True,
        **detect_kwargs,
    )

    if save_csv and not phases_df.empty:
        out_path = trial_dir / "phase_labels.csv"
        phases_df.to_csv(out_path, index=False)
        logger.debug("Saved %s", out_path)

    return phases_df, qc_notes


def load_phase_labels(trial_dir: str) -> pd.DataFrame:
    """
    Load a previously saved ``phase_labels.csv`` for a trial.

    Returns an empty DataFrame if the file does not exist.
    """
    path = Path(trial_dir) / "phase_labels.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def segment_trial_imu(
    trial_dir: str,
    imu_method: str = "thoracic_euler_anglex",
    save_csv: bool = True,
    **detect_kwargs,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Segment a single trial using the IMU-derived trunk angle — no video needed.

    Loads ``data_0.txt`` from *trial_dir*, computes the requested angle method
    (default: ``thoracic_euler_anglex``, T9 best method, r=0.93), and runs the
    same peak-detection algorithm as :func:`segment_trial`.  Saves output as
    ``phase_labels_imu.csv`` to keep it distinct from the video-based labels.

    Parameters
    ----------
    trial_dir : str or Path
        Absolute path to e.g. ``data/Participant-01/T9/Trial-1/``.
    imu_method : str
        Column produced by :func:`~src.imu_angles.compute_all_methods`.
        Use ``"thoracic_euler_anglex"`` for T9 (r=0.93 vs video, best method).
    save_csv : bool
        If True, write ``phase_labels_imu.csv`` alongside existing labels.
    **detect_kwargs
        Forwarded to :func:`detect_phases` (override detection thresholds).

    Returns
    -------
    phases_df : pd.DataFrame
        Detection results (empty on failure).
    qc_notes : list of str
        Trial-level and phase-level QC warnings.
    """
    trial_dir = Path(trial_dir)
    imu_file  = trial_dir / "data_0.txt"

    if not imu_file.exists():
        return pd.DataFrame(), ["missing_imu_file"]

    try:
        raw_df     = parse_imu_file(str(imu_file))
        t_df, p_df = split_sensors(raw_df)
        t_df       = add_elapsed_time(t_df)
        p_df       = add_elapsed_time(p_df)
        imu_angles = compute_all_methods(t_df, p_df, trial_label=trial_dir.name)
    except Exception as exc:
        return pd.DataFrame(), [f"imu_parse_failed:{exc}"]

    if imu_method not in imu_angles.columns:
        return pd.DataFrame(), [f"missing_method_{imu_method}"]

    signal = imu_angles[imu_method].values
    if np.all(np.isnan(signal)):
        return pd.DataFrame(), [f"all_nan_{imu_method}"]

    times = imu_angles["elapsed_sec"].values

    # Remove linear drift from the IMU angle signal before peak detection.
    # Without detrending, gyroscope integration drift causes a baseline wander
    # that suppresses or inflates peaks relative to the height/prominence thresholds,
    # reducing 4-phase detection from ~76% to 93% of trials across all placements.
    signal = detrend(signal)

    phases_df, qc_notes = detect_phases(
        times, signal,
        correct_missing_first_peak=True,
        **detect_kwargs,
    )

    if save_csv and not phases_df.empty:
        out_path = trial_dir / "phase_labels_imu.csv"
        phases_df.to_csv(out_path, index=False)
        logger.debug("Saved %s", out_path)

    return phases_df, qc_notes


def load_phase_labels_imu(trial_dir: str) -> pd.DataFrame:
    """Load a previously saved ``phase_labels_imu.csv`` for a trial."""
    path = Path(trial_dir) / "phase_labels_imu.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def compare_segmentation_sources(trial_dir: str) -> Optional[pd.DataFrame]:
    """
    Compare video-based and IMU-based phase boundaries for one trial.

    Loads both ``phase_labels.csv`` and ``phase_labels_imu.csv`` and computes
    absolute timing differences per phase boundary (onset, peak, offset).

    Returns None if either file is missing or phase counts differ.
    Returns a DataFrame with columns:
        label, onset_diff_s, peak_diff_s, offset_diff_s, duration_diff_s
    """
    vid = load_phase_labels(trial_dir)
    imu = load_phase_labels_imu(trial_dir)

    if vid.empty or imu.empty:
        return None
    if len(vid) != len(imu):
        return None

    rows = []
    for (_, v_row), (_, i_row) in zip(vid.iterrows(), imu.iterrows()):
        rows.append({
            "label":           v_row["label"],
            "onset_diff_s":    abs(float(i_row["onset_sec"])  - float(v_row["onset_sec"])),
            "peak_diff_s":     abs(float(i_row["peak_sec"])   - float(v_row["peak_sec"])),
            "offset_diff_s":   abs(float(i_row["offset_sec"]) - float(v_row["offset_sec"])),
            "duration_diff_s": abs(float(i_row["duration_sec"]) - float(v_row["duration_sec"])),
        })
    return pd.DataFrame(rows)


def extract_phase_signal(
    video_df: pd.DataFrame,
    phase_row: pd.Series,
) -> pd.DataFrame:
    """
    Slice the video-angle DataFrame to the frames belonging to one phase.

    Parameters
    ----------
    video_df : pd.DataFrame
        Full trial video angle DataFrame
        (columns: ``frame_number``, ``timestamp_seconds``, ``trunk_angle_degrees``).
    phase_row : pd.Series
        A single row from a ``phase_labels.csv`` DataFrame.

    Returns
    -------
    pd.DataFrame
        Subset of *video_df* between onset and offset frames (inclusive).
    """
    onset  = int(phase_row["onset_frame"])
    offset = int(phase_row["offset_frame"])
    return video_df.iloc[onset : offset + 1].copy().reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Batch interface
# ══════════════════════════════════════════════════════════════════════════════

def segment_all_trials(
    data_root: Optional[str] = None,
    placements: Optional[List[str]] = None,
    pose_estimator: str = "mediapipe",
    save_csv: bool = True,
    **detect_kwargs,
) -> pd.DataFrame:
    """
    Segment every trial in the dataset and return an aggregate manifest.

    Walks ``data_root`` for all ``Participant-XX / T{1,6,9} / Trial-N``
    directories, runs :func:`segment_trial` on each, and collects results
    into a single DataFrame.

    Parameters
    ----------
    data_root : str, optional
        Root data directory.  Defaults to ``config.DATA_ROOT``.
    placements : list of str, optional
        Placement codes to include.  Defaults to ``config.PLACEMENTS``.
    pose_estimator : str
        ``"mediapipe"`` or ``"yolo"``.
    save_csv : bool
        If True, write per-trial ``phase_labels.csv`` files.
    **detect_kwargs
        Forwarded to :func:`detect_phases`.

    Returns
    -------
    pd.DataFrame
        Aggregate manifest with columns:
        ``participant_id``, ``placement``, ``trial_num``,
        ``trial_qc``, ``phase_id``, ``label``, ``description``,
        ``onset_sec``, ``peak_sec``, ``offset_sec``,
        ``peak_angle_deg``, ``onset_frame``, ``peak_frame``,
        ``offset_frame``, ``duration_sec``, ``phase_qc``.
        Returns empty DataFrame if no trials found.
    """
    root              = Path(data_root or config.DATA_ROOT)
    allowed_placements = set(placements or config.PLACEMENTS)

    all_rows: List[dict] = []
    n_trials   = 0
    n_success  = 0
    n_warn     = 0
    n_fail     = 0

    for p_dir in sorted(root.iterdir()):
        if not p_dir.is_dir() or not _PARTICIPANT_RE.match(p_dir.name):
            continue
        participant_id = p_dir.name

        for pl_dir in sorted(p_dir.iterdir()):
            if not pl_dir.is_dir() or pl_dir.name not in allowed_placements:
                continue
            placement = pl_dir.name

            for trial_dir in sorted(pl_dir.iterdir()):
                m = _TRIAL_RE.match(trial_dir.name)
                if not m:
                    continue
                trial_num = int(m.group(1))
                n_trials += 1

                phases_df, qc_notes = segment_trial(
                    str(trial_dir),
                    pose_estimator=pose_estimator,
                    save_csv=save_csv,
                    **detect_kwargs,
                )

                trial_qc_str = " | ".join(qc_notes)
                tag = f"{participant_id}/{placement}/Trial-{trial_num}"

                if phases_df.empty:
                    logger.warning("%s: segmentation failed — %s", tag, trial_qc_str)
                    n_fail += 1
                    all_rows.append(_make_failed_row(
                        participant_id, placement, trial_num, trial_qc_str
                    ))
                    continue

                if qc_notes:
                    logger.warning("%s: QC flags — %s", tag, trial_qc_str)
                    n_warn += 1
                else:
                    n_success += 1

                for _, phase_row in phases_df.iterrows():
                    all_rows.append({
                        "participant_id":  participant_id,
                        "placement":       placement,
                        "trial_num":       trial_num,
                        "trial_qc":        trial_qc_str,
                        "phase_id":        int(phase_row["phase_id"]),
                        "label":           phase_row["label"],
                        "description":     phase_row["description"],
                        "onset_sec":       phase_row["onset_sec"],
                        "peak_sec":        phase_row["peak_sec"],
                        "offset_sec":      phase_row["offset_sec"],
                        "peak_angle_deg":  phase_row["peak_angle_deg"],
                        "onset_frame":     int(phase_row["onset_frame"]),
                        "peak_frame":      int(phase_row["peak_frame"]),
                        "offset_frame":    int(phase_row["offset_frame"]),
                        "duration_sec":    phase_row["duration_sec"],
                        "phase_qc":        phase_row.get("qc_notes", ""),
                    })

    logger.info(
        "Segmentation complete: %d trials total — "
        "%d clean, %d with QC warnings, %d failed.",
        n_trials, n_success, n_warn, n_fail,
    )

    if not all_rows:
        return pd.DataFrame()

    return pd.DataFrame(all_rows)


def segment_all_trials_imu(
    data_root: Optional[str] = None,
    placements: Optional[List[str]] = None,
    imu_method: str = "thoracic_euler_anglex",
    save_csv: bool = True,
    **detect_kwargs,
) -> pd.DataFrame:
    """
    IMU-based segmentation for every trial — fully video-free batch run.

    Mirrors :func:`segment_all_trials` but uses :func:`segment_trial_imu`
    instead of the video-angle pipeline.  Results are saved as
    ``phase_labels_imu.csv`` in each trial directory.

    Returns the same aggregate manifest schema as :func:`segment_all_trials`.
    """
    root               = Path(data_root or config.DATA_ROOT)
    allowed_placements = set(placements or config.PLACEMENTS)

    all_rows: List[dict] = []
    n_trials = n_success = n_warn = n_fail = 0

    for p_dir in sorted(root.iterdir()):
        if not p_dir.is_dir() or not _PARTICIPANT_RE.match(p_dir.name):
            continue
        participant_id = p_dir.name

        for pl_dir in sorted(p_dir.iterdir()):
            if not pl_dir.is_dir() or pl_dir.name not in allowed_placements:
                continue
            placement = pl_dir.name

            for trial_dir in sorted(pl_dir.iterdir()):
                m = _TRIAL_RE.match(trial_dir.name)
                if not m:
                    continue
                trial_num = int(m.group(1))
                n_trials += 1

                phases_df, qc_notes = segment_trial_imu(
                    str(trial_dir),
                    imu_method=imu_method,
                    save_csv=save_csv,
                    **detect_kwargs,
                )

                trial_qc_str = " | ".join(qc_notes)
                tag = f"{participant_id}/{placement}/Trial-{trial_num}"

                if phases_df.empty:
                    logger.warning("%s: IMU segmentation failed — %s", tag, trial_qc_str)
                    n_fail += 1
                    all_rows.append(_make_failed_row(
                        participant_id, placement, trial_num, trial_qc_str
                    ))
                    continue

                if qc_notes:
                    logger.warning("%s: QC flags — %s", tag, trial_qc_str)
                    n_warn += 1
                else:
                    n_success += 1

                for _, phase_row in phases_df.iterrows():
                    all_rows.append({
                        "participant_id":  participant_id,
                        "placement":       placement,
                        "trial_num":       trial_num,
                        "trial_qc":        trial_qc_str,
                        "phase_id":        int(phase_row["phase_id"]),
                        "label":           phase_row["label"],
                        "description":     phase_row["description"],
                        "onset_sec":       phase_row["onset_sec"],
                        "peak_sec":        phase_row["peak_sec"],
                        "offset_sec":      phase_row["offset_sec"],
                        "peak_angle_deg":  phase_row["peak_angle_deg"],
                        "onset_frame":     int(phase_row["onset_frame"]),
                        "peak_frame":      int(phase_row["peak_frame"]),
                        "offset_frame":    int(phase_row["offset_frame"]),
                        "duration_sec":    phase_row["duration_sec"],
                        "phase_qc":        phase_row.get("qc_notes", ""),
                    })

    logger.info(
        "IMU segmentation complete: %d trials — %d clean, %d QC warnings, %d failed.",
        n_trials, n_success, n_warn, n_fail,
    )

    return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()


def _make_failed_row(
    participant_id: str, placement: str, trial_num: int, trial_qc: str
) -> dict:
    """Return a placeholder row for a trial where segmentation failed."""
    return {
        "participant_id": participant_id,
        "placement":      placement,
        "trial_num":      trial_num,
        "trial_qc":       trial_qc,
        "phase_id":       None,
        "label":          None,
        "description":    None,
        "onset_sec":      None,
        "peak_sec":       None,
        "offset_sec":     None,
        "peak_angle_deg": None,
        "onset_frame":    None,
        "peak_frame":     None,
        "offset_frame":   None,
        "duration_sec":   None,
        "phase_qc":       None,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Aggregate summary helpers
# ══════════════════════════════════════════════════════════════════════════════

def summarise_by_phase(manifest: pd.DataFrame) -> pd.DataFrame:
    """
    Compute group-level descriptive statistics of peak angles and durations.

    Groups by (placement, label) and returns mean ± std of
    ``peak_angle_deg`` and ``duration_sec``.

    Parameters
    ----------
    manifest : pd.DataFrame
        Output of :func:`segment_all_trials`.

    Returns
    -------
    pd.DataFrame
        Summary table with columns:
        placement, label, n_trials,
        peak_angle_mean, peak_angle_std,
        duration_mean,   duration_std.
    """
    valid = manifest.dropna(subset=["peak_angle_deg"])
    if valid.empty:
        return pd.DataFrame()

    grp = valid.groupby(["placement", "label"])
    summary = grp.agg(
        n_trials       = ("peak_angle_deg", "count"),
        peak_angle_mean = ("peak_angle_deg", "mean"),
        peak_angle_std  = ("peak_angle_deg", "std"),
        duration_mean   = ("duration_sec",   "mean"),
        duration_std    = ("duration_sec",   "std"),
    ).reset_index()

    # Re-order labels into protocol order
    label_order = {lbl: i for i, lbl in enumerate(PHASE_LABELS)}
    summary["_order"] = summary["label"].map(label_order).fillna(99).astype(int)
    summary = summary.sort_values(["placement", "_order"]).drop(columns="_order")
    summary = summary.reset_index(drop=True)
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

def _cli() -> None:
    """Run phase segmentation on the full dataset from the command line.

    Usage::

        python -m src.segment_phases [--data-root PATH] [--estimator mediapipe|yolo]
                                     [--no-save] [--output manifest.csv]
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Segment 4-phase manual-lifting protocol from trunk angle CSVs."
    )
    parser.add_argument("--data-root",  default=None,
                        help="Override data root directory.")
    parser.add_argument("--estimator",  default="mediapipe",
                        choices=["mediapipe", "yolo"],
                        help="Video pose estimator to use for segmentation.")
    parser.add_argument("--no-save",    action="store_true",
                        help="Do not write per-trial phase_labels.csv files.")
    parser.add_argument("--output",     default=None,
                        help="Path for aggregate manifest CSV output.")
    parser.add_argument("--min-height", type=float, default=MIN_PEAK_HEIGHT_DEG,
                        help=f"Minimum peak height (°). Default: {MIN_PEAK_HEIGHT_DEG}")
    parser.add_argument("--min-dist",   type=float, default=MIN_PEAK_DISTANCE_SEC,
                        help=f"Minimum inter-peak distance (s). Default: {MIN_PEAK_DISTANCE_SEC}")
    parser.add_argument("--prominence", type=float, default=MIN_PEAK_PROMINENCE_DEG,
                        help=f"Minimum prominence (°). Default: {MIN_PEAK_PROMINENCE_DEG}")
    parser.add_argument("--threshold",  type=float, default=ONSET_THRESHOLD_DEG,
                        help=f"Onset/offset angle threshold (°). Default: {ONSET_THRESHOLD_DEG}")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )

    manifest = segment_all_trials(
        data_root      = args.data_root,
        pose_estimator = args.estimator,
        save_csv       = not args.no_save,
        min_peak_height    = args.min_height,
        min_distance_sec   = args.min_dist,
        min_prominence     = args.prominence,
        onset_threshold    = args.threshold,
    )

    if manifest.empty:
        logger.error("No results produced — check data root and CSV availability.")
        return

    summary = summarise_by_phase(manifest)
    print("\n=== Phase summary (mean ± std across participants and trials) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(out, index=False)
        logger.info("Aggregate manifest saved: %s (%d rows)", out, len(manifest))
    else:
        # Default output next to data root
        default_out = Path(config.PROJECT_ROOT) / "results" / "phase_manifest.csv"
        default_out.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(default_out, index=False)
        logger.info("Aggregate manifest saved: %s (%d rows)", default_out, len(manifest))


if __name__ == "__main__":
    _cli()
