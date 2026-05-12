"""
config.py — Central configuration for the Pilot Study Analysis pipeline.

All paths, sensor identifiers, trial mappings, and processing parameters
are defined here. Paths point to data in the testing/2026-02-05/ directory.
"""

import os
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ─── Root paths ───────────────────────────────────────────────────────────────

# Workspace root (Data Collection folder)
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Project root (28-Apr-26/)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Data root candidates — resolved at runtime, can be overridden from CLI
DEFAULT_DATA_ROOT_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "data"),               # multi-participant (current project)
    os.path.join(WORKSPACE_ROOT, "28-March-26/data"), # single-participant fallback
]


def _pick_default_data_root() -> str:
    """Select the first existing default data root, or fallback to candidate[0]."""
    for candidate in DEFAULT_DATA_ROOT_CANDIDATES:
        if os.path.isdir(candidate):
            return candidate
    return DEFAULT_DATA_ROOT_CANDIDATES[0]


DATA_ROOT = _pick_default_data_root()

# Output base roots
BASE_RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results")
RUNS_ROOT = os.path.join(BASE_RESULTS_ROOT, "runs")

# Batch pipeline output roots — aliased to the unified runs root so that
# single-participant and batch runs both land under results/runs/.
BATCH_OUTPUT_ROOT = BASE_RESULTS_ROOT   # kept for backward-compat
BATCH_RUNS_ROOT   = RUNS_ROOT           # kept for backward-compat
ACTIVE_RUN_ID = None

# Active run root (legacy flat path by default until initialized)
RESULTS_ROOT = BASE_RESULTS_ROOT

# Sub-directories for results
VIDEO_ANGLES_DIR = os.path.join(RESULTS_ROOT, "video_angles")
IMU_ANGLES_DIR = os.path.join(RESULTS_ROOT, "imu_angles")
ALIGNED_DIR = os.path.join(RESULTS_ROOT, "aligned")
FIGURES_DIR = os.path.join(RESULTS_ROOT, "figures")
SUMMARY_DIR = os.path.join(RESULTS_ROOT, "summary")
BLAND_ALTMAN_DIR = os.path.join(RESULTS_ROOT, "bland_altman")

# LaTeX report directories
REPORT_DIR = os.path.join(PROJECT_ROOT, "report")
REPORT_FIGURES_DIR = os.path.join(REPORT_DIR, "figures")
REPORT_SECTIONS_DIR = os.path.join(REPORT_DIR, "sections")


def generate_run_id() -> str:
    """Return date-first, collision-safe run id."""
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def _refresh_output_dirs() -> None:
    """Recompute derived output directory paths from RESULTS_ROOT."""
    global VIDEO_ANGLES_DIR, IMU_ANGLES_DIR, ALIGNED_DIR
    global FIGURES_DIR, SUMMARY_DIR, BLAND_ALTMAN_DIR

    VIDEO_ANGLES_DIR = os.path.join(RESULTS_ROOT, "video_angles")
    IMU_ANGLES_DIR = os.path.join(RESULTS_ROOT, "imu_angles")
    ALIGNED_DIR = os.path.join(RESULTS_ROOT, "aligned")
    FIGURES_DIR = os.path.join(RESULTS_ROOT, "figures")
    SUMMARY_DIR = os.path.join(RESULTS_ROOT, "summary")
    BLAND_ALTMAN_DIR = os.path.join(RESULTS_ROOT, "bland_altman")


def resolve_data_root(data_root: str = None) -> str:
    """
    Resolve a data root override.

    Accepts absolute paths, workspace-relative paths, or falls back to defaults.
    """
    if not data_root:
        return _pick_default_data_root()

    if os.path.isabs(data_root):
        return os.path.abspath(data_root)

    return os.path.abspath(os.path.join(WORKSPACE_ROOT, data_root))


def set_data_root(data_root: str = None) -> str:
    """Set and return the active data root."""
    global DATA_ROOT
    DATA_ROOT = resolve_data_root(data_root)
    return DATA_ROOT


def initialize_run_output(run_id: str = None, use_legacy_flat_results: bool = False) -> str:
    """
    Initialize active output paths for this run.

    Parameters
    ----------
    run_id : str
        Run identifier; if None, generated as YYYY-MM-DD_HHMMSS.
    use_legacy_flat_results : bool
        If True, write into BASE_RESULTS_ROOT directly.
    """
    global ACTIVE_RUN_ID, RESULTS_ROOT

    if use_legacy_flat_results:
        ACTIVE_RUN_ID = None
        RESULTS_ROOT = BASE_RESULTS_ROOT
    else:
        ACTIVE_RUN_ID = run_id or generate_run_id()
        RESULTS_ROOT = os.path.join(RUNS_ROOT, ACTIVE_RUN_ID)

    _refresh_output_dirs()
    return RESULTS_ROOT


def ensure_dirs():
    """Create all output directories if they don't exist."""
    for d in [
        VIDEO_ANGLES_DIR, IMU_ANGLES_DIR, ALIGNED_DIR,
        FIGURES_DIR, SUMMARY_DIR, BLAND_ALTMAN_DIR,
        REPORT_DIR, REPORT_FIGURES_DIR, REPORT_SECTIONS_DIR,
    ]:
        os.makedirs(d, exist_ok=True)


# ─── Sensor identifiers ──────────────────────────────────────────────────────

# WitMotion BWT901CL sensors — identified by Bluetooth MAC address in DeviceName
# IMU6 = 00:0C:BF:0A:64:29 → thoracic region (placement varies: T1 / T6 / T9)
# IMU7 = 00:0C:BF:11:51:2B → pelvic region (always L5/S1) — constant across all participants
THORACIC_MAC = "HC-06(00:0C:BF:0A:64:29)"   # IMU-6 — placed at T1/T6/T9
PELVIC_MAC   = "HC-06(00:0C:BF:11:51:2B)"   # IMU-7 — always at L5/S1

# Thoracic placement levels
PLACEMENTS: List[str] = ["T1", "T6", "T9"]

# ─── Sampling parameters ─────────────────────────────────────────────────────

IMU_SAMPLE_RATE = 50    # Hz (WitMotion BWT901CL; confirmed from raw timestamps: 0.020s intervals)
VIDEO_FPS = 30.0        # approximate; actual read from video metadata
COMMON_RATE = 30.0      # Hz — resample both signals to this for comparison

# ─── IMU data columns ────────────────────────────────────────────────────────

IMU_COLUMNS = [
    "time", "DeviceName", "ChipTime()",
    "AccX(g)", "AccY(g)", "AccZ(g)",
    "AsX(°/s)", "AsY(°/s)", "AsZ(°/s)",
    "AngleX(°)", "AngleY(°)", "AngleZ(°)",
    "HX(uT)", "HY(uT)", "HZ(uT)",
    "Q0()", "Q1()", "Q2()", "Q3()",
    "Temperature(°C)", "Version()", "Battery level(%)",
]

# Numeric columns used in analysis
ACC_COLS  = ["AccX(g)", "AccY(g)", "AccZ(g)"]
GYRO_COLS = ["AsX(°/s)", "AsY(°/s)", "AsZ(°/s)"]
ANGLE_COLS = ["AngleX(°)", "AngleY(°)", "AngleZ(°)"]
QUAT_COLS = ["Q0()", "Q1()", "Q2()", "Q3()"]

# ─── Activity protocol ───────────────────────────────────────────────────────

ACTIVITY_SEQUENCE = [
    "static_start",
    "jump_1a", "jump_1b",     # 2 marker jumps at start
    "squat",
    "bend",
    "jump_2a", "jump_2b",     # 2 marker jumps at end
    "static_end",
]

# ─── Jump detection parameters ────────────────────────────────────────────────

JUMP_ACC_THRESHOLD = 1.5    # g — acceleration magnitude threshold for jump
JUMP_MIN_DISTANCE_SEC = 0.5 # seconds — minimum gap between detected jumps
JUMP_PROMINENCE = 0.5       # minimum peak prominence in g

# ─── Cross-correlation parameters ─────────────────────────────────────────────

XCORR_MAX_LAG_SEC = 10.0    # seconds — maximum search window for time offset

# ─── Alignment parameters ─────────────────────────────────────────────────────

ZERO_CAL_SAMPLES = 10       # number of initial samples for zero-calibration
MIN_OVERLAP_SEC = 5.0       # minimum required overlap after alignment (seconds)

# ─── Trial definitions ────────────────────────────────────────────────────────


@dataclass
class TrialInfo:
    """All information needed to locate and process one trial."""
    placement: str          # "T1", "T6", or "T9"
    trial_num: int          # 1, 2, or 3
    imu_filename: str       # e.g. "20260205020316.txt" (legacy); "" for multi-participant
    video_filename: str     # e.g. "IMG_8950.MOV" (legacy); "" for multi-participant
    experiment_folder: str  # e.g. "Exp-1-T1" (legacy); "" for multi-participant
    trial_folder: str       # e.g. "Trial-1" (legacy); "" for multi-participant
    # ── Multi-participant optional fields (populated by scanner) ──────────────
    participant_id: str = ""    # e.g. "Participant-01"
    imu_direct_path: str = ""   # absolute path to IMU data file (overrides imu_filename)
    video_direct_path: str = "" # absolute path to video file (overrides video_filename)

    @property
    def label(self) -> str:
        """Short label used in output filenames: 'T1-Trial1'."""
        return f"{self.placement}-Trial{self.trial_num}"

    @property
    def full_label(self) -> str:
        """Participant-qualified label for cross-participant uniqueness."""
        if self.participant_id:
            return f"{self.participant_id}-{self.placement}-Trial{self.trial_num}"
        return self.label

    @property
    def data_dir(self) -> str:
        """Legacy data directory; unused when imu_direct_path is set."""
        return os.path.join(DATA_ROOT, self.experiment_folder, self.trial_folder)

    @property
    def imu_path(self) -> str:
        """Absolute path to the IMU data file."""
        if self.imu_direct_path:
            return self.imu_direct_path
        return os.path.join(self.data_dir, self.imu_filename)

    @property
    def video_path(self) -> str:
        """Absolute path to the video file."""
        if self.video_direct_path:
            return self.video_direct_path
        return os.path.join(self.data_dir, self.video_filename)

    @property
    def existing_video_angles_path(self) -> str:
        """Path to pre-extracted video angle CSV (if exists)."""
        if self.imu_direct_path:
            # Multi-participant: trial folder is two levels up from timestamp subfolder
            trial_folder = os.path.dirname(os.path.dirname(self.imu_direct_path))
            return os.path.join(trial_folder, "trunk_angle_data.csv")
        return os.path.join(self.data_dir, "trunk_angle_data.csv")


# ─── Legacy single-participant trial registry ────────────────────────────────
# Used only when running the old single-participant pipeline (src/main.py without
# --participant flag).  New multi-participant code uses src/scanner.py instead.
TRIALS: List[TrialInfo] = [
    # Exp-1: T1 (upper thoracic)
    TrialInfo("T1", 1, "20260205020316.txt", "IMG_8950.MOV", "Exp-1-T1", "Trial-1"),
    TrialInfo("T1", 2, "20260205020430.txt", "IMG_8951.MOV", "Exp-1-T1", "Trial-2"),
    TrialInfo("T1", 3, "20260205020533.txt", "IMG_8952.MOV", "Exp-1-T1", "Trial-3"),
    # Exp-2: T6 (mid thoracic)
    TrialInfo("T6", 1, "20260205023730.txt", "IMG_8953.MOV", "Exp-2-T6", "Trial-1"),
    TrialInfo("T6", 2, "20260205023831.txt", "IMG_8954.MOV", "Exp-2-T6", "Trial-2"),
    TrialInfo("T6", 3, "20260205023917.txt", "IMG_8955.MOV", "Exp-2-T6", "Trial-3"),
    # Exp-3: T9 (lower thoracic)
    TrialInfo("T9", 1, "20260205024509.txt", "IMG_8956.MOV", "Exp-3-T9", "Trial-1"),
    TrialInfo("T9", 2, "20260205024602.txt", "IMG_8957.MOV", "Exp-3-T9", "Trial-2"),
    TrialInfo("T9", 3, "20260205024651.txt", "IMG_8958.MOV", "Exp-3-T9", "Trial-3"),
]

# ─── IMU angle method names ──────────────────────────────────────────────────

METHOD_NAMES = [
    "quaternion_relative",
    "euler_anglex_diff",
    "euler_angley_diff",
    "accel_based",
    "thoracic_pitch_only",
    "thoracic_euler_anglex",
    "thoracic_euler_angley",
]

METHOD_LABELS = {
    "quaternion_relative":    "Quaternion Relative Pitch",
    "euler_anglex_diff":      "Euler AngleX Difference",
    "euler_angley_diff":      "Euler AngleY Difference",
    "accel_based":            "Accelerometer-Based",
    "thoracic_pitch_only":    "Thoracic Pitch Only (Quat)",
    "thoracic_euler_anglex":  "Thoracic Euler AngleX",
    "thoracic_euler_angley":  "Thoracic Euler AngleY",
}

# ─── Pose estimator names ────────────────────────────────────────────────────

POSE_ESTIMATORS = ["mediapipe", "yolo"]

# ─── Plotting parameters ─────────────────────────────────────────────────────

FIGURE_DPI = 150
FIGURE_FORMAT = ["png", "pdf"]  # save in both formats
PLACEMENT_COLORS = {"T1": "#1f77b4", "T6": "#ff7f0e", "T9": "#2ca02c"}
METHOD_COLORS = {
    "quaternion_relative":    "#1f77b4",
    "euler_anglex_diff":      "#ff7f0e",
    "euler_angley_diff":      "#2ca02c",
    "accel_based":            "#d62728",
    "thoracic_pitch_only":    "#9467bd",
    "thoracic_euler_anglex":  "#8c564b",
    "thoracic_euler_angley":  "#e377c2",
}

# ─── Multi-participant output helpers ────────────────────────────────────────


def build_participant_output_paths(participant_id: str, run_id: str) -> Dict[str, str]:
    """
    Return output directory paths for one participant within a batch run.

    Directory layout::

        outputs/runs/<run_id>/<participant_id>/
            T1/figures/
            T1/metrics/
            T1/video_angles/
            T1/imu_angles/
            T1/aligned/
            T1/bland_altman/
            T6/...
            T9/...

    Parameters
    ----------
    participant_id : str
        Participant folder name, e.g. ``"Participant-01"``.
    run_id : str
        Batch run identifier, e.g. ``"2026-04-28_120000"``.

    Returns
    -------
    dict
        Mapping of directory-role → absolute path.  Directories are **not**
        created here; call ``os.makedirs(path, exist_ok=True)`` on each value.
    """
    base = os.path.join(BATCH_RUNS_ROOT, run_id, participant_id)
    paths: Dict[str, str] = {"base": base}
    for placement in PLACEMENTS:
        p = os.path.join(base, placement)
        for subdir in ("figures", "metrics", "video_angles", "imu_angles",
                       "aligned", "bland_altman", "summary"):
            paths[f"{placement}_{subdir}"] = os.path.join(p, subdir)
    return paths
