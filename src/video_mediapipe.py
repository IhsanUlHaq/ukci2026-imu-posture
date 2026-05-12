"""
video_mediapipe.py — Extract trunk flexion angles from video using MediaPipe Pose.

Processes .MOV video files frame-by-frame, detects body landmarks using
Google's MediaPipe BlazePose model, and computes the trunk angle as the
angle between the vertical axis and the hip→shoulder vector in the
sagittal plane.

Trunk angle definition:
    hip_mid   = midpoint(LEFT_HIP, RIGHT_HIP)
    shoulder_mid = midpoint(LEFT_SHOULDER, RIGHT_SHOULDER)
    trunk_vector = shoulder_mid - hip_mid
    angle = angle between trunk_vector and vertical (upward)

0° = fully upright, 90° = horizontal trunk.
"""

import cv2
import numpy as np
import pandas as pd
import os
import glob

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False
    print("[WARNING] mediapipe not installed. MediaPipe video extraction disabled.")

from . import config


def _latest_historical_cache(filename: str, participant_id: str = "") -> str:
    """Return newest matching cache from previous run folders, if any.

    When *participant_id* is supplied (e.g. ``"Participant-15"``), only caches
    that belong to that same participant are considered.  This prevents the
    function from accidentally returning another participant's video angles.
    """
    runs_root = config.RUNS_ROOT
    if not os.path.isdir(runs_root):
        return ""

    candidates = []
    if participant_id:
        # Scope search to the specific participant sub-directory only.
        pattern = os.path.join(
            runs_root, "*", "participants", participant_id, "video_angles", filename
        )
        candidates.extend(p for p in glob.glob(pattern) if os.path.isfile(p))
    else:
        # Legacy flat layout only (no participant subdirectory).
        pattern = os.path.join(runs_root, "*", "video_angles", filename)
        candidates.extend(p for p in glob.glob(pattern) if os.path.isfile(p))

    if not candidates:
        return ""

    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def extract_trunk_angles_mediapipe(
    video_path: str,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    visibility_threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Extract trunk flexion angles from video using MediaPipe Pose.

    Parameters
    ----------
    video_path : str
        Path to the video file (.MOV, .mp4, etc.).
    min_detection_confidence : float
        MediaPipe detection confidence threshold.
    min_tracking_confidence : float
        MediaPipe tracking confidence threshold.
    visibility_threshold : float
        Minimum landmark visibility to include frame.

    Returns
    -------
    pd.DataFrame
        Columns: frame_number, timestamp_seconds, trunk_angle_degrees, fps
    """
    if not HAS_MEDIAPIPE:
        raise ImportError("mediapipe is required for video angle extraction.")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"    MediaPipe: {total_frames} frames, {fps:.2f} fps")

    # MediaPipe Pose
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    # Landmark indices
    LEFT_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER
    RIGHT_SHOULDER = mp_pose.PoseLandmark.RIGHT_SHOULDER
    LEFT_HIP = mp_pose.PoseLandmark.LEFT_HIP
    RIGHT_HIP = mp_pose.PoseLandmark.RIGHT_HIP

    results_list = []
    frame_num = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb_frame)

        if result.pose_landmarks is not None:
            landmarks = result.pose_landmarks.landmark

            # Check visibility of all 4 required landmarks
            ls = landmarks[LEFT_SHOULDER]
            rs = landmarks[RIGHT_SHOULDER]
            lh = landmarks[LEFT_HIP]
            rh = landmarks[RIGHT_HIP]

            if all(l.visibility > visibility_threshold
                   for l in [ls, rs, lh, rh]):

                # Compute midpoints (using image coordinates)
                shoulder_mid_x = (ls.x + rs.x) / 2.0
                shoulder_mid_y = (ls.y + rs.y) / 2.0
                hip_mid_x = (lh.x + rh.x) / 2.0
                hip_mid_y = (lh.y + rh.y) / 2.0

                # Trunk vector: hip → shoulder
                # Note: in image coordinates, y increases downward
                trunk_dx = shoulder_mid_x - hip_mid_x
                trunk_dy = hip_mid_y - shoulder_mid_y  # flip y for upward

                # Vertical reference: straight up from hip (dx=0, dy=1)
                # Angle between trunk vector and vertical
                angle = np.degrees(np.arctan2(
                    abs(trunk_dx),
                    trunk_dy
                ))

                results_list.append({
                    "frame_number": frame_num,
                    "timestamp_seconds": frame_num / fps,
                    "trunk_angle_degrees": angle,
                    "fps": fps,
                })

        frame_num += 1
        if frame_num % 200 == 0:
            print(f"    MediaPipe: processed {frame_num}/{total_frames} frames")

    cap.release()
    pose.close()

    df = pd.DataFrame(results_list)
    print(f"    MediaPipe: {len(df)}/{total_frames} valid frames "
          f"({100*len(df)/max(total_frames,1):.1f}%)")

    return df


def load_or_extract_mediapipe(trial: "config.TrialInfo",
                              force_reprocess: bool = False,
                              skip_video: bool = False) -> pd.DataFrame:
    """
    Load pre-extracted video angles if available, otherwise extract from video.

    Parameters
    ----------
    trial : TrialInfo
        Trial configuration.
    force_reprocess : bool
        If True, re-extract even if cached file exists.
    skip_video : bool
        If True, do not run extraction. Load from cache only.

    Returns
    -------
    pd.DataFrame
        Video angle data.
    """
    # Output path for this pipeline's cached result
    out_path = os.path.join(
        config.VIDEO_ANGLES_DIR,
        f"{trial.label}_mediapipe.csv"
    )

    if skip_video and force_reprocess:
        print("  [Video-MP] NOTE: --skip-video set; ignoring force_reprocess for MediaPipe.")

    # Current run cache
    if os.path.exists(out_path) and (skip_video or not force_reprocess):
        print(f"  [Video-MP] Loading current-run cache: {out_path}")
        return pd.read_csv(out_path)

    # Previous run cache — scoped to this participant to avoid cross-participant pollution
    historical = _latest_historical_cache(
        f"{trial.label}_mediapipe.csv", participant_id=getattr(trial, "participant_id", "")
    )
    if historical and (skip_video or not force_reprocess):
        print(f"  [Video-MP] Loading historical cache: {historical}")
        df = pd.read_csv(historical)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        return df

    # Check if pre-extracted file exists in trial directory
    existing = trial.existing_video_angles_path
    if os.path.exists(existing) and (skip_video or not force_reprocess):
        print(f"  [Video-MP] Using pre-extracted: {existing}")
        df = pd.read_csv(existing)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        return df

    if skip_video:
        raise FileNotFoundError(
            "--skip-video was set but no cached MediaPipe angles were found in "
            "current run, previous runs, or trial pre-extracted file."
        )

    # Extract from video
    print(f"  [Video-MP] Extracting from video: {trial.video_path}")
    df = extract_trunk_angles_mediapipe(trial.video_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

    return df
