"""
video_yolo.py — Extract trunk flexion angles from video using YOLO Pose (Ultralytics).

Uses YOLOv11 Pose estimation model as a second, independent pose estimator
alongside MediaPipe. YOLO uses a fundamentally different architecture
(single-shot object detection) compared to MediaPipe's BlazePose regression,
providing genuinely independent pose estimates for cross-validation.

Trunk angle is computed identically to the MediaPipe approach:
    hip_mid   = midpoint(LEFT_HIP, RIGHT_HIP)
    shoulder_mid = midpoint(LEFT_SHOULDER, RIGHT_SHOULDER)
    angle = angle between vertical and hip→shoulder vector

COCO keypoint indices:
    5 = LEFT_SHOULDER, 6 = RIGHT_SHOULDER
    11 = LEFT_HIP, 12 = RIGHT_HIP
"""

import cv2
import numpy as np
import pandas as pd
import os
import glob

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    print("[WARNING] ultralytics not installed. YOLO video extraction disabled.")

from . import config

# COCO keypoint indices
YOLO_LEFT_SHOULDER = 5
YOLO_RIGHT_SHOULDER = 6
YOLO_LEFT_HIP = 11
YOLO_RIGHT_HIP = 12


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


def extract_trunk_angles_yolo(
    video_path: str,
    model_name: str = "yolo11n-pose.pt",
    confidence_threshold: float = 0.5,
) -> pd.DataFrame:
    """
    Extract trunk flexion angles from video using YOLO Pose.

    Parameters
    ----------
    video_path : str
        Path to the video file.
    model_name : str
        YOLO Pose model name (auto-downloads on first use).
    confidence_threshold : float
        Minimum keypoint confidence to include frame.

    Returns
    -------
    pd.DataFrame
        Columns: frame_number, timestamp_seconds, trunk_angle_degrees, fps
    """
    if not HAS_YOLO:
        raise ImportError("ultralytics is required for YOLO pose extraction.")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"    YOLO: {total_frames} frames, {fps:.2f} fps")

    # Load YOLO Pose model (auto-downloads ~6MB model)
    model = YOLO(model_name)

    results_list = []
    frame_num = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO inference (verbose=False to suppress per-frame output)
        detections = model(frame, verbose=False)

        for det in detections:
            if det.keypoints is not None and len(det.keypoints) > 0:
                # Get keypoints for the first (most confident) person
                kpts = det.keypoints.xy[0].cpu().numpy()       # shape: [17, 2]
                confs = det.keypoints.conf[0].cpu().numpy()    # shape: [17]

                # Check that all 4 required keypoints are confident
                required_indices = [
                    YOLO_LEFT_SHOULDER, YOLO_RIGHT_SHOULDER,
                    YOLO_LEFT_HIP, YOLO_RIGHT_HIP
                ]

                if all(confs[i] > confidence_threshold for i in required_indices):
                    # Compute midpoints
                    shoulder_mid = (kpts[YOLO_LEFT_SHOULDER] +
                                    kpts[YOLO_RIGHT_SHOULDER]) / 2.0
                    hip_mid = (kpts[YOLO_LEFT_HIP] +
                               kpts[YOLO_RIGHT_HIP]) / 2.0

                    # Trunk vector: hip → shoulder
                    trunk_dx = shoulder_mid[0] - hip_mid[0]
                    trunk_dy = hip_mid[1] - shoulder_mid[1]  # flip y for upward

                    # Angle from vertical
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

                break  # Only process first person detection

        frame_num += 1
        if frame_num % 200 == 0:
            print(f"    YOLO: processed {frame_num}/{total_frames} frames")

    cap.release()

    df = pd.DataFrame(results_list)
    print(f"    YOLO: {len(df)}/{total_frames} valid frames "
          f"({100*len(df)/max(total_frames,1):.1f}%)")

    return df


def load_or_extract_yolo(trial: "config.TrialInfo",
                         force_reprocess: bool = False,
                         skip_video: bool = False) -> pd.DataFrame:
    """
    Load cached YOLO video angles or extract from video.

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
    out_path = os.path.join(
        config.VIDEO_ANGLES_DIR,
        f"{trial.label}_yolo.csv"
    )

    if skip_video and force_reprocess:
        print("  [Video-YOLO] NOTE: --skip-video set; ignoring force_reprocess for YOLO.")

    # Current run cache
    if os.path.exists(out_path) and (skip_video or not force_reprocess):
        print(f"  [Video-YOLO] Loading current-run cache: {out_path}")
        return pd.read_csv(out_path)

    # Previous run cache — scoped to this participant to avoid cross-participant pollution
    historical = _latest_historical_cache(
        f"{trial.label}_yolo.csv", participant_id=getattr(trial, "participant_id", "")
    )
    if historical and (skip_video or not force_reprocess):
        print(f"  [Video-YOLO] Loading historical cache: {historical}")
        df = pd.read_csv(historical)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_csv(out_path, index=False)
        return df

    if skip_video:
        raise FileNotFoundError(
            "--skip-video was set but no cached YOLO angles were found in "
            "current run or previous runs."
        )

    # Extract from video
    print(f"  [Video-YOLO] Extracting from video: {trial.video_path}")
    df = extract_trunk_angles_yolo(trial.video_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

    return df
