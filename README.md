# Phase-Aware Multimodal Machine Learning for Manual Lifting Posture Classification Using IMU Sensing and Markerless Pose Estimation

**Ihsan Ul Haq** — Coventry University  
UKCI 2026 (under review)

## Overview

This repository contains the source code for a phase-aware multimodal pipeline that classifies manual lifting postures using wearable IMU sensing and dual markerless pose estimation (YOLO11n-Pose + MediaPipe). The pipeline was evaluated across 15 participants, 135 trials, and 536 labelled posture phases at three thoracic IMU placements (T1, T6, T9). A hierarchical two-stage classifier operating on a 25-feature kinematic descriptor achieves 81.4% 4-class accuracy (F1 = 0.803), with an end-to-end IMU-only deployment pathway achieving 66.1%.

## Repository Structure

```
src/
  config.py                       # Paths, parameters, sensor IDs
  imu_parser.py                   # Raw WitMotion IMU data ingestion
  imu_angles.py                   # 7 IMU trunk angle estimation methods
  video_yolo.py                   # YOLO11n-Pose angle extraction
  video_mediapipe.py              # MediaPipe BlazePose angle extraction
  sync_jump.py                    # Jump-based IMU–video synchronisation
  sync_xcorr.py                   # Cross-correlation synchronisation
  alignment.py                    # Signal alignment, 30 Hz resampling, variance scaling
  segment_phases.py               # Automatic 4-phase segmentation (peak detection)
  biomech_features.py             # 18 established biomechanical features
  enhanced_features.py            # 7 additional load-sensitive features (25-feature set)
  metrics.py                      # RMSE, MAE, Pearson r, Bland-Altman LoA
  interrater_agreement.py         # YOLO vs MediaPipe inter-rater analysis
  phase_metrics.py                # Per-phase IMU–video agreement metrics
  ml_classifier.py                # Baseline ML classifiers (LOSO CV)
  hierarchical_classifier.py      # Two-stage hierarchical classifier (Optuna HPO)
  imu_only_classifier.py          # IMU-only deployment pipeline
  dl_baseline.py                  # 1D-CNN baseline (PyTorch, LOSO CV)
  shap_analysis.py                # SHAP feature importance
  statistical_tests.py            # Kruskal-Wallis, Wilcoxon, bootstrap CIs
  subject_placement_consistency.py # Per-subject T9 superiority heatmap
  paper_figures.py                # All publication figures
requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

YOLO model weights (`yolo11n-pose.pt`) are downloaded automatically by `ultralytics` on first run.

Edit `src/config.py` to point `DATA_ROOT` at your local data directory before running any module.

## Data Availability

The participant dataset (15 participants, 135 trials, raw IMU and video-derived pose data) is not yet publicly available pending ethics and data-sharing approval.

To request access, contact **haqi8@uni.coventry.ac.uk**. A Zenodo release will be linked here upon publication.

## License

Code: MIT License. Data licence TBD upon release.
