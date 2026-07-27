# Phase-Aware Machine Learning for Lifting Posture Classification: Comparing IMU-Only and Video-Based Pipelines

**Ihsan Ul Haq**, Coventry University
UKCI 2026

## Overview

This repository contains the source code and aggregated results for a phase-aware pipeline that classifies manual lifting postures using wearable IMU sensing and dual markerless pose estimation (YOLO11n-Pose + MediaPipe). The pipeline was evaluated across 15 participants, 135 trials, and 536 labelled posture phases at three thoracic IMU placements (T1, T6, T9).

A 25-feature kinematic descriptor feeds nine classifiers under Leave-One-Subject-Out (LOSO) cross-validation. A $k$-nearest-neighbours classifier achieves the best 4-class accuracy (83.7%, F1 = 0.831), with logistic regression, SVM, MLP, and gradient-boosting ensembles statistically indistinguishable from it (all $p > 0.15$). T9 achieves RMSE = 10.1° ($r = 0.94$) against the markerless reference and is recommended as the single-sensor deployment placement. A fully self-contained IMU-only pipeline (no video at any stage) achieves 68.4% accuracy, quantifying the cost of eliminating video infrastructure.

## Repository Structure

```
src/
  config.py                        # Paths, parameters, sensor IDs
  imu_parser.py                    # Raw WitMotion IMU data ingestion
  imu_angles.py                    # 7 IMU trunk angle estimation methods
  video_yolo.py                    # YOLO11n-Pose angle extraction
  video_mediapipe.py               # MediaPipe BlazePose angle extraction
  sync_jump.py                     # Jump-based IMU–video synchronisation
  sync_xcorr.py                    # Cross-correlation synchronisation
  alignment.py                     # Signal alignment, 30 Hz resampling, variance scaling
  segment_phases.py                # Automatic 4-phase segmentation (peak detection)
  biomech_features.py              # 18 established biomechanical features
  enhanced_features.py             # 7 additional load-sensitive features (25-feature set)
  metrics.py                       # RMSE, MAE, Pearson r, Bland-Altman LoA
  interrater_agreement.py          # YOLO vs MediaPipe inter-rater analysis
  phase_metrics.py                 # Per-phase IMU–video agreement metrics
  ml_classifier.py                 # Flat-baseline classifiers (LR/SVM/kNN/RF/GB), LOSO CV
  mlp_classifier.py                # MLP classifier (LOSO CV)
  xgboost_classifier.py            # Optuna-tuned XGBoost/LightGBM (LOSO CV)
  imu_only_classifier.py           # IMU-only deployment pipeline
  dl_baseline.py                   # 1D-CNN baseline (PyTorch, LOSO CV)
  compare_models.py                # Cross-classifier Wilcoxon signed-rank comparison
  ablation_features.py             # 18- vs 25-feature ablation (Wilcoxon + effect size)
  shap_analysis.py                 # SHAP feature importance
  statistical_tests.py             # Wilcoxon/Kruskal-Wallis helpers, effect sizes (used by
                                    # compare_models.py / ablation_features.py)
  subject_placement_consistency.py # Per-subject T9 superiority heatmap
  paper_figures.py                 # All publication figures, including the kNN confusion matrix
results/                           # Aggregated/derived CSVs (features, per-fold results,
                                    # confusion matrices, statistical tests). No raw
                                    # participant data; see Data Availability below.
figures/                           # The 4 paper figures plus the kNN confusion matrix
                                    # (PDF + PNG), regenerable via paper_figures.py
requirements.txt
```

Note: an earlier two-stage "hierarchical" classifier from an earlier iteration
of this project has been removed from this repository. It does not appear
anywhere in the published paper; keeping its code and result files around
was actively confusing (a stray significance test once compared other
classifiers against it by mistake, since fixed, see `compare_models.py`'s
history). Every script and result file in this repository corresponds to a
number, table, or figure that actually appears in the paper.

## Setup

```bash
pip install -r requirements.txt
```

YOLO model weights (`yolo11n-pose.pt`) are downloaded automatically by `ultralytics` on first run.

Edit `src/config.py` to point `DATA_ROOT` at your local data directory before running any module that processes raw data. The `results/` directory already contains the aggregated CSVs used to produce every number and figure in the paper, so the statistical/classifier scripts (`ml_classifier.py`, `mlp_classifier.py`, `xgboost_classifier.py`, `compare_models.py`, `ablation_features.py`, `paper_figures.py`) can be re-run directly against them without needing the raw dataset.

## Reproducing the paper's headline numbers

```bash
# Flat baselines (LR/SVM/kNN/RF/GB) on the full 25-feature descriptor
python -m src.ml_classifier --features results/biomech_features_enhanced_detailed.csv

# Cross-classifier significance test against the best classifier (kNN)
python -m src.compare_models --results results --reference kNN

# 18- vs 25-feature ablation (effect sizes included)
python -m src.ablation_features
```

Each command writes back into `results/`, reproducing the checked-in CSVs of
the same name.

All classifiers use `random_state=42` throughout; see each script's `_build_classifiers()` / Optuna search space for exact hyperparameters (also summarised in the paper's Table 4 caption).

## Data Availability

The raw participant dataset (15 participants, 135 trials, raw IMU and video-derived pose data) is not publicly available pending ethics and data-sharing approval. `results/` contains all aggregated, de-identified, numeric outputs derived from it (features, predictions, statistics), with no video or per-frame imagery.

To request access to the raw dataset, contact **haqi8@uni.coventry.ac.uk**. A Zenodo release will be linked here upon publication.

## License

Code: MIT License. Data licence TBD upon release.
