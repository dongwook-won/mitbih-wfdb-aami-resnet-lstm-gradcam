# wfdb-aami-ecg-arrhythmia-pipeline

## Overview

MIT-BIH arrhythmia classification from raw PhysioNet **WFDB** records using patient-level **AAMI DS1/DS2 inter-patient splits**, class-weighted learning, and explainability via **1D Grad-CAM**.

This repository provides end-to-end ECG processing, from R-peak centered heartbeat extraction to training/evaluation across V1–V5 model variants.

## Key Features

- Patient-level leakage prevention using the official AAMI **DS1/DS2 record split**.
- WFDB heartbeat extraction centered on annotation R-peak indices (`.atr`).
- 5-class AAMI mapping: **N, S, V, F, Q**.
- Class imbalance handling with **CrossEntropyLoss class weights**.
- V4 adds **RR-interval feature fusion** (morphology + rhythm context).
- V5 adds **1D Grad-CAM** overlays on the ECG waveform for interpretability.

## Tech Stack

![PyTorch](https://img.shields.io/badge/pytorch-2.x-%23ee4c2c)
![Python](https://img.shields.io/badge/python-3.x-3776ab)
![WFDB](https://img.shields.io/badge/wfdb-io-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![NumPy](https://img.shields.io/badge/numpy-1.x-013243)
![Matplotlib](https://img.shields.io/badge/matplotlib-3.x-1155cc)

## Project Structure

All scripts are runnable directly from the repo root:

- `train_cnn_kaggle_csv.py` : V1 (Kaggle CSV splits)
- `train_cnn_wfdb_aami.py` : V1 (raw WFDB, AAMI DS1/DS2 inter-patient split)
- `train_cnn_wfdb_smote.py` : V2 (SMOTE on training set; includes caution about synthetic overfitting)
- `train_resnet1d_wfdb_aami.py` : V3 (ResNet-1D + class weights, AAMI DS1/DS2)
- `train_resnet1d_lstm_rr_wfdb_aami.py` : V4 (ResNet-1D + LSTM + RR feature fusion)
- `train_resnet1d_lstm_rr_gradcam_wfdb_aami.py` : V5 (1D Grad-CAM on the last ResNet conv layer)

Artifacts are written to:

- `artifacts/cache/` (WFDB extraction caches, `.npz`)
- `artifacts/gradcam/` (Grad-CAM overlays, `.png`)

## Data

- Raw PhysioNet WFDB files: `.dat`, `.hea`, `.atr`
- Default expectations:
  - Put the folder `mit-bih-arrhythmia-database-1.0.0/` in the project root
  - Or set `MITDB_DIR` to the directory containing the WFDB `RECORDS` file

## Quick Start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Set dataset path (if not using repo-root dataset folder)

```bash
# PowerShell (recommended)
$env:MITDB_DIR = (Resolve-Path './mit-bih-arrhythmia-database-1.0.0/mit-bih-arrhythmia-database-1.0.0').Path
```

### 3) Run models

From repo root:

```bash
python train_cnn_wfdb_aami.py
python train_cnn_wfdb_smote.py
python train_resnet1d_wfdb_aami.py
python train_resnet1d_lstm_rr_wfdb_aami.py
python train_resnet1d_lstm_rr_gradcam_wfdb_aami.py
```

## Evaluation Results (Recorded Runs)

The following metrics are from the run log `reports/recorded-runs.txt`:

| Version | Test Accuracy | Macro F1 |
|---|---:|---:|
| V1 (1D CNN baseline) | 87.51% | 0.3364 |
| V2 (SMOTE) | 35.71% | 0.2098 |
| V3 (ResNet-1D) | 48.83% | 0.2778 |
| V4 (ResNet-1D + LSTM + RR) | 70.43% | 0.2924 |
| V5 (Grad-CAM + same backbone) | 70.43% | 0.2924 |

### Interpretability Output

V5 writes Grad-CAM overlays into:

`artifacts/gradcam/`

## Notes / Reproducibility

- All training scripts use:
  - `batch_size=64`
  - `Adam(lr=0.001)`
  - `epochs=10`
  - fixed heartbeat window length `WINDOW_LEN=187`
- V3–V5 enforce patient-level **AAMI DS1/DS2 inter-patient split** to reduce data leakage.

