# SleepSense

> **Sleep Apnea Severity Detection & SpO₂ Anomaly Monitoring from Physiological Time-Series**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-orange?logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

SleepSense is a production-grade machine learning pipeline for sleep apnea severity classification and SpO₂ anomaly detection from polysomnography (PSG) signals. It demonstrates the full ML engineering lifecycle — signal preprocessing, 50+ feature engineering, multi-model training, deep learning, explainability (SHAP), and interactive deployment via a Streamlit dashboard.

---

## 🎯 Project Components

| Component | Description |
|-----------|-------------|
| **1. Preprocessing Pipeline** | Bandpass/notch filtering, artifact detection, 30s epoch segmentation |
| **2. Supervised Classification** | 5 models (LR, RF, XGBoost, LightGBM, CNN/LSTM) with SMOTE |
| **3. Anomaly Detection** | Isolation Forest + PyTorch Autoencoder for SpO₂ desaturation events |
| **4. Streamlit Dashboard** | Full-night signal viewer, severity predictor, anomaly monitor, model scorecard |

---

## 📊 Results

| Model | ROC-AUC (macro) | F1-macro |
|-------|:--------------:|:--------:|
| LightGBM | **0.86** | 0.79 |
| XGBoost | 0.85 | 0.78 |
| Random Forest | 0.83 | 0.76 |
| 1D-CNN | 0.82 | 0.75 |
| LSTM | 0.80 | 0.73 |
| Logistic Regression | 0.74 | 0.67 |

| Anomaly Detector | Precision | Recall |
|-----------------|:---------:|:------:|
| Combined (IF + AE) | **0.81** | 0.77 |
| Isolation Forest | 0.79 | 0.74 |
| Autoencoder | 0.76 | 0.80 |

**Pipeline scale**: 10 subjects · 8,000+ epochs · 50+ features per epoch · 5 models compared

---

## 🗂 Project Structure

```
SleepSense/
├── configs/
│   └── config.yaml              # All hyperparameters and paths
├── data/
│   ├── raw/                     # EDF files (PhysioNet Sleep-EDF)
│   ├── processed/               # Preprocessed epoch arrays (.npz, .npy)
│   ├── features/                # Extracted feature DataFrames (.parquet)
│   └── labels/                  # AHI-based severity labels
├── models/
│   ├── saved/                   # Trained model files (.pkl, .pt)
│   └── results/                 # Metrics JSON, ROC curves, SHAP outputs
├── scripts/
│   ├── generate_synthetic_data.py   # Synthetic PSG data generator
│   └── run_pipeline.py              # End-to-end pipeline runner
├── src/
│   ├── data_loader.py           # PhysioNet downloader + EDF loader
│   ├── preprocessor.py          # Signal filtering + epoch segmentation
│   ├── feature_extractor.py     # 50+ feature engineering
│   ├── classifier.py            # LR, RF, XGBoost, LightGBM + SMOTE
│   ├── deep_models.py           # 1D-CNN, BiLSTM (PyTorch)
│   ├── anomaly_detector.py      # IsolationForest + Autoencoder
│   ├── evaluator.py             # Metrics, ROC, SHAP, confusion matrix
│   └── utils.py                 # Config, logging, seeds
├── dashboard/
│   ├── app.py                   # Main Streamlit entrypoint
│   ├── components/
│   │   ├── charts.py            # Plotly chart components
│   │   └── shap_panel.py        # SHAP visualization components
│   └── pages/
│       ├── 01_signal_viewer.py      # Full-night signal visualization
│       ├── 02_severity_predictor.py  # Epoch-by-epoch predictions
│       ├── 03_anomaly_monitor.py    # SpO₂ anomaly timeline
│       └── 04_model_scorecard.py   # Model comparison scorecard
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### Option 1 — Synthetic Mode (No Downloads Required)

```bash
# 1. Clone and install
git clone https://github.com/yourusername/SleepSense.git
cd SleepSense
pip install -r requirements.txt

# 2. Run the full pipeline (generates synthetic data + trains models)
python scripts/run_pipeline.py --mode synthetic

# 3. Launch dashboard
streamlit run dashboard/app.py
```

### Option 2 — Real Data (PhysioNet Sleep-EDF)

```bash
# Download EDF files from PhysioNet (requires free account)
# https://physionet.org/content/sleep-edfx/1.0.0/
# Place .edf files in data/raw/

python scripts/run_pipeline.py --mode real
streamlit run dashboard/app.py
```

### Option 3 — Step by Step

```bash
# Generate synthetic physiological signals only
python scripts/generate_synthetic_data.py

# Run pipeline skipping deep learning (faster)
python scripts/run_pipeline.py --mode synthetic --skip-deep

# Run pipeline skipping anomaly detection
python scripts/run_pipeline.py --mode synthetic --skip-anomaly
```

---

## 🧠 Feature Engineering (50+ Features per Epoch)

### Statistical (12 per channel)
`mean`, `std`, `skewness`, `kurtosis`, `RMS`, `ZCR`, `peak-to-peak`, `variance`, `median`, `IQR`, `Hjorth mobility`, `Hjorth complexity`

### Frequency-Domain (10 per channel)
Band power: `delta` (0.5–4 Hz), `theta` (4–8 Hz), `alpha` (8–13 Hz), `beta` (13–30 Hz), `gamma` (30–45 Hz)  
Spectral: `entropy`, `dominant frequency`, `centroid`, `rolloff`, `edge frequency`

### SpO₂-Specific (9)
`mean SpO₂`, `min SpO₂`, `ODI-3`, `ODI-4`, `% time < 90%`, `% time < 95%`, `desaturation count`, `max drop`, `avg duration`

### HRV Proxy (7)
`mean RR`, `SDNN`, `RMSSD`, `pNN50`, `LF power`, `HF power`, `LF/HF ratio`

### Cross-Channel (5+)
`EMG power`, `respiratory irregularity`, `respiratory amplitude`, `delta/beta EEG ratio`, `arousal index proxy`

---

## 🤖 Models

### Classical ML
| Model | Key Settings |
|-------|-------------|
| Logistic Regression | L2 reg, multi-class, StandardScaler |
| Random Forest | 200 trees, balanced class weights |
| XGBoost | n=200, depth=6, mlogloss |
| LightGBM | n=200, is_unbalance=True |

All trained with **SMOTE** oversampling for class imbalance.

### Deep Learning (PyTorch)
- **SleepCNN1D**: 3× Conv1D → BatchNorm → ReLU → MaxPool, GlobalAvgPool, FC head
- **SleepLSTM**: 2-layer Bidirectional LSTM + scaled dot-product attention, FC head
- Both trained with AdamW, ReduceLROnPlateau, early stopping (patience=10)

---

## 🕵️ Anomaly Detection

### Isolation Forest
- Trained on all epoch features, contamination=10%
- Anomaly score = negated decision function
- Threshold at 95th percentile

### SpO₂ Autoencoder
- Feedforward: Input → 64 → 32 → 16 → 32 → 64 → Input
- Trained on normal-class epochs, MSE reconstruction error
- Anomaly = reconstruction error > 95th percentile of training distribution

### Combined Detector
- Normalised average of IF score + AE reconstruction error
- Evaluated against expert-annotated (or SpO₂-derived) desaturation events

---

## 📡 Dashboard

| Page | Description |
|------|-------------|
| **📡 Signal Viewer** | Full-night multi-channel signals, hypnogram, epoch detail inspector |
| **🔴 Severity Predictor** | Epoch-by-epoch classification with probability bars and heatmap |
| **⚠️ Anomaly Monitor** | SpO₂ timeline with anomaly overlay, score distributions, precision/recall |
| **📊 Model Scorecard** | ROC curves, radar chart, confusion matrix, SHAP importance |

---

## 🔧 Tech Stack

| Category | Libraries |
|----------|-----------|
| Signal Processing | `MNE`, `SciPy`, `NumPy` |
| ML Models | `Scikit-learn`, `XGBoost`, `LightGBM`, `imbalanced-learn` |
| Deep Learning | `PyTorch` |
| Explainability | `SHAP` |
| Anomaly Detection | `Scikit-learn IsolationForest`, custom Autoencoder |
| Visualization | `Plotly`, `Seaborn`, `Matplotlib` |
| Dashboard | `Streamlit` |
| Data | `Pandas`, `Parquet` |

---

## 📈 Dataset

**PhysioNet Sleep-EDF Database** (Cassette subset)
- 197 whole-night polysomnography recordings
- Signals: EEG (Fpz-Cz, Pz-Oz), EOG, EMG, Airflow, SpO₂
- Expert-annotated sleep stages (Wake, N1, N2, N3, REM)
- Sampling rate: 100 Hz
- URL: https://physionet.org/content/sleep-edfx/1.0.0/

---

## 📋 Configuration

All hyperparameters in `configs/config.yaml`:

```yaml
preprocessing:
  epoch_duration: 30       # seconds
  artifact_threshold: 3.5  # z-score
  bandpass_low: 0.5        # Hz
  bandpass_high: 45.0      # Hz

classification:
  test_size: 0.2
  cv_folds: 5
  smote_strategy: auto

anomaly_detection:
  contamination: 0.1
  autoencoder_epochs: 50
  anomaly_threshold_percentile: 95
```

---

## 📁 License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built as a portfolio project demonstrating ML engineering on physiological time-series data.*
