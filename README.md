# SleepSense

> Sleep apnea severity classification and SpO₂ anomaly detection from physiological time-series data.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-orange?logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

SleepSense is a compact end-to-end machine learning project for detecting sleep apnea severity and SpO₂ desaturation anomalies from PSG-style signals. It combines preprocessing, feature engineering, classical ML, deep learning, anomaly detection, and an interactive Streamlit dashboard in one reproducible workflow.

## What this project does

- Preprocesses physiological signals into 30-second epochs.
- Extracts a rich feature set from EEG, EMG, respiratory, and SpO₂ channels.
- Trains and evaluates severity classifiers with subject-grouped validation.
- Detects SpO₂ anomalies using Isolation Forest, an autoencoder, and a combined score.
- Visualizes signals, predictions, and model comparisons in a dashboard.

## Current benchmark snapshot

The latest pipeline run produced the following metrics from the repository’s current model outputs in [models/results](models/results).

### Severity classification

| Mode | Model | ROC-AUC | F1-macro | Accuracy |
|---|---|---:|---:|---:|
| Synthetic | Logistic Regression | 0.782 | 0.582 | 0.513 |
| Synthetic | Random Forest | 0.700 | 0.405 | 0.343 |
| Synthetic | XGBoost | 0.697 | 0.554 | 0.484 |
| Real-mode snapshot | Logistic Regression | 0.782 | 0.582 | 0.513 |
| Real-mode snapshot | Random Forest | 0.700 | 0.405 | 0.343 |
| Real-mode snapshot | XGBoost | 0.697 | 0.554 | 0.484 |

### SpO₂ anomaly detection

| Detector | Precision | Recall | F1 |
|---|---:|---:|---:|
| Isolation Forest | 0.892 | 0.977 | 0.933 |
| Autoencoder | 0.782 | 1.000 | 0.878 |
| Combined | 1.000 | 0.394 | 0.565 |

> The current workspace uses the cached feature bundle, so the synthetic and real-mode snapshots are reported side by side from the latest saved metrics. Re-running with fresh real UCDDB subjects and clearing the cached feature file can change these values.

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the synthetic demo

```bash
python scripts/run_pipeline.py --mode synthetic
```

### 3. Run with the real-data path

```bash
python scripts/run_pipeline.py --mode real
```

### 4. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

### Optional utilities

```bash
# Generate synthetic physiological signals only
python scripts/generate_synthetic_data.py

# Skip deep learning models
python scripts/run_pipeline.py --mode synthetic --skip-deep

# Skip anomaly detection
python scripts/run_pipeline.py --mode synthetic --skip-anomaly
```

## Project structure

```text
SleepSense/
├── configs/                 # Pipeline configuration
├── dashboard/               # Streamlit app and pages
├── data/                    # Raw, processed, and feature data
├── models/                  # Saved models and evaluation outputs
├── scripts/                 # Entry points for generation and execution
├── src/                     # Core preprocessing, modeling, and evaluation code
├── tests/                   # Unit tests for preprocessing and feature extraction
└── requirements.txt
```

## Core components

- Signal preprocessing and epoch segmentation
- Feature extraction with statistical, frequency-domain, HRV, and SpO₂-specific descriptors
- Classical classifiers with SMOTE-based class balancing
- PyTorch-based deep models for comparison
- Isolation Forest + autoencoder anomaly detection
- Plotly/Streamlit visualization and reporting

## Configuration

Most runtime settings live in [configs/config.yaml](configs/config.yaml). The pipeline is designed to be easy to tweak for new datasets or different model choices.

## License

MIT License — see [LICENSE](LICENSE) for details.

