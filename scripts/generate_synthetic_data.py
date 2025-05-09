"""
generate_synthetic_data.py
---------------------------
Generate realistic synthetic polysomnography data for demonstration.

Creates 10 subjects × ~800 epochs = ~8,000 epochs with:
  - SpO2 signals with realistic desaturation events
  - EEG-like band-structured signals
  - Respiratory irregularity patterns
  - AHI-based severity labels (class-imbalanced, matching clinical prevalence)
  - 50+ extracted features ready for model training

Run:
    python scripts/generate_synthetic_data.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal as sp_signal
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logging, ensure_dirs

logger = setup_logging()
config = load_config()

SEED = config["project"]["seed"]
SFREQ = 100.0          # Hz
EPOCH_DURATION = 30.0  # seconds
SAMPLES_PER_EPOCH = int(SFREQ * EPOCH_DURATION)
N_SUBJECTS = 10
EPOCHS_PER_SUBJECT = 800

# Clinical AHI severity distribution (weighted toward None/Mild for realism)
SEVERITY_PROBS = [0.35, 0.30, 0.22, 0.13]  # None, Mild, Moderate, Severe
SEVERITY_AHI_RANGES = {
    "None":     (0.5, 4.9),
    "Mild":     (5.0, 14.9),
    "Moderate": (15.0, 29.9),
    "Severe":   (30.0, 80.0),
}
SEVERITY_LABELS = ["None", "Mild", "Moderate", "Severe"]


# ── Signal Generators ─────────────────────────────────────────────────────────

def generate_spo2_signal(n_samples: int, severity: str, rng: np.random.Generator,
                          ahi: float = None, subject_jitter: dict = None) -> np.ndarray:
    """
    Generate realistic SpO2 signal with desaturation events.

    Severity-derived parameters are now CONTINUOUS functions of AHI (with
    per-subject jitter) rather than fixed per-class constants. Previously
    every subject in a severity bucket shared near-identical base_spo2 /
    desat_prob values with only small per-epoch noise, which made the four
    classes almost linearly separable in feature space (any model trivially
    hits ~1.0 ROC-AUC/F1). Real AHI-severity boundaries are not that clean,
    so we interpolate smoothly across AHI and add subject-level jitter to
    produce realistic class overlap near the None/Mild/Moderate/Severe
    boundaries.
    """
    subject_jitter = subject_jitter or {}
    base_offset = subject_jitter.get("base_offset", 0.0)
    noise_mult = subject_jitter.get("noise_mult", 1.0)
    desat_prob_mult = subject_jitter.get("desat_prob_mult", 1.0)
    desat_depth_mult = subject_jitter.get("desat_depth_mult", 1.0)

    if ahi is None:
        lo, hi = SEVERITY_AHI_RANGES[severity]
        ahi = (lo + hi) / 2

    # Continuous interpolation across the clinical AHI range (0-80) instead
    # of a hard per-class lookup table. Higher AHI -> lower base SpO2,
    # more variable signal, more frequent/deeper desaturations — but as a
    # smooth curve, so subjects near a class boundary genuinely overlap.
    ahi_frac = np.clip(ahi / 80.0, 0.0, 1.0)
    base_spo2 = (97.8 - 5.5 * ahi_frac) + base_offset
    noise_std = (0.3 + 1.0 * ahi_frac) * noise_mult
    desat_prob = np.clip((0.06 + 0.65 * ahi_frac) * desat_prob_mult, 0.02, 0.95)
    desat_depth_lo = (1.0 + 8.0 * ahi_frac) * desat_depth_mult
    desat_depth_hi = desat_depth_lo + (2.0 + 8.0 * ahi_frac) * desat_depth_mult

    spo2 = base_spo2 + rng.normal(0, noise_std, n_samples)

    # Add slow oscillations (breathing rhythm)
    t = np.linspace(0, EPOCH_DURATION, n_samples)
    spo2 += 0.3 * np.sin(2 * np.pi * 0.2 * t)

    if rng.random() < desat_prob:
        # Insert 1–3 desaturation events
        n_events = rng.integers(1, 4)
        for _ in range(n_events):
            start = rng.integers(0, max(1, n_samples - 200))
            duration = rng.integers(50, 200)
            depth = rng.uniform(desat_depth_lo, desat_depth_hi)
            # Smooth desaturation curve
            event = np.zeros(min(duration, n_samples - start))
            half = len(event) // 2
            event[:half] = np.linspace(0, -depth, half)
            event[half:] = np.linspace(-depth, 0, len(event) - half)
            spo2[start:start + len(event)] += event

    # Clip to physiological range
    spo2 = np.clip(spo2, 70.0, 100.0)
    return spo2


def generate_eeg_signal(n_samples: int, sleep_stage: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate synthetic EEG with stage-appropriate spectral content.
    Stage: 0=Wake, 1=N1, 2=N2, 3=N3, 4=REM
    """
    t = np.linspace(0, EPOCH_DURATION, n_samples)
    signal = rng.normal(0, 0.5, n_samples)  # background noise

    # Band powers by stage
    band_powers = {
        0: {"delta": 0.5, "theta": 1.0, "alpha": 2.0, "beta": 3.0},   # Wake
        1: {"delta": 1.0, "theta": 3.0, "alpha": 1.0, "beta": 1.0},   # N1
        2: {"delta": 2.0, "theta": 1.5, "alpha": 0.5, "beta": 0.5},   # N2
        3: {"delta": 5.0, "theta": 0.5, "alpha": 0.2, "beta": 0.2},   # N3
        4: {"delta": 1.0, "theta": 2.0, "alpha": 0.5, "beta": 2.0},   # REM
    }
    bands = {"delta": 2.0, "theta": 6.0, "alpha": 10.0, "beta": 20.0}
    stage_powers = band_powers.get(sleep_stage, band_powers[0])

    for band, freq in bands.items():
        power = stage_powers[band]
        phase = rng.uniform(0, 2 * np.pi)
        signal += power * np.sin(2 * np.pi * freq * t + phase) * rng.uniform(0.7, 1.3)

    # K-complex for N2
    if sleep_stage == 2 and rng.random() < 0.3:
        pos = rng.integers(100, n_samples - 100)
        signal[pos:pos + 100] += 15.0 * sp_signal.windows.gaussian(100, std=15)

    # Sleep spindles for N2
    if sleep_stage == 2 and rng.random() < 0.5:
        pos = rng.integers(50, n_samples - 150)
        dur = rng.integers(50, 150)
        spindle_t = np.linspace(0, dur / SFREQ, dur)
        env = sp_signal.windows.gaussian(dur, std=dur / 4)
        signal[pos:pos + dur] += 3.0 * env * np.sin(2 * np.pi * 12 * spindle_t)

    return signal * 1e-5  # Scale to realistic EEG amplitude (~µV order)


def generate_respiratory_signal(n_samples: int, severity: str, rng: np.random.Generator,
                                 ahi: float = None, subject_jitter: dict = None) -> np.ndarray:
    """Generate airflow-like respiratory signal. Continuous in AHI (see
    generate_spo2_signal docstring for why this replaced fixed lookups)."""
    subject_jitter = subject_jitter or {}
    rate_offset = subject_jitter.get("resp_rate_offset", 0.0)
    irregular_mult = subject_jitter.get("resp_irregular_mult", 1.0)
    apnea_prob_mult = subject_jitter.get("apnea_prob_mult", 1.0)

    if ahi is None:
        lo, hi = SEVERITY_AHI_RANGES[severity]
        ahi = (lo + hi) / 2
    ahi_frac = np.clip(ahi / 80.0, 0.0, 1.0)

    t = np.linspace(0, EPOCH_DURATION, n_samples)
    base_rate = (0.26 - 0.08 * ahi_frac) + rate_offset
    irregular = (0.02 + 0.20 * ahi_frac) * irregular_mult

    # Base breathing pattern
    freq_variation = rng.normal(base_rate, irregular, 5)
    sig = np.zeros(n_samples)
    for i, freq in enumerate(freq_variation):
        phase = rng.uniform(0, 2 * np.pi)
        seg_start = i * (n_samples // 5)
        seg_end = (i + 1) * (n_samples // 5)
        t_seg = t[seg_start:seg_end]
        sig[seg_start:seg_end] = np.sin(2 * np.pi * max(0.05, freq) * t_seg + phase)

    # Apnea events, probability scales continuously with AHI instead of a
    # hard Moderate/Severe-only rule
    apnea_prob = np.clip((0.05 + 0.55 * ahi_frac) * apnea_prob_mult, 0.0, 0.95)
    if rng.random() < apnea_prob:
        n_apneas = rng.integers(1, 4)
        for _ in range(n_apneas):
            start = rng.integers(0, max(1, n_samples - 300))
            dur = rng.integers(150, 300)
            sig[start:min(start + dur, n_samples)] *= rng.uniform(0.0, 0.15)  # near-zero airflow

    sig += rng.normal(0, 0.05, n_samples)
    return sig


def generate_emg_signal(n_samples: int, sleep_stage: int, rng: np.random.Generator) -> np.ndarray:
    """Generate submental EMG signal."""
    base_power = {0: 3.0, 1: 1.5, 2: 0.5, 3: 0.3, 4: 0.1}
    power = base_power.get(sleep_stage, 1.0)
    emg = rng.normal(0, power, n_samples)
    # REM atonia bursts
    if sleep_stage == 4 and rng.random() < 0.2:
        pos = rng.integers(0, n_samples // 2)
        emg[pos:pos + 50] += rng.normal(0, 5.0, 50)
    return emg


# ── Subject Generator ─────────────────────────────────────────────────────────

def generate_subject(subject_id: int, n_epochs: int = EPOCHS_PER_SUBJECT) -> dict:
    """Generate all signals and metadata for one synthetic subject."""
    rng = np.random.default_rng(SEED + subject_id * 137)

    # Sample AHI and severity for this subject
    severity = rng.choice(SEVERITY_LABELS, p=SEVERITY_PROBS)
    lo, hi = SEVERITY_AHI_RANGES[severity]
    ahi = round(float(rng.uniform(lo, hi)), 1)

    # Per-subject jitter so two subjects of the same severity bucket don't
    # produce near-identical signal statistics (this, plus making the
    # signal generators continuous functions of AHI, is what prevents the
    # severity classes from being trivially/perfectly separable).
    subject_jitter = {
        "base_offset": rng.normal(0, 0.6),
        "noise_mult": rng.uniform(0.7, 1.4),
        "desat_prob_mult": rng.uniform(0.6, 1.5),
        "desat_depth_mult": rng.uniform(0.7, 1.3),
        "resp_rate_offset": rng.normal(0, 0.015),
        "resp_irregular_mult": rng.uniform(0.7, 1.4),
        "apnea_prob_mult": rng.uniform(0.6, 1.5),
    }

    # Sleep stage sequence (realistic architecture)
    # Rough distribution: W(10%), N1(5%), N2(50%), N3(20%), REM(15%)
    stage_probs = [0.10, 0.05, 0.50, 0.20, 0.15]
    stages = rng.choice([0, 1, 2, 3, 4], size=n_epochs, p=stage_probs)

    epochs_data = {
        "SpO2":        np.zeros((n_epochs, SAMPLES_PER_EPOCH)),
        "EEG_FpzCz":   np.zeros((n_epochs, SAMPLES_PER_EPOCH)),
        "EEG_PzOz":    np.zeros((n_epochs, SAMPLES_PER_EPOCH)),
        "Resp":        np.zeros((n_epochs, SAMPLES_PER_EPOCH)),
        "EMG":         np.zeros((n_epochs, SAMPLES_PER_EPOCH)),
    }

    for i in range(n_epochs):
        epochs_data["SpO2"][i]      = generate_spo2_signal(SAMPLES_PER_EPOCH, severity, rng,
                                                             ahi=ahi, subject_jitter=subject_jitter)
        epochs_data["EEG_FpzCz"][i] = generate_eeg_signal(SAMPLES_PER_EPOCH, stages[i], rng)
        epochs_data["EEG_PzOz"][i]  = generate_eeg_signal(SAMPLES_PER_EPOCH, stages[i], rng)
        epochs_data["Resp"][i]       = generate_respiratory_signal(SAMPLES_PER_EPOCH, severity, rng,
                                                                     ahi=ahi, subject_jitter=subject_jitter)
        epochs_data["EMG"][i]        = generate_emg_signal(SAMPLES_PER_EPOCH, stages[i], rng)

    return {
        "subject_id":   subject_id,
        "severity":     severity,
        "ahi":          ahi,
        "sleep_stages": stages,
        "epoch_dict":   epochs_data,
        "ch_names":     list(epochs_data.keys()),
        "sfreq":        SFREQ,
        "n_epochs":     n_epochs,
        "epoch_duration": EPOCH_DURATION,
        "good_mask":    np.ones(n_epochs, dtype=bool),
        "artifact_mask": np.zeros(n_epochs, dtype=bool),
        "valid_mask":   np.ones(n_epochs, dtype=bool),
        "z_scores":     np.zeros(n_epochs),
    }


# ── Feature Extraction (self-contained for synthetic data) ───────────────────

def extract_features_from_epoch(epoch_dict: dict, epoch_idx: int, severity: str, ahi: float, sleep_stage: int) -> dict:
    """Extract compact feature set from one synthetic epoch."""
    from scipy.stats import skew, kurtosis as scipy_kurtosis

    feats = {"epoch_idx": epoch_idx, "severity": severity, "ahi": ahi,
             "sleep_stage": sleep_stage, "is_good_epoch": True}

    for ch, epochs_arr in epoch_dict.items():
        ep = epochs_arr[epoch_idx].copy()
        ep[~np.isfinite(ep)] = 0.0
        p = ch + "_"

        # Statistical
        feats[f"{p}mean"] = float(np.mean(ep))
        feats[f"{p}std"] = float(np.std(ep))
        feats[f"{p}skewness"] = float(skew(ep))
        feats[f"{p}kurtosis"] = float(scipy_kurtosis(ep))
        feats[f"{p}rms"] = float(np.sqrt(np.mean(ep ** 2)))
        feats[f"{p}p2p"] = float(np.max(ep) - np.min(ep))
        feats[f"{p}variance"] = float(np.var(ep))
        feats[f"{p}median"] = float(np.median(ep))
        feats[f"{p}iqr"] = float(np.percentile(ep, 75) - np.percentile(ep, 25))
        diff = np.diff(ep)
        feats[f"{p}zcr"] = float(np.sum(np.diff(np.sign(ep)) != 0) / len(ep))
        feats[f"{p}hjorth_mobility"] = float(np.std(diff) / (np.std(ep) + 1e-8))

        # Frequency
        try:
            freqs, psd = sp_signal.welch(ep, fs=SFREQ, nperseg=min(len(ep), 256))
            total = np.trapz(psd, freqs) + 1e-10
            for band, (flo, fhi) in [("delta", (0.5, 4)), ("theta", (4, 8)),
                                      ("alpha", (8, 13)), ("beta", (13, 30)), ("gamma", (30, 45))]:
                mask = (freqs >= flo) & (freqs <= fhi)
                bp = np.trapz(psd[mask], freqs[mask]) if mask.any() else 0.0
                feats[f"{p}bp_{band}"] = float(bp / total)
            feats[f"{p}dominant_freq"] = float(freqs[np.argmax(psd)])
        except Exception:
            pass

        # SpO2-specific
        if "SpO2" in ch:
            spo2 = ep if np.mean(ep) > 1.0 else ep * 100
            feats[f"spo2_mean"] = float(np.mean(spo2))
            feats[f"spo2_min"] = float(np.min(spo2))
            feats[f"spo2_pct_below_90"] = float(np.mean(spo2 < 90) * 100)
            feats[f"spo2_pct_below_95"] = float(np.mean(spo2 < 95) * 100)
            baseline = np.percentile(spo2, 90)
            drops = [max(0, baseline - v) for v in spo2]
            feats[f"spo2_odi4"] = float(sum(1 for d in drops if d >= 4))
            feats[f"spo2_odi3"] = float(sum(1 for d in drops if d >= 3))
            feats[f"spo2_max_drop"] = float(max(drops))

        # HRV proxy from Resp
        if "Resp" in ch:
            try:
                peaks, _ = sp_signal.find_peaks(ep, distance=int(SFREQ * 0.4))
                if len(peaks) > 2:
                    rr = np.diff(peaks) / SFREQ
                    rr = rr[(rr > 0.3) & (rr < 2.0)]
                    if len(rr) > 1:
                        feats["hrv_mean_rr"] = float(np.mean(rr))
                        feats["hrv_sdnn"] = float(np.std(rr))
                        feats["hrv_rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
                        feats["hrv_pnn50"] = float(np.mean(np.abs(np.diff(rr)) > 0.05))
            except Exception:
                pass

    # Ensure HRV defaults
    for k in ["hrv_mean_rr", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50"]:
        if k not in feats:
            feats[k] = 0.8 if "rr" in k else 0.04

    return feats


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ensure_dirs(config)
    np.random.seed(SEED)

    features_dir = Path(config["paths"]["features_data"])
    labels_dir = Path(config["paths"]["labels_data"])
    processed_dir = Path(config["paths"]["processed_data"])

    logger.info("=" * 60)
    logger.info("  SleepSense — Synthetic Data Generator")
    logger.info(f"  Subjects: {N_SUBJECTS} | Epochs/Subject: {EPOCHS_PER_SUBJECT}")
    logger.info("=" * 60)

    all_feature_dfs = []
    subject_summaries = []

    for sid in range(N_SUBJECTS):
        logger.info(f"\n[Subject {sid:02d}] Generating synthetic data...")
        subject = generate_subject(sid, n_epochs=EPOCHS_PER_SUBJECT)

        logger.info(f"[Subject {sid:02d}] AHI={subject['ahi']:.1f} | Severity={subject['severity']}")

        # Extract features
        rows = []
        for ep_idx in range(subject["n_epochs"]):
            feat = extract_features_from_epoch(
                subject["epoch_dict"], ep_idx,
                subject["severity"], subject["ahi"],
                int(subject["sleep_stages"][ep_idx])
            )
            feat["subject_id"] = sid
            rows.append(feat)

        df = pd.DataFrame(rows)
        df = df.replace([np.inf, -np.inf], np.nan)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

        # Save per-subject features
        subj_path = features_dir / f"subject_{sid:02d}_features.parquet"
        df.to_parquet(str(subj_path), index=False)

        # Save SpO2 signals for dashboard visualization
        spo2_path = processed_dir / f"subject_{sid:02d}_spo2.npy"
        np.save(str(spo2_path), subject["epoch_dict"]["SpO2"])

        # Save labels
        label_df = pd.DataFrame({
            "epoch_idx": range(subject["n_epochs"]),
            "subject_id": sid,
            "severity": subject["severity"],
            "ahi": subject["ahi"],
            "sleep_stage": subject["sleep_stages"],
        })
        label_path = labels_dir / f"subject_{sid:02d}_labels.parquet"
        label_df.to_parquet(str(label_path), index=False)

        all_feature_dfs.append(df)
        subject_summaries.append({
            "subject_id": sid, "severity": subject["severity"],
            "ahi": subject["ahi"], "n_epochs": subject["n_epochs"],
        })

        logger.info(f"[Subject {sid:02d}] Features: {df.shape[1]} cols | Saved → {subj_path.name}")

    # Combine all subjects
    logger.info("\nCombining all subjects...")
    combined = pd.concat(all_feature_dfs, ignore_index=True)

    # Flag SpO2 anomalies for ground truth in anomaly detection
    if "spo2_min" in combined.columns:
        combined["spo2_is_anomaly"] = (
            (combined["spo2_min"] < 90) |
            (combined.get("spo2_odi4", 0) > 0) |
            (combined.get("spo2_pct_below_95", 0) > 20)
        ).astype(int)
    else:
        combined["spo2_is_anomaly"] = 0

    combined_path = features_dir / "all_subjects_features.parquet"
    combined.to_parquet(str(combined_path), index=False)

    # Subject summary
    summary_df = pd.DataFrame(subject_summaries)
    summary_df.to_csv(str(labels_dir / "subject_summary.csv"), index=False)

    # Stats
    n_feat = len([c for c in combined.columns if c not in
                  ["epoch_idx", "subject_id", "severity", "ahi", "sleep_stage", "is_good_epoch", "spo2_is_anomaly"]])
    class_dist = combined["severity"].value_counts()

    logger.info("\n" + "=" * 60)
    logger.info("  Synthetic Data Generation Complete!")
    logger.info(f"  Total epochs: {len(combined):,}")
    logger.info(f"  Features per epoch: {n_feat}")
    logger.info(f"  Class distribution:\n{class_dist.to_string()}")
    logger.info(f"  Anomalous epochs: {combined['spo2_is_anomaly'].sum():,}")
    logger.info(f"  Saved to: {features_dir}")
    logger.info("=" * 60)

    return combined


if __name__ == "__main__":
    main()
