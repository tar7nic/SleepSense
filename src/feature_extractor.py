"""
feature_extractor.py
---------------------
Extracts 50+ features per epoch from preprocessed polysomnography signals.

Feature groups:
  - Statistical (12): mean, std, skewness, kurtosis, RMS, ZCR, p2p, variance, median, IQR, Hjorth mobility/complexity
  - Frequency-domain (10): band powers (delta/theta/alpha/beta/gamma), spectral entropy, dominant freq, centroid, rolloff, edge
  - SpO2-specific (9): mean, min, ODI3, ODI4, %<90, %<95, desat count, max drop, avg duration
  - HRV proxy (7): mean RR, SDNN, RMSSD, pNN50, LF, HF, LF/HF
  - Cross-channel (5+): EEG complexity, EMG power, respiratory irregularity
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logging

logger = setup_logging()
config = load_config()


def _channel_role(ch_name: str) -> str:
    """
    Classify a channel by its role using the dataset's config-declared
    channel names first (robust across datasets), falling back to
    substring matching only as a last resort.

    The previous version matched roles by hardcoded substrings like
    "EEG"/"Resp"/"airflow" baked in from Sleep-EDF's channel naming.
    UCDDB names its channels differently (e.g. EEG -> 'C3A2'/'C4A1',
    airflow -> 'Flow'), so those substring checks silently matched
    nothing and entire feature groups (HRV-proxy, cross-channel) were
    produced as their fallback defaults for every epoch instead of
    being computed from the real signal.
    """
    name_l = ch_name.lower()
    sig_cfg = config.get("signals", {})

    spo2_ch = str(sig_cfg.get("spo2_channel", "")).lower()
    airflow_ch = str(sig_cfg.get("airflow_channel", "")).lower()
    emg_ch = str(sig_cfg.get("emg_channel", "")).lower()
    eeg_chs = [str(c).lower() for c in sig_cfg.get("eeg_channels", [])]

    if name_l == spo2_ch or any(k in name_l for k in ["spo2", "sao2", "oxygen"]):
        return "spo2"
    if name_l == airflow_ch or any(k in name_l for k in ["resp", "airflow", "flow"]):
        return "resp"
    if name_l == emg_ch or "emg" in name_l:
        return "emg"
    if name_l in eeg_chs or "eeg" in name_l:
        return "eeg"
    return "other"


# ── Statistical Features ──────────────────────────────────────────────────────

def extract_statistical(epoch: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """Extract 12 statistical features from a single epoch."""
    e = epoch[np.isfinite(epoch)]
    if len(e) == 0:
        e = np.zeros(10)

    p = prefix + "_" if prefix else ""
    diff = np.diff(e) if len(e) > 1 else np.zeros(1)

    # Hjorth parameters
    mob = np.std(diff) / (np.std(e) + 1e-8)
    diff2 = np.diff(diff) if len(diff) > 1 else np.zeros(1)
    comp = (np.std(diff2) / (np.std(diff) + 1e-8)) / (mob + 1e-8)

    # Zero crossing rate
    zcr = np.sum(np.diff(np.sign(e)) != 0) / len(e) if len(e) > 1 else 0.0

    return {
        f"{p}mean":               float(np.mean(e)),
        f"{p}std":                float(np.std(e)),
        f"{p}skewness":           float(skew(e)),
        f"{p}kurtosis":           float(kurtosis(e)),
        f"{p}rms":                float(np.sqrt(np.mean(e ** 2))),
        f"{p}zcr":                float(zcr),
        f"{p}p2p":                float(np.max(e) - np.min(e)),
        f"{p}variance":           float(np.var(e)),
        f"{p}median":             float(np.median(e)),
        f"{p}iqr":                float(np.percentile(e, 75) - np.percentile(e, 25)),
        f"{p}hjorth_mobility":    float(mob),
        f"{p}hjorth_complexity":  float(comp),
    }


# ── Frequency-Domain Features ─────────────────────────────────────────────────

def extract_frequency(epoch: np.ndarray, sfreq: float, prefix: str = "") -> Dict[str, float]:
    """Extract 10 frequency-domain features using Welch PSD."""
    e = epoch.copy()
    e[~np.isfinite(e)] = 0.0

    p = prefix + "_" if prefix else ""
    bands = config["features"]["freq_bands"]

    try:
        freqs, psd = sp_signal.welch(e, fs=sfreq, nperseg=min(len(e), 256))
    except Exception:
        freqs = np.linspace(0, sfreq / 2, 128)
        psd = np.zeros_like(freqs)

    total_power = np.trapezoid(psd, freqs) + 1e-10
    features = {}

    # Band powers
    for band_name, (flo, fhi) in bands.items():
        mask = (freqs >= flo) & (freqs <= fhi)
        bp = np.trapezoid(psd[mask], freqs[mask]) if mask.any() else 0.0
        features[f"{p}bp_{band_name}"] = float(bp / total_power)

    # Spectral entropy
    psd_norm = psd / (total_power + 1e-10)
    psd_norm = psd_norm[psd_norm > 0]
    spec_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))
    features[f"{p}spectral_entropy"] = float(spec_entropy)

    # Dominant frequency
    features[f"{p}dominant_freq"] = float(freqs[np.argmax(psd)])

    # Spectral centroid
    features[f"{p}spectral_centroid"] = float(np.sum(freqs * psd) / (np.sum(psd) + 1e-10))

    # Spectral rolloff (95th percentile cumulative power)
    cumulative = np.cumsum(psd)
    rolloff_thresh = 0.95 * cumulative[-1]
    rolloff_idx = np.searchsorted(cumulative, rolloff_thresh)
    features[f"{p}spectral_rolloff"] = float(freqs[min(rolloff_idx, len(freqs) - 1)])

    # Spectral edge frequency (90th percentile)
    edge_idx = np.searchsorted(cumulative, 0.90 * cumulative[-1])
    features[f"{p}spectral_edge"] = float(freqs[min(edge_idx, len(freqs) - 1)])

    return features


# ── SpO2 Features ─────────────────────────────────────────────────────────────

def extract_spo2_features(spo2_epoch: np.ndarray, prefix: str = "spo2") -> Dict[str, float]:
    """
    Extract 9 SpO2-specific features from one epoch.
    spo2_epoch: 1D array of SpO2 values (0–100 %)
    """
    e = spo2_epoch[np.isfinite(spo2_epoch)]
    if len(e) == 0:
        e = np.full(10, 95.0)

    p = prefix + "_" if prefix else ""
    drop_thresh3 = 3.0   # ODI3
    drop_thresh4 = 4.0   # ODI4

    mean_spo2 = float(np.mean(e))
    min_spo2 = float(np.min(e))

    # Desaturation events: drops >= threshold from local baseline
    baseline = np.percentile(e, 90)  # typical "normal" level

    def count_desats(arr, drop_thresh):
        """Count desaturation events (drops of >= drop_thresh from running baseline)."""
        events = 0
        in_desat = False
        desat_start = None
        drops = []
        durations = []
        for i, val in enumerate(arr):
            if not in_desat and (baseline - val) >= drop_thresh:
                in_desat = True
                desat_start = i
            elif in_desat and (baseline - val) < drop_thresh:
                in_desat = False
                events += 1
                drops.append(baseline - np.min(arr[desat_start:i]))
                durations.append(i - desat_start)
        return events, drops, durations

    odi3_count, drops3, durs3 = count_desats(e, drop_thresh3)
    odi4_count, drops4, durs4 = count_desats(e, drop_thresh4)

    pct_below_90 = float(np.mean(e < 90.0) * 100)
    pct_below_95 = float(np.mean(e < 95.0) * 100)
    max_drop = float(max(drops4)) if drops4 else 0.0
    avg_dur = float(np.mean(durs4)) if durs4 else 0.0

    return {
        f"{p}mean":                float(mean_spo2),
        f"{p}min":                 float(min_spo2),
        f"{p}odi3":                float(odi3_count),
        f"{p}odi4":                float(odi4_count),
        f"{p}pct_below_90":        pct_below_90,
        f"{p}pct_below_95":        pct_below_95,
        f"{p}desaturation_count":  float(odi4_count),
        f"{p}max_desaturation_drop": max_drop,
        f"{p}avg_desaturation_duration": avg_dur,
    }


# ── HRV Proxy Features ────────────────────────────────────────────────────────

def extract_hrv_proxy(epoch: np.ndarray, sfreq: float, prefix: str = "hrv") -> Dict[str, float]:
    """
    Extract 7 HRV-proxy features from a respiratory or EMG signal.
    Detects R-R intervals from peaks (simulating HRV from available signals).
    """
    e = epoch.copy()
    e[~np.isfinite(e)] = 0.0
    p = prefix + "_" if prefix else ""

    try:
        min_dist = max(int(sfreq * 0.4), 1)  # 0.4s minimum between beats (150 bpm max)
        peaks, _ = sp_signal.find_peaks(e, distance=min_dist, height=np.percentile(e, 60))
    except Exception:
        peaks = np.array([])

    if len(peaks) < 3:
        # Return physiologically plausible defaults
        return {
            f"{p}mean_rr": 0.85, f"{p}sdnn": 0.05, f"{p}rmssd": 0.04,
            f"{p}pnn50": 0.1, f"{p}lf_power": 0.3, f"{p}hf_power": 0.3,
            f"{p}lf_hf_ratio": 1.0,
        }

    rr = np.diff(peaks) / sfreq  # in seconds
    rr = rr[(rr > 0.3) & (rr < 2.0)]  # physiological range

    if len(rr) < 2:
        return {
            f"{p}mean_rr": 0.85, f"{p}sdnn": 0.05, f"{p}rmssd": 0.04,
            f"{p}pnn50": 0.1, f"{p}lf_power": 0.3, f"{p}hf_power": 0.3,
            f"{p}lf_hf_ratio": 1.0,
        }

    mean_rr = float(np.mean(rr))
    sdnn = float(np.std(rr))
    rmssd = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    pnn50 = float(np.mean(np.abs(np.diff(rr)) > 0.05))

    # Frequency domain HRV via Lomb-Scargle or Welch on evenly-resampled RR
    try:
        t_peaks = peaks[1:] / sfreq
        t_resamp = np.arange(t_peaks[0], t_peaks[-1], 1.0 / 4.0)  # 4 Hz resample
        if len(t_resamp) > 8:
            from scipy.interpolate import interp1d as itp
            rr_interp = itp(t_peaks, rr, kind="linear", fill_value="extrapolate")(t_resamp)
            freqs, psd = sp_signal.welch(rr_interp, fs=4.0, nperseg=min(len(rr_interp), 32))
            lf_mask = (freqs >= 0.04) & (freqs <= 0.15)
            hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
            lf_power = float(np.trapezoid(psd[lf_mask], freqs[lf_mask])) if lf_mask.any() else 0.3
            hf_power = float(np.trapezoid(psd[hf_mask], freqs[hf_mask])) if hf_mask.any() else 0.3
            lf_hf = float(lf_power / (hf_power + 1e-8))
        else:
            lf_power, hf_power, lf_hf = 0.3, 0.3, 1.0
    except Exception:
        lf_power, hf_power, lf_hf = 0.3, 0.3, 1.0

    return {
        f"{p}mean_rr": mean_rr, f"{p}sdnn": sdnn, f"{p}rmssd": rmssd,
        f"{p}pnn50": pnn50, f"{p}lf_power": lf_power, f"{p}hf_power": hf_power,
        f"{p}lf_hf_ratio": lf_hf,
    }


# ── Cross-Channel / Meta Features ─────────────────────────────────────────────

def extract_cross_channel(epoch_dict: Dict[str, np.ndarray], epoch_idx: int, sfreq: float) -> Dict[str, float]:
    """Extract 5 cross-channel features for an epoch."""
    features = {}

    def get_ep(role):
        for k in epoch_dict:
            if _channel_role(k) == role and epoch_idx < len(epoch_dict[k]):
                return epoch_dict[k][epoch_idx]
        return None

    # EMG power (muscle activity proxy)
    emg_ep = get_ep("emg")
    if emg_ep is not None:
        emg_e = emg_ep[np.isfinite(emg_ep)]
        features["cross_emg_power"] = float(np.mean(emg_e ** 2)) if len(emg_e) > 0 else 0.0

    # Respiratory irregularity (airflow signal)
    resp_ep = get_ep("resp")
    if resp_ep is not None:
        re = resp_ep[np.isfinite(resp_ep)]
        if len(re) > 2:
            features["cross_resp_irregularity"] = float(np.std(np.diff(re)) / (np.mean(np.abs(re)) + 1e-8))
            features["cross_resp_amplitude"] = float(np.max(re) - np.min(re))
        else:
            features["cross_resp_irregularity"] = 0.0
            features["cross_resp_amplitude"] = 0.0

    # EEG delta/beta ratio (arousal index proxy)
    eeg_ep = get_ep("eeg")
    if eeg_ep is not None:
        try:
            freqs, psd = sp_signal.welch(eeg_ep, fs=sfreq, nperseg=min(len(eeg_ep), 256))
            delta_p = np.trapezoid(psd[(freqs >= 0.5) & (freqs <= 4)], freqs[(freqs >= 0.5) & (freqs <= 4)])
            beta_p = np.trapezoid(psd[(freqs >= 13) & (freqs <= 30)], freqs[(freqs >= 13) & (freqs <= 30)])
            features["cross_delta_beta_ratio"] = float(delta_p / (beta_p + 1e-10))
        except Exception:
            features["cross_delta_beta_ratio"] = 1.0

    # Fill missing cross-channel features
    for key in ["cross_emg_power", "cross_resp_irregularity", "cross_resp_amplitude", "cross_delta_beta_ratio"]:
        if key not in features:
            features[key] = 0.0

    return features


# ── Master Feature Extractor ──────────────────────────────────────────────────

def extract_features_for_epoch(epoch_dict: Dict[str, np.ndarray], epoch_idx: int, sfreq: float) -> Dict[str, float]:
    """
    Extract all features for a single epoch.
    Returns flat dict of feature_name -> value.
    """
    features = {}

    for ch_name, epochs_arr in epoch_dict.items():
        if epoch_idx >= len(epochs_arr):
            continue
        ep = epochs_arr[epoch_idx]
        # Sanitize channel name for use as prefix
        prefix = ch_name.replace(" ", "_").replace("-", "_").replace("/", "_")

        # Statistical
        features.update(extract_statistical(ep, prefix=prefix))

        # Frequency domain
        features.update(extract_frequency(ep, sfreq, prefix=prefix))

        # SpO2 specific (if this is an SpO2-like channel)
        if _channel_role(ch_name) == "spo2":
            spo2_scaled = ep * 100 if np.max(ep[np.isfinite(ep)], initial=0) <= 1.0 else ep
            features.update(extract_spo2_features(spo2_scaled, prefix="spo2"))

        # HRV proxy (from respiratory, EEG, or EMG channel — any quasi-periodic signal)
        if _channel_role(ch_name) in ("resp", "eeg", "emg"):
            features.update(extract_hrv_proxy(ep, sfreq, prefix=f"hrv_{prefix}"))

    # Cross-channel features
    features.update(extract_cross_channel(epoch_dict, epoch_idx, sfreq))

    return features


def extract_features_subject(preprocessed: Dict, save_dir: str = None) -> pd.DataFrame:
    """
    Extract features for all epochs of one subject.
    Returns DataFrame: (n_epochs, n_features + metadata columns).
    """
    sid = preprocessed["subject_id"]
    epoch_dict = preprocessed["epoch_dict"]
    sfreq = preprocessed["sfreq"]
    n_epochs = preprocessed["n_epochs"]
    good_mask = preprocessed.get("good_mask", np.ones(n_epochs, dtype=bool))
    sleep_stages = preprocessed.get("sleep_stages", np.full(n_epochs, -1))

    logger.info(f"[Subject {sid}] Extracting features for {n_epochs} epochs...")

    rows = []
    for i in range(n_epochs):
        feat = extract_features_for_epoch(epoch_dict, i, sfreq)
        feat["epoch_idx"] = i
        feat["subject_id"] = sid
        feat["is_good_epoch"] = bool(good_mask[i])
        feat["sleep_stage"] = int(sleep_stages[i])
        rows.append(feat)

    df = pd.DataFrame(rows)

    # Clean: replace inf with NaN, then fill NaN with column mean
    df = df.replace([np.inf, -np.inf], np.nan)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    logger.info(f"[Subject {sid}] Features extracted: {df.shape[1]} features × {df.shape[0]} epochs")

    if save_dir:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        out_path = Path(save_dir) / f"subject_{sid}_features.parquet"
        df.to_parquet(str(out_path), index=False)
        logger.info(f"[Subject {sid}] Saved features → {out_path}")

    return df


def extract_features_all_subjects(preprocessed_list: List[Dict], save_dir: str = None) -> pd.DataFrame:
    """Extract features for all subjects and combine into one DataFrame."""
    save_dir = save_dir or config["paths"]["features_data"]
    dfs = []
    for pp in preprocessed_list:
        try:
            df = extract_features_subject(pp, save_dir=save_dir)
            dfs.append(df)
        except Exception as e:
            logger.error(f"Feature extraction failed for subject {pp.get('subject_id','?')}: {e}")

    if not dfs:
        logger.warning("No features extracted from any subject.")
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    logger.info(f"Combined features: {combined.shape[0]} epochs × {combined.shape[1]} features")

    # Save combined
    combined_path = Path(save_dir) / "all_subjects_features.parquet"
    combined.to_parquet(str(combined_path), index=False)
    logger.info(f"Saved combined features → {combined_path}")

    return combined