"""
preprocessor.py
---------------
Signal preprocessing pipeline for polysomnography data.
Steps: epoch segmentation, artifact detection, interpolation, bandpass+notch filtering.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from scipy import signal as sp_signal
from scipy.interpolate import interp1d
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logging

logger = setup_logging()
config = load_config()


def bandpass_filter(data: np.ndarray, lowcut: float, highcut: float, fs: float, order: int = 4) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 1e-6)
    high = min(highcut / nyq, 1.0 - 1e-6)
    b, a = sp_signal.butter(order, [low, high], btype="band")
    return sp_signal.filtfilt(b, a, data, axis=-1)


def notch_filter(data: np.ndarray, notch_freq: float, fs: float, quality: float = 30.0) -> np.ndarray:
    """Apply notch filter to remove powerline noise."""
    nyq = 0.5 * fs
    freq = notch_freq / nyq
    if freq >= 1.0:
        return data
    b, a = sp_signal.iirnotch(freq, quality)
    return sp_signal.filtfilt(b, a, data, axis=-1)


def interpolate_nans_1d(arr: np.ndarray, method: str = "linear") -> np.ndarray:
    """Interpolate NaN values in a 1D array."""
    nans = np.isnan(arr)
    if not np.any(nans):
        return arr
    x = np.arange(len(arr))
    valid = ~nans
    if valid.sum() < 2:
        arr_out = arr.copy()
        arr_out[nans] = 0.0
        return arr_out
    f = interp1d(x[valid], arr[valid], kind=method, fill_value="extrapolate", bounds_error=False)
    arr_out = arr.copy()
    arr_out[nans] = f(x[nans])
    return arr_out


def interpolate_signal(data: np.ndarray, method: str = "linear") -> np.ndarray:
    """Interpolate NaN values across all channels. data: (n_channels, n_samples) or (n_samples,)"""
    if data.ndim == 1:
        return interpolate_nans_1d(data, method)
    out = data.copy().astype(float)
    for ch in range(data.shape[0]):
        out[ch] = interpolate_nans_1d(data[ch], method)
    return out


def detect_artifacts_zscore(epoch: np.ndarray, threshold: float = None) -> Tuple[bool, float]:
    """Detect artifacts using z-score amplitude thresholding. Returns (is_artifact, max_z)."""
    threshold = threshold or config["preprocessing"]["artifact_threshold"]
    if np.all(np.isnan(epoch)):
        return True, np.inf
    epoch_clean = epoch[~np.isnan(epoch)]
    if len(epoch_clean) < 10:
        return True, np.inf
    z_scores = np.abs((epoch_clean - np.mean(epoch_clean)) / (np.std(epoch_clean) + 1e-8))
    max_z = float(np.max(z_scores))
    flat = np.std(epoch_clean) < 1e-10
    return (max_z > threshold or flat), max_z


def detect_artifacts_batch(epochs: np.ndarray, threshold: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """Detect artifacts for all epochs (n_epochs, n_samples). Returns (artifact_mask, max_z_scores)."""
    threshold = threshold or config["preprocessing"]["artifact_threshold"]
    n_epochs = epochs.shape[0]
    artifact_mask = np.zeros(n_epochs, dtype=bool)
    max_z_scores = np.zeros(n_epochs)
    for i in range(n_epochs):
        art, mz = detect_artifacts_zscore(epochs[i], threshold)
        artifact_mask[i] = art
        max_z_scores[i] = mz
    n_art = artifact_mask.sum()
    logger.info(f"Artifacts: {n_art}/{n_epochs} epochs ({100*n_art/n_epochs:.1f}%)")
    return artifact_mask, max_z_scores


def segment_signal(signal: np.ndarray, sfreq: float, epoch_duration: float = None, overlap: float = None) -> np.ndarray:
    """Segment 1D signal into epochs. Returns (n_epochs, samples_per_epoch)."""
    epoch_duration = epoch_duration or config["preprocessing"]["epoch_duration"]
    overlap = overlap if overlap is not None else config["preprocessing"]["overlap"]
    samples_per_epoch = int(epoch_duration * sfreq)
    step = int((epoch_duration - overlap) * sfreq)
    if len(signal) < samples_per_epoch:
        return np.array([]).reshape(0, samples_per_epoch)
    n_epochs = (len(signal) - samples_per_epoch) // step + 1
    return np.stack([signal[i * step: i * step + samples_per_epoch] for i in range(n_epochs)])


def segment_multichannel(signals: np.ndarray, ch_names: List[str], sfreq: float, epoch_duration: float = None, overlap: float = None) -> Dict[str, np.ndarray]:
    """Segment all channels. Returns dict: channel_name -> (n_epochs, samples_per_epoch)."""
    result = {}
    for i, ch in enumerate(ch_names):
        result[ch] = segment_signal(signals[i], sfreq, epoch_duration, overlap)
    lengths = [v.shape[0] for v in result.values() if len(v) > 0]
    if lengths:
        min_epochs = min(lengths)
        result = {k: v[:min_epochs] for k, v in result.items() if len(v) > 0}
        logger.info(f"Segmented {len(ch_names)} channels → {min_epochs} epochs each")
    return result


def epoch_quality_check(epoch: np.ndarray, min_valid_fraction: float = None) -> Tuple[bool, float]:
    """Check epoch quality by fraction of valid samples. Returns (is_valid, valid_fraction)."""
    min_valid_fraction = min_valid_fraction or config["preprocessing"]["min_valid_fraction"]
    total = len(epoch)
    valid = np.sum(~np.isnan(epoch) & np.isfinite(epoch))
    frac = valid / total
    return frac >= min_valid_fraction, float(frac)


def preprocess_subject(subject_data: Dict, save_dir: str = None) -> Dict:
    """
    Full preprocessing pipeline for one subject.
    Steps: interpolate → bandpass → notch → segment → artifact detect → quality check.
    Returns preprocessed dict with epoch arrays and quality masks.
    """
    sid = subject_data["subject_id"]
    signals = subject_data["signals"].copy().astype(float)
    ch_names = subject_data["ch_names"]
    sfreq = subject_data["sfreq"]
    hypnogram = subject_data.get("hypnogram", None)
    pp_cfg = config["preprocessing"]

    logger.info(f"[Subject {sid:02d}] Starting preprocessing...")

    signals = interpolate_signal(signals, method=pp_cfg["interpolation_method"])

    try:
        signals = bandpass_filter(signals, pp_cfg["bandpass_low"], pp_cfg["bandpass_high"], sfreq)
    except Exception as e:
        logger.warning(f"[Subject {sid:02d}] Bandpass failed: {e}")

    try:
        signals = notch_filter(signals, pp_cfg["notch_freq"], sfreq)
    except Exception as e:
        logger.warning(f"[Subject {sid:02d}] Notch filter failed: {e}")

    epoch_dict = segment_multichannel(signals, ch_names, sfreq)
    if not epoch_dict:
        logger.error(f"[Subject {sid:02d}] No epochs produced.")
        return {}

    n_epochs = next(iter(epoch_dict.values())).shape[0]

    eeg_chs = [c for c in ch_names if "EEG" in c or "eeg" in c]
    ref_ch = eeg_chs[0] if (eeg_chs and eeg_chs[0] in epoch_dict) else list(epoch_dict.keys())[0]
    art_mask, z_scores = detect_artifacts_batch(epoch_dict[ref_ch], pp_cfg["artifact_threshold"])
    valid_mask = np.array([epoch_quality_check(epoch_dict[ref_ch][i], pp_cfg["min_valid_fraction"])[0] for i in range(n_epochs)])
    good_mask = valid_mask & ~art_mask

    stage_per_epoch = np.full(n_epochs, -1, dtype=int)
    if hypnogram is not None and not hypnogram.empty:
        ep_dur = pp_cfg["epoch_duration"]
        for ep_idx in range(n_epochs):
            ep_onset = ep_idx * ep_dur
            mask = (hypnogram["onset"] <= ep_onset) & (hypnogram["onset"] + hypnogram["duration"] > ep_onset)
            if mask.any():
                stage_per_epoch[ep_idx] = int(hypnogram.loc[mask, "stage_int"].iloc[0])

    n_good = good_mask.sum()
    logger.info(f"[Subject {sid:02d}] {n_epochs} epochs | {n_good} good ({100*n_good/n_epochs:.1f}%)")

    result = {
        "subject_id": sid, "epoch_dict": epoch_dict, "ch_names": ch_names,
        "sfreq": sfreq, "n_epochs": n_epochs, "artifact_mask": art_mask,
        "valid_mask": valid_mask, "good_mask": good_mask, "z_scores": z_scores,
        "sleep_stages": stage_per_epoch, "epoch_duration": pp_cfg["epoch_duration"],
        "hypnogram": hypnogram,
    }

    if save_dir:
        save_preprocessed(result, save_dir)
    return result


def preprocess_all_subjects(subjects: List[Dict], save_dir: str = None) -> List[Dict]:
    """Preprocess all subjects and return list of preprocessed dicts."""
    save_dir = save_dir or config["paths"]["processed_data"]
    results = []
    for sub in subjects:
        try:
            r = preprocess_subject(sub, save_dir=save_dir)
            if r:
                results.append(r)
        except Exception as e:
            logger.error(f"Error preprocessing subject {sub.get('subject_id','?')}: {e}")
    logger.info(f"Preprocessed {len(results)}/{len(subjects)} subjects.")
    return results


def save_preprocessed(data: Dict, save_dir: str):
    """Save preprocessed epochs to .npz."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    sid = data["subject_id"]
    out_path = Path(save_dir) / f"subject_{sid:02d}_preprocessed.npz"
    arrays = {f"epoch_{ch}": arr for ch, arr in data["epoch_dict"].items()}
    arrays.update({
        "artifact_mask": data["artifact_mask"], "valid_mask": data["valid_mask"],
        "good_mask": data["good_mask"], "z_scores": data["z_scores"],
        "sleep_stages": data["sleep_stages"], "ch_names": np.array(data["ch_names"]),
        "sfreq": np.array([data["sfreq"]]), "n_epochs": np.array([data["n_epochs"]]),
    })
    np.savez_compressed(str(out_path), **arrays)
    logger.info(f"[Subject {sid:02d}] Saved → {out_path}")


def load_preprocessed(subject_id: int, save_dir: str = None) -> Dict:
    """Load preprocessed data from .npz file."""
    save_dir = save_dir or config["paths"]["processed_data"]
    path = Path(save_dir) / f"subject_{subject_id:02d}_preprocessed.npz"
    if not path.exists():
        raise FileNotFoundError(f"Preprocessed file not found: {path}")
    data = np.load(str(path), allow_pickle=True)
    ch_names = list(data["ch_names"])
    epoch_dict = {ch: data[f"epoch_{ch}"] for ch in ch_names if f"epoch_{ch}" in data}
    return {
        "subject_id": subject_id, "epoch_dict": epoch_dict, "ch_names": ch_names,
        "sfreq": float(data["sfreq"][0]), "n_epochs": int(data["n_epochs"][0]),
        "artifact_mask": data["artifact_mask"], "valid_mask": data["valid_mask"],
        "good_mask": data["good_mask"], "z_scores": data["z_scores"],
        "sleep_stages": data["sleep_stages"],
    }
