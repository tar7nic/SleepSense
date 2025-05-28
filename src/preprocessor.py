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


def detect_artifacts_batch(epochs: np.ndarray, threshold: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect artifacts across all epochs (n_epochs, samples_per_epoch).

    The previous implementation flagged an epoch as an artifact if ANY
    single sample inside it exceeded a per-epoch self-referential z-score
    (computed from that same epoch's own mean/std) of 3.5. That's not a
    meaningful artifact test on real biosignals: EEG/EOG/EMG routinely
    contain brief, perfectly normal high-amplitude transients (K-complexes,
    eye movements, muscle twitches) that exceed 3.5 SD of their *own*
    30-second window — on real UCDDB recordings this flagged ~98% of
    epochs as "artifacts", which is obviously wrong.

    Standard practice instead compares each epoch's overall amplitude to
    the distribution of amplitudes across ALL epochs of that channel/night
    (robust z-score via median + MAD), flagging epochs that are extreme
    *relative to the rest of the recording* — which is what an artifact
    actually is. We use peak-to-peak amplitude as the per-epoch summary
    statistic, plus a flatline check for dead/disconnected channels.

    Returns (artifact_mask, robust_z_scores).
    """
    threshold = threshold or config["preprocessing"]["artifact_threshold"]
    n_epochs = epochs.shape[0]

    p2p = np.array([
        np.ptp(e[np.isfinite(e)]) if np.any(np.isfinite(e)) else np.inf
        for e in epochs
    ])
    finite_p2p = p2p[np.isfinite(p2p)]

    if len(finite_p2p) < 2:
        artifact_mask = np.ones(n_epochs, dtype=bool)
        return artifact_mask, np.full(n_epochs, np.inf)

    median = np.median(finite_p2p)
    mad = np.median(np.abs(finite_p2p - median)) + 1e-8
    # 1.4826x scales MAD to be comparable to a standard deviation under
    # normality, so `threshold` keeps the same rough meaning as before.
    robust_z = np.abs(p2p - median) / (1.4826 * mad)

    flat = np.array([np.std(e[np.isfinite(e)]) < 1e-10 if np.any(np.isfinite(e)) else True for e in epochs])
    artifact_mask = (robust_z > threshold) | flat | ~np.isfinite(p2p)

    n_art = artifact_mask.sum()
    logger.info(f"Artifacts: {n_art}/{n_epochs} epochs ({100*n_art/n_epochs:.1f}%)")
    return artifact_mask, robust_z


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


def classify_channel(ch_name: str, cfg: dict = None) -> str:
    """
    Classify a channel as 'spo2', 'resp', or 'neuro' (EEG/EOG/EMG/etc.)
    using the config's named channels first, falling back to substring
    matching for robustness across datasets.
    """
    cfg = cfg or config
    name_l = ch_name.lower()
    spo2_ch = str(cfg["signals"].get("spo2_channel", "")).lower()
    airflow_ch = str(cfg["signals"].get("airflow_channel", "")).lower()

    if (spo2_ch and spo2_ch == name_l) or any(k in name_l for k in ["spo2", "sao2", "oxygen"]):
        return "spo2"
    if (airflow_ch and airflow_ch == name_l) or any(k in name_l for k in ["resp", "airflow", "flow"]):
        return "resp"
    return "neuro"


def filter_signals_by_channel_type(signals: np.ndarray, ch_names: List[str], sfreq: float, pp_cfg: dict) -> np.ndarray:
    """
    Apply bandpass/notch filtering PER CHANNEL TYPE instead of uniformly.

    The original implementation ran every channel through the same
    0.5-45 Hz EEG-oriented bandpass + 50 Hz notch. That's wrong for two
    of the three signal types we actually care about here:
      - SpO2 is a slow saturation trace (the desaturation events we want
        to detect/feature-ize ARE its low-frequency content) — bandpassing
        it like EEG would distort or remove the very signal of interest.
        We leave it unfiltered (only interpolated for gaps).
      - Respiration/airflow has a fundamental frequency around
        0.2-0.4 Hz (12-24 breaths/min), which sits BELOW the 0.5 Hz
        EEG highpass cutoff — applying that filter would attenuate the
        breathing waveform itself. We use a respiration-appropriate
        passband instead.
      - EEG/EOG/EMG keep the original 0.5-45 Hz bandpass + notch.
    """
    out = signals.copy().astype(float)
    for i, ch in enumerate(ch_names):
        ch_type = classify_channel(ch)
        try:
            if ch_type == "spo2":
                continue  # no filtering — preserve desaturation dynamics
            elif ch_type == "resp":
                out[i] = bandpass_filter(out[i], 0.05, 2.0, sfreq)
            else:
                out[i] = bandpass_filter(out[i], pp_cfg["bandpass_low"], pp_cfg["bandpass_high"], sfreq)
                out[i] = notch_filter(out[i], pp_cfg["notch_freq"], sfreq)
        except Exception as e:
            logger.warning(f"Filtering failed for channel {ch} ({ch_type}): {e}")
    return out


def preprocess_subject(subject_data: Dict, save_dir: str = None) -> Dict:
    """
    Full preprocessing pipeline for one subject.
    Steps: interpolate → per-channel-type filter → segment → artifact detect → quality check.
    Returns preprocessed dict with epoch arrays and quality masks.
    """
    sid = subject_data["subject_id"]
    signals = subject_data["signals"].copy().astype(float)
    ch_names = subject_data["ch_names"]
    sfreq = subject_data["sfreq"]
    hypnogram = subject_data.get("hypnogram", None)
    pp_cfg = config["preprocessing"]

    logger.info(f"[Subject {sid}] Starting preprocessing...")

    signals = interpolate_signal(signals, method=pp_cfg["interpolation_method"])
    signals = filter_signals_by_channel_type(signals, ch_names, sfreq, pp_cfg)

    epoch_dict = segment_multichannel(signals, ch_names, sfreq)
    if not epoch_dict:
        logger.error(f"[Subject {sid}] No epochs produced.")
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
    logger.info(f"[Subject {sid}] {n_epochs} epochs | {n_good} good ({100*n_good/n_epochs:.1f}%)")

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
    out_path = Path(save_dir) / f"subject_{sid}_preprocessed.npz"
    arrays = {f"epoch_{ch}": arr for ch, arr in data["epoch_dict"].items()}
    arrays.update({
        "artifact_mask": data["artifact_mask"], "valid_mask": data["valid_mask"],
        "good_mask": data["good_mask"], "z_scores": data["z_scores"],
        "sleep_stages": data["sleep_stages"], "ch_names": np.array(data["ch_names"]),
        "sfreq": np.array([data["sfreq"]]), "n_epochs": np.array([data["n_epochs"]]),
    })
    np.savez_compressed(str(out_path), **arrays)
    logger.info(f"[Subject {sid}] Saved → {out_path}")


def load_preprocessed(subject_id, save_dir: str = None) -> Dict:
    """Load preprocessed data from .npz file."""
    save_dir = save_dir or config["paths"]["processed_data"]
    path = Path(save_dir) / f"subject_{subject_id}_preprocessed.npz"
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