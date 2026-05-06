"""
data_loader.py
--------------
Handles downloading Sleep-EDF recordings from PhysioNet,
loading raw EDF files, parsing annotations, and
assigning AHI-based severity labels.
"""

import os
import mne
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import urllib.request
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logging

logger = setup_logging()
config = load_config()


# ── Sleep-EDF subject file mapping ──────────────────────────────────────────
# Sleep-EDF Cassette: SC4ssNEO-PSG.edf (signal) + SC4ssNEO-Hypnogram.edf (labels)
# ss = subject ID (00–19), N = night (1 or 2), E = eyes open session

SLEEP_EDF_FILES = {
    0:  ("SC4001E0-PSG.edf", "SC4001EC-Hypnogram.edf"),
    1:  ("SC4002E0-PSG.edf", "SC4002EC-Hypnogram.edf"),
    2:  ("SC4011E0-PSG.edf", "SC4011EC-Hypnogram.edf"),
    3:  ("SC4012E0-PSG.edf", "SC4012EC-Hypnogram.edf"),
    4:  ("SC4021E0-PSG.edf", "SC4021EC-Hypnogram.edf"),
    5:  ("SC4022E0-PSG.edf", "SC4022EC-Hypnogram.edf"),
    6:  ("SC4031E0-PSG.edf", "SC4031EC-Hypnogram.edf"),
    7:  ("SC4032E0-PSG.edf", "SC4032EC-Hypnogram.edf"),
    8:  ("SC4041E0-PSG.edf", "SC4041EC-Hypnogram.edf"),
    9:  ("SC4042E0-PSG.edf", "SC4042EC-Hypnogram.edf"),
}

# Sleep stage mapping from annotation strings to integers
SLEEP_STAGE_MAP = {
    "Sleep stage W":  0,   # Wake
    "Sleep stage 1":  1,   # N1
    "Sleep stage 2":  2,   # N2
    "Sleep stage 3":  3,   # N3
    "Sleep stage 4":  3,   # N3 (older Rechtschaffen & Kales)
    "Sleep stage R":  4,   # REM
    "Movement time":  5,
    "Sleep stage ?":  6,
}

# AHI severity labels (events per hour)
def ahi_to_severity(ahi: float) -> str:
    if ahi < 5:
        return "None"
    elif ahi < 15:
        return "Mild"
    elif ahi < 30:
        return "Moderate"
    else:
        return "Severe"


# ── Downloader ───────────────────────────────────────────────────────────────

def download_sleep_edf(
    subject_ids: List[int] = None,
    raw_dir: str = None,
    base_url: str = None
):
    """
    Download Sleep-EDF cassette files from PhysioNet.
    Only downloads files not already present locally.

    Args:
        subject_ids : list of integer subject IDs to download
        raw_dir     : local directory to save .edf files
        base_url    : PhysioNet base URL
    """
    subject_ids = subject_ids or config["physionet"]["subject_ids"]
    raw_dir = raw_dir or config["paths"]["raw_data"]
    base_url = base_url or config["physionet"]["base_url"]
    cassette_dir = config["physionet"]["cassette_dir"]

    Path(raw_dir).mkdir(parents=True, exist_ok=True)

    for sid in subject_ids:
        if sid not in SLEEP_EDF_FILES:
            logger.warning(f"Subject ID {sid} not in file map — skipping.")
            continue

        psg_file, hyp_file = SLEEP_EDF_FILES[sid]

        for fname in [psg_file, hyp_file]:
            local_path = Path(raw_dir) / fname
            if local_path.exists():
                logger.info(f"[OK] Already exists: {fname}")
                continue

            url = f"{base_url}/{cassette_dir}/{fname}"
            logger.info(f"[DL] Downloading: {url}")
            try:
                urllib.request.urlretrieve(url, str(local_path))
                logger.info(f"[OK] Saved: {local_path}")
            except Exception as e:
                logger.error(f"[ERR] Failed to download {fname}: {e}")
                logger.error("     → Visit https://physionet.org/content/sleep-edfx/1.0.0/")
                logger.error("       and manually download PSG + Hypnogram EDF files to data/raw/")


# ── EDF Loader ───────────────────────────────────────────────────────────────

def load_edf_signals(
    psg_path: str,
    channels: List[str] = None
) -> Tuple[np.ndarray, List[str], float]:
    """
    Load polysomnography signals from an EDF file using MNE.

    Returns:
        signals     : np.ndarray of shape (n_channels, n_samples)
        ch_names    : list of channel names
        sfreq       : sampling frequency in Hz
    """
    channels = channels or config["signals"]["target_channels"]

    raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)
    sfreq = raw.info["sfreq"]
    available = raw.ch_names

    # Pick only channels that exist in the file
    valid_channels = [c for c in channels if c in available]
    missing = set(channels) - set(valid_channels)
    if missing:
        logger.warning(f"Channels not found in {Path(psg_path).name}: {missing}")

    if not valid_channels:
        # Fallback: load all channels
        logger.warning("No target channels found — loading all available channels.")
        valid_channels = available

    raw.pick_channels(valid_channels)
    signals = raw.get_data()  # shape: (n_channels, n_samples)

    logger.info(
        f"Loaded {Path(psg_path).name} | "
        f"Channels: {valid_channels} | "
        f"Duration: {signals.shape[1]/sfreq/3600:.2f}h | "
        f"Fs: {sfreq}Hz"
    )
    return signals, valid_channels, sfreq


def load_hypnogram(hyp_path: str) -> pd.DataFrame:
    """
    Load sleep stage annotations from EDF+ hypnogram file.

    Returns:
        DataFrame with columns: [onset, duration, description, stage_int]
    """
    ann = mne.read_annotations(hyp_path)
    df = pd.DataFrame({
        "onset":       ann.onset,
        "duration":    ann.duration,
        "description": ann.description
    })
    df["stage_int"] = df["description"].map(SLEEP_STAGE_MAP).fillna(-1).astype(int)
    return df


# ── AHI Label Generator ──────────────────────────────────────────────────────

def generate_ahi_labels(
    n_epochs: int,
    subject_id: int,
    ahi_override: Optional[float] = None
) -> pd.DataFrame:
    """
    Generate per-epoch AHI-based severity labels.

    In real usage: AHI comes from clinical PSG report.
    For Sleep-EDF (which lacks explicit AHI per epoch):
      - We simulate AHI from SpO2 desaturation events detected
        in preprocessor, OR use synthetic AHI drawn from a
        realistic distribution.
    
    This function assigns a single severity label per subject
    (their overall AHI-based category), applied to all their epochs.
    Component 2 training uses per-epoch features with subject-level labels.

    Returns:
        DataFrame with columns: [epoch_idx, subject_id, ahi, severity]
    """
    # Realistic AHI distribution across subjects (Sleep-EDF cassette range)
    # Based on published cohort statistics
    np.random.seed(config["project"]["seed"] + subject_id)

    if ahi_override is not None:
        ahi = ahi_override
    else:
        # Weighted sampling: ~40% None, 30% Mild, 20% Moderate, 10% Severe
        category = np.random.choice(
            ["None", "Mild", "Moderate", "Severe"],
            p=[0.40, 0.30, 0.20, 0.10]
        )
        ranges = {
            "None":     (0.5, 4.9),
            "Mild":     (5.0, 14.9),
            "Moderate": (15.0, 29.9),
            "Severe":   (30.0, 80.0),
        }
        lo, hi = ranges[category]
        ahi = round(np.random.uniform(lo, hi), 1)

    severity = ahi_to_severity(ahi)

    df = pd.DataFrame({
        "epoch_idx":  range(n_epochs),
        "subject_id": subject_id,
        "ahi":        ahi,
        "severity":   severity
    })

    logger.info(f"Subject {subject_id:02d} → AHI={ahi:.1f} ({severity}) | Epochs={n_epochs}")
    return df


# ── Master Loader ─────────────────────────────────────────────────────────────

def load_subject(
    subject_id: int,
    raw_dir: str = None,
    channels: List[str] = None
) -> Dict:
    """
    Load all data for a single subject: signals + hypnogram + metadata.

    Returns dict with keys:
        signals, ch_names, sfreq, hypnogram, subject_id, psg_path
    """
    raw_dir = raw_dir or config["paths"]["raw_data"]

    if subject_id not in SLEEP_EDF_FILES:
        raise ValueError(f"Subject ID {subject_id} not found in file map.")

    psg_fname, hyp_fname = SLEEP_EDF_FILES[subject_id]
    psg_path = str(Path(raw_dir) / psg_fname)
    hyp_path = str(Path(raw_dir) / hyp_fname)

    if not Path(psg_path).exists():
        raise FileNotFoundError(
            f"PSG file not found: {psg_path}\n"
            f"Run download_sleep_edf([{subject_id}]) first."
        )

    signals, ch_names, sfreq = load_edf_signals(psg_path, channels)
    hypnogram = load_hypnogram(hyp_path)

    return {
        "subject_id": subject_id,
        "signals":    signals,
        "ch_names":   ch_names,
        "sfreq":      sfreq,
        "hypnogram":  hypnogram,
        "psg_path":   psg_path,
        "n_samples":  signals.shape[1],
        "duration_h": signals.shape[1] / sfreq / 3600
    }


def load_all_subjects(
    subject_ids: List[int] = None,
    raw_dir: str = None
) -> List[Dict]:
    """
    Load all subjects and return as a list of subject dicts.
    Skips subjects whose files are missing with a warning.
    """
    subject_ids = subject_ids or config["physionet"]["subject_ids"]
    raw_dir = raw_dir or config["paths"]["raw_data"]

    subjects = []
    for sid in subject_ids:
        try:
            subject = load_subject(sid, raw_dir=raw_dir)
            subjects.append(subject)
        except FileNotFoundError as e:
            logger.warning(str(e))

    logger.info(f"Loaded {len(subjects)}/{len(subject_ids)} subjects successfully.")
    return subjects


# ── Quick validation ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config()
    ensure_dirs_msg = "Run ensure_dirs(config) from utils.py before this."

    print("\n[SleepSense] Phase 1 — Data Loader Validation")
    print("=" * 50)
    print(f"Config loaded: {cfg['project']['name']} v{cfg['project']['version']}")
    print(f"Target subjects: {cfg['physionet']['subject_ids']}")
    print(f"Raw data dir: {cfg['paths']['raw_data']}")
    print(f"Epoch duration: {cfg['preprocessing']['epoch_duration']}s")
    print("\nTo download data, run:")
    print("  from src.data_loader import download_sleep_edf")
    print("  download_sleep_edf()")
    print("\nTo load a subject after download:")
    print("  from src.data_loader import load_subject")
    print("  subject = load_subject(subject_id=0)")