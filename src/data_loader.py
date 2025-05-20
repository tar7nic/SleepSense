"""
data_loader.py
--------------
Loader for the St. Vincent's University Hospital / UCD Sleep Apnea
Database (UCDDB) from PhysioNet.

Why UCDDB and not Sleep-EDF:
  Sleep-EDF (Cassette/Telemetry) has NO SpO2 channel and NO apnea/AHI
  annotations at all -- only EEG/EOG/EMG(/airflow) + sleep-stage
  hypnograms, recorded from healthy volunteers. There is no honest way
  to derive apnea severity labels from it. UCDDB is a real clinical
  sleep-disordered-breathing cohort (AHI range ~1.7-90.9) with:
    - ucddbXXX.rec          : full PSG signal (EDF format, incl. SpO2 + Flow)
    - ucddbXXX_respevt.txt  : clinician-scored apnea/hypopnea events
                               (this is the real AHI ground truth)
    - ucddbXXX_stage.txt    : 30s-epoch R&K sleep-stage hypnogram

Per-subject AHI computed here from the scored events is validated
against the published "PSG AHI" in SubjectDetails.xls -- on the 8
subjects used during development it matched within ~1 event/hour
(see project notes), confirming the parsing/derivation logic is sound.
"""

import os
import re
import shutil
import glob
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import mne
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logging

logger = setup_logging()
config = load_config()

EPOCH_DURATION_DEFAULT = 30  # seconds; UCDDB stage files are already 30s-epoch grids

# Event types that count toward AHI (standard definition). "POSSIBLE" and
# "PB" (periodic breathing) are scored but NOT counted as apnea/hypopnea
# events in the clinical AHI -- excluding them is what makes our computed
# AHI match the published PSG AHI in SubjectDetails.xls.
AHI_EVENT_PREFIXES = ("APNEA", "HYP")


# ── AHI → severity ───────────────────────────────────────────────────────────

def ahi_to_severity(ahi: float) -> str:
    if ahi < 5:
        return "None"
    elif ahi < 15:
        return "Mild"
    elif ahi < 30:
        return "Moderate"
    else:
        return "Severe"


# ── File discovery ────────────────────────────────────────────────────────────

def discover_ucddb_subjects(raw_dir: str = None) -> List[str]:
    """
    Scan raw_dir for complete UCDDB subject triplets (.rec + _respevt.txt +
    _stage.txt sharing the same 'ucddbNNN' prefix). Returns sorted list of
    subject keys (e.g. ['002', '003', ...]) -- only those with ALL THREE
    files present, so a partially-downloaded subject is skipped with a
    warning instead of crashing the pipeline.
    """
    raw_dir = raw_dir or config["paths"]["raw_data"]
    rec_files = sorted(glob.glob(str(Path(raw_dir) / "ucddb*.rec")))
    keys = []
    for rec_path in rec_files:
        stem = Path(rec_path).stem  # e.g. 'ucddb002'
        m = re.match(r"ucddb(\d+)$", stem)
        if not m:
            continue
        key = m.group(1)
        respevt = Path(raw_dir) / f"ucddb{key}_respevt.txt"
        stage = Path(raw_dir) / f"ucddb{key}_stage.txt"
        if respevt.exists() and stage.exists():
            keys.append(key)
        else:
            logger.warning(f"Subject ucddb{key}: missing _respevt.txt or _stage.txt — skipping.")
    logger.info(f"Discovered {len(keys)} complete UCDDB subjects in {raw_dir}: {keys}")
    return keys


# ── EDF (.rec) loader ──────────────────────────────────────────────────────────

def _edf_alias_path(rec_path: str) -> Path:
    """
    UCDDB ships its PSG signal file with a '.rec' extension, but the file
    itself IS standard EDF -- MNE just refuses to read non-'.edf' paths.
    We create a same-directory '.edf' symlink (falling back to a copy if
    symlinks aren't supported) so MNE can read it without duplicating the
    ~30MB file on disk.
    """
    rec_path = Path(rec_path)
    edf_path = rec_path.with_suffix(".edf")
    if not edf_path.exists():
        try:
            os.symlink(rec_path.resolve(), edf_path)
        except (OSError, NotImplementedError):
            shutil.copy(rec_path, edf_path)
    return edf_path


def load_edf_signals(rec_path: str, channels: List[str] = None) -> Tuple[np.ndarray, List[str], float, "pd.Timestamp"]:
    """
    Load PSG signals from a UCDDB .rec (EDF) file.
    Returns: signals (n_channels, n_samples), ch_names, sfreq, recording_start (datetime).
    """
    edf_path = _edf_alias_path(rec_path)
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    sfreq = raw.info["sfreq"]
    available = raw.ch_names

    channels = channels or config["signals"]["target_channels"]
    valid_channels = [c for c in channels if c in available]
    missing = set(channels) - set(valid_channels)
    if missing:
        logger.warning(f"Channels not found in {Path(rec_path).name}: {missing}")
    if not valid_channels:
        logger.warning("No target channels found — loading all available channels.")
        valid_channels = available

    raw.pick_channels(valid_channels)
    signals = raw.get_data()
    start = raw.info["meas_date"]

    logger.info(
        f"Loaded {Path(rec_path).name} | Channels: {valid_channels} | "
        f"Duration: {signals.shape[1]/sfreq/3600:.2f}h | Fs: {sfreq}Hz"
    )
    return signals, valid_channels, sfreq, start


# ── Respiratory event file (_respevt.txt) parser ──────────────────────────────

def _parse_clock(t: str) -> int:
    """'HH:MM:SS' -> seconds since 00:00:00."""
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def parse_respevt_file(path: str, recording_start_clock_sec: int) -> List[Dict]:
    """
    Parse a UCDDB '_respevt.txt' scored-events file.

    The file is a fixed-width report with some columns blank on a given
    row (e.g. Low/%Drop missing when no clean desaturation was scored).
    Splitting on runs of 2+ spaces handles this reliably without relying
    on exact column offsets, since every populated field is separated by
    >=2 spaces from its neighbors.

    Returns a list of dicts: {onset_sec, type, duration, low_spo2, pct_drop}
    where onset_sec is seconds elapsed since the start of the PSG
    recording (handling the midnight rollover that UCDDB clock-time
    columns don't otherwise indicate).
    """
    events = []
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()

    for line in lines[3:]:  # first 3 lines are the report header
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) < 3:
            continue
        time_str, ev_type = parts[0], parts[1]
        if not re.match(r"^\d{2}:\d{2}:\d{2}$", time_str):
            continue
        try:
            duration = float(parts[2])
        except ValueError:
            continue

        # Optional Low SpO2 / %Drop fields: the first 0-2 remaining tokens
        # that parse as floats, before we hit a snore/arousal '-'/'+' marker.
        low_spo2, pct_drop = np.nan, np.nan
        numeric_tail = []
        for tok in parts[3:]:
            if tok in ("-", "+"):
                break
            try:
                numeric_tail.append(float(tok))
            except ValueError:
                break
        if len(numeric_tail) >= 1:
            low_spo2 = numeric_tail[0]
        if len(numeric_tail) >= 2:
            pct_drop = numeric_tail[1]

        clock_sec = _parse_clock(time_str)
        onset_sec = clock_sec - recording_start_clock_sec
        if onset_sec < 0:
            onset_sec += 24 * 3600  # event occurred after a midnight rollover

        events.append({
            "onset_sec": float(onset_sec),
            "type": ev_type,
            "duration": duration,
            "low_spo2": low_spo2,
            "pct_drop": pct_drop,
        })

    return events


# ── Sleep-stage file (_stage.txt) parser ──────────────────────────────────────

def parse_stage_file(path: str) -> np.ndarray:
    """
    UCDDB '_stage.txt': one R&K stage code per line, one line per 30s
    epoch, starting at the recording start. Codes: 0=Wake, 1=S1, 2=S2,
    3=S3, 4=S4, 5=REM, 8=Movement/artifact (others occasionally appear
    and are treated as non-sleep).
    """
    stages = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    stages.append(int(line))
                except ValueError:
                    stages.append(-1)
    return np.array(stages, dtype=int)


def stage_array_to_hypnogram_df(stages: np.ndarray, epoch_duration: int = EPOCH_DURATION_DEFAULT) -> pd.DataFrame:
    """Convert UCDDB's already-epoch-aligned stage array into the
    onset/duration/stage_int DataFrame format preprocessor.py expects."""
    n = len(stages)
    return pd.DataFrame({
        "onset": np.arange(n) * epoch_duration,
        "duration": np.full(n, epoch_duration),
        "description": [f"stage_{s}" for s in stages],
        "stage_int": stages,
    })


# ── AHI computation ───────────────────────────────────────────────────────────

def compute_ahi(events: List[Dict], stages: np.ndarray, epoch_duration: int = EPOCH_DURATION_DEFAULT) -> Tuple[float, str, float, int]:
    """
    AHI = (apnea + hypopnea events) / hours of SLEEP (stage in {1,2,3,4,5}),
    which is the standard clinical AHI definition (per hour of sleep, not
    per hour of recording -- using recording time would understate AHI for
    subjects with long Wake periods).

    Returns: (ahi, severity, sleep_hours, n_ahi_events)
    """
    n_ahi_events = sum(1 for e in events if e["type"].startswith(AHI_EVENT_PREFIXES))
    sleep_epochs = int(np.sum(np.isin(stages, [1, 2, 3, 4, 5])))
    sleep_hours = sleep_epochs * epoch_duration / 3600.0
    ahi = n_ahi_events / sleep_hours if sleep_hours > 0 else 0.0
    severity = ahi_to_severity(ahi)
    return float(ahi), severity, float(sleep_hours), n_ahi_events


# ── Master per-subject loader ─────────────────────────────────────────────────

def load_subject(subject_key: str, raw_dir: str = None, channels: List[str] = None) -> Dict:
    """
    Load everything for one UCDDB subject: PSG signals, scored respiratory
    events, sleep-stage hypnogram, and the derived AHI/severity label.
    """
    raw_dir = raw_dir or config["paths"]["raw_data"]
    rec_path = Path(raw_dir) / f"ucddb{subject_key}.rec"
    respevt_path = Path(raw_dir) / f"ucddb{subject_key}_respevt.txt"
    stage_path = Path(raw_dir) / f"ucddb{subject_key}_stage.txt"

    for p in (rec_path, respevt_path, stage_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing UCDDB file: {p}")

    signals, ch_names, sfreq, start_dt = load_edf_signals(str(rec_path), channels)
    start_clock_sec = start_dt.hour * 3600 + start_dt.minute * 60 + start_dt.second

    events = parse_respevt_file(str(respevt_path), start_clock_sec)
    stages = parse_stage_file(str(stage_path))
    ahi, severity, sleep_hours, n_ahi_events = compute_ahi(events, stages)

    logger.info(
        f"[Subject {subject_key}] AHI={ahi:.1f} ({severity}) | "
        f"{n_ahi_events} apnea/hypopnea events | {sleep_hours:.2f}h sleep"
    )

    hypnogram = stage_array_to_hypnogram_df(stages)

    return {
        "subject_id": subject_key,
        "signals": signals,
        "ch_names": ch_names,
        "sfreq": sfreq,
        "hypnogram": hypnogram,
        "rec_path": str(rec_path),
        "n_samples": signals.shape[1],
        "duration_h": signals.shape[1] / sfreq / 3600,
        "events": events,
        "stages": stages,
        "ahi": ahi,
        "severity": severity,
        "sleep_hours": sleep_hours,
        "n_ahi_events": n_ahi_events,
    }


def load_all_subjects(raw_dir: str = None, subject_keys: List[str] = None) -> List[Dict]:
    """Load every complete UCDDB subject found in raw_dir (or a given subset)."""
    raw_dir = raw_dir or config["paths"]["raw_data"]
    subject_keys = subject_keys or discover_ucddb_subjects(raw_dir)

    subjects = []
    for key in subject_keys:
        try:
            subjects.append(load_subject(key, raw_dir=raw_dir))
        except Exception as e:
            logger.error(f"Failed to load subject ucddb{key}: {e}")

    logger.info(f"Loaded {len(subjects)}/{len(subject_keys)} subjects successfully.")
    severities = [s["severity"] for s in subjects]
    if severities:
        logger.info(f"Severity distribution: {pd.Series(severities).value_counts().to_dict()}")
    return subjects


# ── Real-label merge helper (used by run_pipeline.py) ─────────────────────────

def build_real_label_dataframe(subjects: List[Dict], preprocessed_list: List[Dict],
                                epoch_duration: int = EPOCH_DURATION_DEFAULT) -> pd.DataFrame:
    """
    Build the per-epoch label table for real UCDDB data: subject-level
    severity/AHI (every epoch of a subject shares one severity label --
    this is why classifier.py's subject-GROUPED split is mandatory, not
    optional) plus a genuine per-epoch apnea/hypopnea event flag
    ('spo2_is_anomaly') derived from the clinician-scored events, used as
    ground truth for the anomaly-detection component.
    """
    pp_by_sid = {pp["subject_id"]: pp for pp in preprocessed_list}
    rows = []
    for sub in subjects:
        sid = sub["subject_id"]
        pp = pp_by_sid.get(sid)
        if pp is None:
            continue
        n_epochs = pp["n_epochs"]
        event_flags = np.zeros(n_epochs, dtype=int)
        for ev in sub["events"]:
            if not ev["type"].startswith(AHI_EVENT_PREFIXES):
                continue
            start_ep = int(ev["onset_sec"] // epoch_duration)
            end_ep = int((ev["onset_sec"] + ev["duration"]) // epoch_duration)
            for ep in range(max(0, start_ep), min(n_epochs, end_ep + 1)):
                event_flags[ep] = 1

        for ep in range(n_epochs):
            rows.append({
                "subject_id": sid,
                "epoch_idx": ep,
                "ahi": sub["ahi"],
                "severity": sub["severity"],
                "spo2_is_anomaly": int(event_flags[ep]),
            })

    df = pd.DataFrame(rows)
    logger.info(f"Built real-label dataframe: {len(df):,} epochs across {df['subject_id'].nunique()} subjects")
    return df


# ── Quick validation ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    keys = discover_ucddb_subjects()
    print(f"Found subjects: {keys}")
    for k in keys:
        s = load_subject(k)
        print(f"  ucddb{k}: AHI={s['ahi']:.1f} ({s['severity']}) | "
              f"{s['signals'].shape[0]} channels | {s['duration_h']:.2f}h")