import os
import yaml
import logging
import random
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import sys
import io


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load YAML config file and return as dict."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_logging(log_level: str = "INFO", log_file: str = "sleepsense.log") -> logging.Logger:
    """Configure logging to both console and file."""
    # Force UTF-8 encoding for Windows console
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    logger = logging.getLogger("SleepSense")
    if logger.handlers:
        return logger  # Already configured — avoid duplicate handlers
    logger.setLevel(getattr(logging, log_level.upper()))

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler — force UTF-8, replace unencodable chars
    try:
        utf8_stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        ch = logging.StreamHandler(utf8_stream)
    except AttributeError:
        ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, log_level.upper()))
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler (always UTF-8)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def ensure_dirs(config: dict):
    """Create all required project directories if they don't exist."""
    dirs = [
        config["paths"]["raw_data"],
        config["paths"]["processed_data"],
        config["paths"]["features_data"],
        config["paths"]["labels_data"],
        config["paths"]["models_saved"],
        config["paths"]["models_results"],
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    print("[OK] All directories verified/created.")


def save_json(data: dict, path: str):
    """Save dict as JSON with timestamp without mutating the input dict."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    payload["saved_at"] = datetime.now().isoformat()
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"[OK] Saved JSON -> {path}")


def load_json(path: str) -> dict:
    """Load JSON file as dict."""
    with open(path, "r") as f:
        return json.load(f)


def get_timestamp() -> str:
    """Return current timestamp string for file naming."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def summarize_dataset(df, name: str = "Dataset"):
    """Print a quick summary of a dataframe."""
    print(f"\n{'='*50}")
    print(f"  {name} Summary")
    print(f"{'='*50}")
    print(f"  Shape       : {df.shape}")
    print(f"  Columns     : {list(df.columns)}")
    print(f"  Nulls       : {df.isnull().sum().sum()}")
    print(f"  Memory (MB) : {df.memory_usage(deep=True).sum() / 1e6:.2f}")
    if "severity" in df.columns:
        print(f"  Class dist  :\n{df['severity'].value_counts()}")
    print(f"{'='*50}\n")


def check_gpu():
    """Check if GPU is available for PyTorch."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[OK] GPU available: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print("[!] No GPU found — using CPU for deep learning.")
            return False
    except ImportError:
        print("[!] PyTorch not installed.")
        return False