"""
Run this ONCE to bootstrap the project:
  python setup_project.py
"""
from src.utils import load_config, set_seed, setup_logging, ensure_dirs, check_gpu

config = load_config()
set_seed(config["project"]["seed"])
logger = setup_logging(
    log_level=config["logging"]["level"],
    log_file=config["logging"]["log_file"]
)

ensure_dirs(config)
check_gpu()

logger.info(f"SleepSense v{config['project']['version']} — project initialized.")
logger.info(f"Seed: {config['project']['seed']}")
logger.info(f"Target subjects: {config['physionet']['subject_ids']}")

print("\n[SleepSense] Ready. Next steps:")
print("  1. python setup_project.py                  ← you just did this")
print("  2. from src.data_loader import download_sleep_edf; download_sleep_edf()")
print("  3. Move to Phase 2 → preprocessor.py")