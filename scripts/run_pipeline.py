"""
run_pipeline.py
----------------
End-to-end SleepSense pipeline runner.

Stages:
  1. Data loading (real EDF or synthetic)
  2. Preprocessing + epoch segmentation
  3. Feature extraction (50+ features)
  4. Classification (LR, RF, XGBoost, LightGBM + CNN/LSTM)
  5. Anomaly detection (IsolationForest + Autoencoder)
  6. Evaluation + results saving

Usage:
    python scripts/run_pipeline.py --mode synthetic
    python scripts/run_pipeline.py --mode real
    python scripts/run_pipeline.py --mode synthetic --skip-deep   # skip PyTorch models
"""

import sys
import os
import argparse
import time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from src.utils import load_config, setup_logging, ensure_dirs, save_json, set_seed
from src.classifier import prepare_data, train_all_models, get_feature_cols
from src.anomaly_detector import run_anomaly_detection
from src.evaluator import (model_comparison_report, plot_model_scorecard_plotly,
                             generate_shap_explanations, save_all_results,
                             plot_roc_curves_plotly, plot_confusion_matrix_plotly)

logger = setup_logging()
config = load_config()


def load_or_generate_data(mode: str) -> pd.DataFrame:
    """Load existing feature data or generate synthetic data."""
    features_path = Path(config["paths"]["features_data"]) / "all_subjects_features.parquet"

    if features_path.exists():
        logger.info(f"Loading existing features from {features_path}")
        return pd.read_parquet(str(features_path))

    if mode == "synthetic":
        logger.info("No existing data found — generating synthetic data...")
        from scripts.generate_synthetic_data import main as gen_main
        return gen_main()
    else:
        logger.info("Real mode: attempting to load EDF files...")
        from src.data_loader import load_all_subjects, download_sleep_edf
        from src.preprocessor import preprocess_all_subjects
        from src.feature_extractor import extract_features_all_subjects

        try:
            download_sleep_edf()
            subjects = load_all_subjects()
        except Exception as e:
            logger.error(f"Failed to load real data: {e}")
            logger.warning("Falling back to synthetic data.")
            from scripts.generate_synthetic_data import main as gen_main
            return gen_main()

        if not subjects:
            logger.warning("No subjects loaded — generating synthetic data.")
            from scripts.generate_synthetic_data import main as gen_main
            return gen_main()

        preprocessed = preprocess_all_subjects(subjects)
        return extract_features_all_subjects(preprocessed)


def run_classification(df: pd.DataFrame, skip_deep: bool = False) -> dict:
    """Run all classification models and return combined results."""
    logger.info("\n" + "=" * 60)
    logger.info("  Stage 4: Classification")
    logger.info("=" * 60)

    X_train, X_test, y_train, y_test, feat_cols, le = prepare_data(df)
    all_results, trained_models = train_all_models(X_train, X_test, y_train, y_test, le)

    # Add label_names and y_test to all results
    for name, res in all_results.items():
        res["label_names"] = list(le.classes_)
        if "y_test" not in res:
            res["y_test"] = y_test.tolist()

    # Deep models
    if not skip_deep:
        logger.info("\n--- Deep Learning Models ---")
        try:
            from src.deep_models import train_deep_models
            deep_results = train_deep_models(X_train, X_test, y_train, y_test)
            all_results.update(deep_results)
        except Exception as e:
            logger.error(f"Deep model training failed: {e}")

    return all_results, trained_models, X_train, X_test, y_train, y_test, feat_cols, le


def run_shap_analysis(trained_models: dict, X_train: np.ndarray, feat_cols: list) -> dict:
    """Compute SHAP explanations for tree-based models."""
    logger.info("\n" + "=" * 60)
    logger.info("  SHAP Explainability")
    logger.info("=" * 60)

    shap_results = {}
    for name in ["RandomForest", "XGBoost", "LightGBM"]:
        if name in trained_models:
            shap_res = generate_shap_explanations(
                trained_models[name], X_train, feat_cols, model_name=name
            )
            if shap_res:
                shap_results[name] = shap_res

    # Save top features to JSON
    if shap_results:
        top_feats = {}
        for name, res in shap_results.items():
            top_feats[name] = res.get("top_features", [])[:20]
        save_json({"shap_top_features": top_feats},
                  f"{config['paths']['models_results']}/shap_importance.json")

    return shap_results


def main():
    parser = argparse.ArgumentParser(description="SleepSense Pipeline Runner")
    parser.add_argument("--mode", choices=["synthetic", "real"], default="synthetic",
                        help="Data mode: 'synthetic' (default) or 'real' (requires EDF files)")
    parser.add_argument("--skip-deep", action="store_true", help="Skip PyTorch deep learning models")
    parser.add_argument("--skip-anomaly", action="store_true", help="Skip anomaly detection")
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP explanations")
    args = parser.parse_args()

    start_time = time.time()
    set_seed(config["project"]["seed"])
    ensure_dirs(config)

    logger.info("\n" + "=" * 60)
    logger.info("  SleepSense — End-to-End Pipeline")
    logger.info(f"  Mode: {args.mode.upper()}")
    logger.info("=" * 60)

    # Stage 1-3: Data + Features
    logger.info("\n" + "=" * 60)
    logger.info("  Stages 1-3: Data Loading & Feature Extraction")
    logger.info("=" * 60)
    df = load_or_generate_data(args.mode)

    if df.empty:
        logger.error("No data available. Exiting.")
        sys.exit(1)

    n_feat = len(get_feature_cols(df))
    logger.info(f"\nDataset ready: {len(df):,} epochs × {n_feat} features")
    logger.info(f"Class distribution:\n{df['severity'].value_counts().to_string()}")

    # Stage 4: Classification
    all_results, trained_models, X_train, X_test, y_train, y_test, feat_cols, le = \
        run_classification(df, skip_deep=args.skip_deep)

    # Stage 5: Anomaly Detection
    if not args.skip_anomaly:
        logger.info("\n" + "=" * 60)
        logger.info("  Stage 5: Anomaly Detection")
        logger.info("=" * 60)
        try:
            anomaly_results = run_anomaly_detection(df)
        except Exception as e:
            logger.error(f"Anomaly detection failed: {e}")
            anomaly_results = {}
    else:
        anomaly_results = {}

    # SHAP
    shap_results = {}
    if not args.skip_shap and trained_models:
        try:
            shap_results = run_shap_analysis(trained_models, X_train, feat_cols)
        except Exception as e:
            logger.error(f"SHAP failed: {e}")

    # Stage 6: Evaluation
    logger.info("\n" + "=" * 60)
    logger.info("  Stage 6: Final Evaluation")
    logger.info("=" * 60)

    comparison_df = model_comparison_report(all_results)
    logger.info("\n" + comparison_df.to_string(index=False))

    anomaly_metrics = {}
    for key in ["metrics_IsolationForest", "metrics_Autoencoder", "metrics_Combined"]:
        if key in anomaly_results:
            anomaly_metrics[key] = anomaly_results[key]

    save_all_results(all_results, comparison_df, anomaly_metrics)

    elapsed = time.time() - start_time
    logger.info(f"\n{'=' * 60}")
    logger.info(f"  Pipeline Complete! Total time: {elapsed/60:.1f} minutes")
    logger.info(f"  Results saved to: {config['paths']['models_results']}/")
    logger.info(f"  Launch dashboard: streamlit run dashboard/app.py")
    logger.info(f"{'=' * 60}\n")

    return comparison_df, all_results, anomaly_results


if __name__ == "__main__":
    main()
