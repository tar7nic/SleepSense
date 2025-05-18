"""
run_pipeline.py
----------------
End-to-end SleepSense pipeline runner.

Stages:
  1. Data loading (real UCDDB or synthetic)
  2. Preprocessing + epoch segmentation
  3. Feature extraction (50+ features)
  4. Classification — subject-grouped CV (primary) + single split (secondary)
  5. Anomaly detection (IsolationForest + Autoencoder)
  6. Evaluation + results saving

Usage:
    python scripts/run_pipeline.py --mode synthetic
    python scripts/run_pipeline.py --mode real
    python scripts/run_pipeline.py --mode real --skip-deep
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
from src.classifier import (build_subject_level_features, train_all_models, cross_validate_grouped,
                              get_feature_cols, build_logistic_regression,
                              build_random_forest, build_xgboost, build_lightgbm,
                              LabelEncoder, LABEL_ORDER)
from src.anomaly_detector import run_anomaly_detection
from src.evaluator import (model_comparison_report, generate_shap_explanations,
                             save_all_results)

logger = setup_logging()
config = load_config()


def load_or_generate_data(mode: str) -> pd.DataFrame:
    """Load existing feature data or run full preprocessing + feature extraction."""
    features_path = Path(config["paths"]["features_data"]) / "all_subjects_features.parquet"

    if features_path.exists():
        logger.info(f"Loading existing features from {features_path}")
        return pd.read_parquet(str(features_path))

    if mode == "synthetic":
        logger.info("No existing data found — generating synthetic data...")
        from scripts.generate_synthetic_data import main as gen_main
        return gen_main()
    else:
        logger.info("Real mode: loading UCDDB subjects from data/raw...")
        import gc
        from src.data_loader import (discover_ucddb_subjects, load_subject,
                                     build_real_label_dataframe)
        from src.preprocessor import preprocess_subject
        from src.feature_extractor import extract_features_subject

        subject_keys = discover_ucddb_subjects()
        if not subject_keys:
            logger.warning(
                "No complete UCDDB subjects found in data/raw. "
                "Falling back to synthetic data."
            )
            from scripts.generate_synthetic_data import main as gen_main
            return gen_main()

        merged_parts = []
        for key in subject_keys:
            subject, preprocessed = None, None
            try:
                subject = load_subject(key)
                preprocessed = preprocess_subject(subject)
                if not preprocessed:
                    continue
                feat_df = extract_features_subject(preprocessed)
                label_df = build_real_label_dataframe([subject], [preprocessed])
                merged_parts.append(
                    feat_df.merge(label_df, on=["subject_id", "epoch_idx"], how="inner")
                )
            except Exception as e:
                logger.error(f"Failed processing subject ucddb{key}: {e}")
            finally:
                del subject, preprocessed
                gc.collect()

        if not merged_parts:
            logger.error("No subjects processed — falling back to synthetic data.")
            from scripts.generate_synthetic_data import main as gen_main
            return gen_main()

        merged = pd.concat(merged_parts, ignore_index=True)
        Path(config["paths"]["features_data"]).mkdir(parents=True, exist_ok=True)
        merged.to_parquet(str(features_path), index=False)
        logger.info(f"Saved merged features+labels → {features_path}")
        return merged


def run_classification(df: pd.DataFrame, skip_deep: bool = False) -> tuple:
    """
    Classification using LOSO on subject-level aggregated features as the
    sole evaluation strategy. The epoch-level single-split is removed:
    severity is a subject-level label so epoch-level splits are invalid.
    """
    logger.info("\n" + "=" * 60)
    logger.info("  Stage 4: Classification")
    logger.info("  Strategy: LOSO on subject-level aggregated features")
    logger.info("=" * 60)

    builders = {"LogisticRegression": build_logistic_regression,
                "RandomForest":       build_random_forest}
    try:
        import xgboost; builders["XGBoost"] = build_xgboost
    except ImportError:
        pass
    try:
        import lightgbm; builders["LightGBM"] = build_lightgbm
    except ImportError:
        pass

    all_results = {}
    for name, builder in builders.items():
        logger.info(f"\n{'─'*50}")
        logger.info(f"  {name}")
        try:
            all_results[name] = cross_validate_grouped(df, builder, model_name=name)
        except Exception as e:
            logger.error(f"  {name} failed: {e}")

    # Summary table
    all_results = {k: v for k, v in all_results.items() if isinstance(v, dict)}
    logger.info("\n  ── Classification Summary (LOSO Pooled) ──")
    logger.info(f"  {'Model':<22} {'ROC-AUC':>9} {'F1-macro':>9} {'Accuracy':>9}")
    logger.info("  " + "─" * 52)
    for name, r in all_results.items():
        auc = f"{r['roc_auc_macro']:.4f}" if not np.isnan(r['roc_auc_macro']) else "   NaN"
        logger.info(f"  {name:<22} {auc:>9} {r['f1_macro']:>9.4f} {r['accuracy']:>9.4f}")

    # Build a slim trained_models dict for SHAP (train on full data)
    trained_models = {}
    from src.classifier import build_subject_level_features, get_subject_feature_cols
    subject_df = build_subject_level_features(df)
    feat_cols  = get_subject_feature_cols(subject_df)
    le = LabelEncoder(); le.classes_ = np.array(LABEL_ORDER)
    X_all = subject_df[feat_cols].values.astype(np.float32)
    y_all = le.transform(subject_df["severity"].values)

    for name, builder in builders.items():
        try:
            m = builder(); m.fit(X_all, y_all)
            trained_models[name] = m
        except Exception:
            pass
        

    # Deep models
    if not skip_deep:
        logger.info("\n--- Deep Learning Models ---")
        try:
            from src.deep_models import train_deep_models
            # Deep models need epoch-level data; use LOSO on epochs with subject grouping
            X_tr, X_te, y_tr, y_te, fc, le2 = build_subject_level_features(df)
            deep_results = train_deep_models(X_tr, X_te, y_tr, y_te)
            all_results.update(deep_results)
        except Exception as e:
            logger.error(f"Deep model training failed: {e}")

    results_dir = config["paths"]["models_results"]
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    save_json(all_results, f"{results_dir}/cv_results.json")

    return all_results, trained_models, X_all, None, y_all, None, feat_cols, le

def run_shap_analysis(trained_models: dict, X_train: np.ndarray, feat_cols: list) -> dict:
    """Compute SHAP explanations for tree-based models."""
    logger.info("\n" + "=" * 60)
    logger.info("  SHAP Explainability")
    logger.info("=" * 60)

    if X_train is None:
        logger.warning("No training data available for SHAP — skipping.")
        return {}

    shap_results = {}
    for name in ["RandomForest", "XGBoost", "LightGBM"]:
        if name in trained_models:
            try:
                shap_res = generate_shap_explanations(
                    trained_models[name], X_train, feat_cols, model_name=name
                )
                if shap_res:
                    shap_results[name] = shap_res
            except Exception as e:
                logger.error(f"SHAP failed for {name}: {e}")

    if shap_results:
        top_feats = {n: r.get("top_features", [])[:20] for n, r in shap_results.items()}
        save_json({"shap_top_features": top_feats},
                  f"{config['paths']['models_results']}/shap_importance.json")

    return shap_results


def main():
    parser = argparse.ArgumentParser(description="SleepSense Pipeline Runner")
    parser.add_argument(
        "--mode", choices=["synthetic", "real"], default="synthetic",
        help="'synthetic' (default) or 'real' (requires UCDDB files in data/raw)"
    )
    parser.add_argument("--skip-deep",    action="store_true", help="Skip PyTorch CNN/LSTM models")
    parser.add_argument("--skip-anomaly", action="store_true", help="Skip anomaly detection")
    parser.add_argument("--skip-shap",    action="store_true", help="Skip SHAP explanations")
    parser.add_argument("--force-reload", action="store_true",
                        help="Re-run preprocessing even if cached features exist")
    args = parser.parse_args()

    start_time = time.time()
    set_seed(config["project"]["seed"])
    ensure_dirs(config)

    # Force re-run if requested
    if args.force_reload:
        features_path = Path(config["paths"]["features_data"]) / "all_subjects_features.parquet"
        if features_path.exists():
            features_path.unlink()
            logger.info("Cleared cached features (--force-reload).")

    logger.info("\n" + "=" * 60)
    logger.info("  SleepSense — End-to-End Pipeline")
    logger.info(f"  Mode: {args.mode.upper()}")
    logger.info("=" * 60)

    # Stages 1–3
    logger.info("\n" + "=" * 60)
    logger.info("  Stages 1–3: Data Loading & Feature Extraction")
    logger.info("=" * 60)
    df = load_or_generate_data(args.mode)

    if df is None or df.empty:
        logger.error("No data available. Exiting.")
        sys.exit(1)

    n_feat = len(get_feature_cols(df))
    logger.info(f"\nDataset: {len(df):,} epochs × {n_feat} features")
    logger.info(f"Subjects: {df['subject_id'].nunique()}")
    logger.info(f"Class distribution:\n{df['severity'].value_counts().to_string()}")

    # Stage 4
    all_results, trained_models, X_train, X_test, y_train, y_test, feat_cols, le = \
        run_classification(df, skip_deep=args.skip_deep)

    # Stage 5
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

    # Stage 6
    logger.info("\n" + "=" * 60)
    logger.info("  Stage 6: Final Evaluation")
    logger.info("=" * 60)

    clean_results = {k: v for k, v in all_results.items() if isinstance(v, dict)}
    comparison_df = model_comparison_report(clean_results)
    logger.info("\n" + comparison_df.to_string(index=False))

    anomaly_metrics = {k: v for k, v in anomaly_results.items() if k.startswith("metrics_")}
    save_all_results(all_results, comparison_df, anomaly_metrics)

    elapsed = time.time() - start_time
    logger.info(f"\n{'=' * 60}")
    logger.info(f"  Pipeline complete in {elapsed/60:.1f} minutes")
    logger.info(f"  Results → {config['paths']['models_results']}/")
    logger.info(f"{'=' * 60}\n")

    return comparison_df, all_results, anomaly_results


if __name__ == "__main__":
    main()