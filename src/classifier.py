"""
classifier.py
-------------
Supervised classification: apnea severity prediction (None / Mild / Moderate / Severe).

Models:
  - Logistic Regression
  - Random Forest
  - XGBoost
  - LightGBM
  SMOTE oversampling for class imbalance.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (roc_auc_score, f1_score, accuracy_score,
                              classification_report, confusion_matrix)
from sklearn.pipeline import Pipeline

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

from src.utils import load_config, setup_logging, save_json

logger = setup_logging()
config = load_config()

LABEL_ORDER = ["None", "Mild", "Moderate", "Severe"]

META_COLS = ["epoch_idx", "subject_id", "is_good_epoch", "sleep_stage",
             "severity", "ahi", "saved_at"]


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Return feature column names (exclude metadata)."""
    return [c for c in df.columns if c not in META_COLS and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, float, int]]


def prepare_data(
    df: pd.DataFrame,
    target_col: str = "severity",
    test_size: float = None,
    random_state: int = None,
    good_only: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], LabelEncoder]:
    """
    Split features/labels, encode labels, train/test split.
    Returns: X_train, X_test, y_train, y_test, feature_cols, label_encoder
    """
    test_size = test_size or config["classification"]["test_size"]
    random_state = random_state or config["project"]["seed"]

    if good_only and "is_good_epoch" in df.columns:
        df = df[df["is_good_epoch"] == True].copy()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in DataFrame.")

    df = df.dropna(subset=[target_col])
    feature_cols = get_feature_cols(df)
    X = df[feature_cols].values.astype(np.float32)
    y_raw = df[target_col].values

    le = LabelEncoder()
    le.classes_ = np.array(LABEL_ORDER)
    y = le.transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Data split → Train: {X_train.shape[0]} | Test: {X_test.shape[0]} | Features: {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, feature_cols, le


def apply_smote(X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE to oversample minority classes."""
    if not HAS_IMBLEARN:
        logger.warning("imbalanced-learn not installed — skipping SMOTE.")
        return X_train, y_train
    try:
        sm = SMOTE(random_state=random_state, k_neighbors=min(5, np.bincount(y_train).min() - 1))
        X_res, y_res = sm.fit_resample(X_train, y_train)
        logger.info(f"SMOTE: {X_train.shape[0]} → {X_res.shape[0]} samples | Class dist: {np.bincount(y_res)}")
        return X_res, y_res
    except Exception as e:
        logger.warning(f"SMOTE failed: {e} — using original data.")
        return X_train, y_train


# ── Model Builders ────────────────────────────────────────────────────────────

def build_logistic_regression(**kwargs) -> Pipeline:
    """Logistic Regression with StandardScaler."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced",
            solver="lbfgs", C=kwargs.get("C", 1.0), random_state=42
        ))
    ])


def build_random_forest(**kwargs) -> RandomForestClassifier:
    """Random Forest with class balancing."""
    return RandomForestClassifier(
        n_estimators=kwargs.get("n_estimators", 200),
        max_depth=kwargs.get("max_depth", 12),
        class_weight="balanced",
        n_jobs=-1, random_state=42
    )


def build_xgboost(**kwargs):
    """XGBoost classifier."""
    if not HAS_XGB:
        raise ImportError("xgboost not installed")
    return xgb.XGBClassifier(
        n_estimators=kwargs.get("n_estimators", 200),
        max_depth=kwargs.get("max_depth", 6),
        learning_rate=kwargs.get("learning_rate", 0.1),
        subsample=0.8, colsample_bytree=0.8,
        use_label_encoder=False, eval_metric="mlogloss",
        random_state=42, verbosity=0
    )


def build_lightgbm(**kwargs):
    """LightGBM classifier."""
    if not HAS_LGB:
        raise ImportError("lightgbm not installed")
    return lgb.LGBMClassifier(
        n_estimators=kwargs.get("n_estimators", 200),
        max_depth=kwargs.get("max_depth", 8),
        learning_rate=kwargs.get("learning_rate", 0.1),
        is_unbalance=True, n_jobs=-1, random_state=42,
        verbose=-1
    )


# ── Training & Evaluation ────────────────────────────────────────────────────

def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
    model_name: str = "model"
) -> Dict:
    """Compute comprehensive metrics for a trained model."""
    y_pred = model.predict(X_test)

    # Probabilities for ROC-AUC
    try:
        y_prob = model.predict_proba(X_test)
        roc_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        y_prob = None
        roc_auc = 0.0

    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0).tolist()
    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "model_name": model_name,
        "roc_auc_macro": roc_auc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "accuracy": acc,
        "f1_per_class": {label_encoder.classes_[i]: f1_per_class[i] for i in range(len(f1_per_class))},
        "confusion_matrix": cm,
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist() if y_prob is not None else None,
        "y_test": y_test.tolist(),
        "label_names": list(label_encoder.classes_),
    }

    logger.info(f"\n[{model_name}] ROC-AUC: {roc_auc:.4f} | F1-macro: {f1_macro:.4f} | Acc: {acc:.4f}")
    return metrics


def train_all_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
    use_smote: bool = True,
    save_dir: str = None
) -> Dict:
    """
    Train all 4 sklearn-compatible models, evaluate, and return results dict.
    """
    save_dir = save_dir or config["paths"]["models_saved"]
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    if use_smote:
        X_tr, y_tr = apply_smote(X_train, y_train)
    else:
        X_tr, y_tr = X_train, y_train

    model_builders = {
        "LogisticRegression": build_logistic_regression,
        "RandomForest":       build_random_forest,
    }
    if HAS_XGB:
        model_builders["XGBoost"] = build_xgboost
    if HAS_LGB:
        model_builders["LightGBM"] = build_lightgbm

    all_results = {}
    trained_models = {}

    for name, builder in model_builders.items():
        logger.info(f"\nTraining {name}...")
        try:
            model = builder()
            model.fit(X_tr, y_tr)
            metrics = evaluate_model(model, X_test, y_test, label_encoder, name)
            all_results[name] = metrics
            trained_models[name] = model

            # Save model
            model_path = Path(save_dir) / f"{name.lower()}_model.pkl"
            joblib.dump(model, str(model_path))
            logger.info(f"Saved {name} → {model_path}")

        except Exception as e:
            logger.error(f"Failed to train {name}: {e}")

    # Save metrics JSON
    results_dir = config["paths"]["models_results"]
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    save_json({"models": all_results}, f"{results_dir}/classification_metrics.json")

    return all_results, trained_models


def load_model(model_name: str, model_dir: str = None):
    """Load a saved model from disk."""
    model_dir = model_dir or config["paths"]["models_saved"]
    path = Path(model_dir) / f"{model_name.lower()}_model.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return joblib.load(str(path))


def cross_validate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    model_name: str = "model"
) -> Dict:
    """Stratified k-fold cross-validation."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    auc_scores = []
    f1_scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        try:
            model_clone = joblib.loads(joblib.dumps(model))
            model_clone.fit(X_tr, y_tr)
            y_prob = model_clone.predict_proba(X_val)
            auc = roc_auc_score(y_val, y_prob, multi_class="ovr", average="macro")
            y_pred = model_clone.predict(X_val)
            f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
            auc_scores.append(auc)
            f1_scores.append(f1)
            logger.info(f"  Fold {fold+1}/{n_folds}: AUC={auc:.4f} | F1={f1:.4f}")
        except Exception as e:
            logger.warning(f"  Fold {fold+1} failed: {e}")

    result = {
        "model_name": model_name,
        "cv_auc_mean": float(np.mean(auc_scores)),
        "cv_auc_std": float(np.std(auc_scores)),
        "cv_f1_mean": float(np.mean(f1_scores)),
        "cv_f1_std": float(np.std(f1_scores)),
        "cv_auc_scores": auc_scores,
        "cv_f1_scores": f1_scores,
    }
    logger.info(f"[{model_name}] CV AUC: {result['cv_auc_mean']:.4f} ± {result['cv_auc_std']:.4f}")
    return result
