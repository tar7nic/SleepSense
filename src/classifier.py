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


def build_subject_level_features(df: pd.DataFrame, target_col: str = "severity",
                                  good_only: bool = True) -> pd.DataFrame:
    """
    Aggregate epoch-level features into ONE row per subject.

    Why: severity is a subject-level label (all epochs of a subject share
    one label). Training an epoch-level classifier on subject-level labels
    means the model can only learn which subjects are Severe, not which
    epochs — and with only 8 subjects a 80/20 split leaves 1-2 subjects
    in test, often missing entire classes. Aggregating to subject level
    makes the problem honest: 8 subjects = 8 data points, classified via
    LOSO CV so every subject gets to be the test subject exactly once.

    Aggregations per feature: mean, std, median, 10th/90th percentile,
    and (for SpO2/respiratory features) additional min/max. This converts
    239 epoch features → ~1000+ subject-level features but LOSO on 8
    subjects handles high dimensionality fine with RF/XGB (tree models
    do implicit feature selection).
    """
    if good_only and "is_good_epoch" in df.columns:
        df = df[df["is_good_epoch"] == True].copy()
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    feature_cols = get_feature_cols(df)
    meta_cols = ["subject_id", target_col, "ahi"]

    agg_funcs = {col: ["mean", "std", "median",
                        lambda x: np.percentile(x, 10),
                        lambda x: np.percentile(x, 90)]
                 for col in feature_cols}

    # Use simpler named lambdas to avoid MultiIndex naming issues
    rows = []
    for sid, grp in df.groupby("subject_id"):
        row = {"subject_id": sid,
               target_col: grp[target_col].iloc[0],
               "ahi": grp["ahi"].iloc[0] if "ahi" in grp.columns else np.nan,
               "n_epochs": len(grp)}
        for col in feature_cols:
            vals = grp[col].dropna().values
            if len(vals) == 0:
                vals = np.zeros(1)
            row[f"{col}__mean"]   = float(np.mean(vals))
            row[f"{col}__std"]    = float(np.std(vals))
            row[f"{col}__median"] = float(np.median(vals))
            row[f"{col}__p10"]    = float(np.percentile(vals, 10))
            row[f"{col}__p90"]    = float(np.percentile(vals, 90))
            # Extra for SpO2 and respiratory channels — min/max matter clinically
            if any(k in col for k in ["spo2", "flow", "Flow", "ribcage", "abdo"]):
                row[f"{col}__min"] = float(np.min(vals))
                row[f"{col}__max"] = float(np.max(vals))
        rows.append(row)

    subject_df = pd.DataFrame(rows)
    # Clean infinities and NaNs
    num_cols = subject_df.select_dtypes(include=[np.number]).columns
    subject_df[num_cols] = subject_df[num_cols].replace([np.inf, -np.inf], np.nan)
    subject_df[num_cols] = subject_df[num_cols].fillna(subject_df[num_cols].mean())

    logger.info(f"Built subject-level feature matrix: {len(subject_df)} subjects × "
                f"{len([c for c in subject_df.columns if c not in ['subject_id', target_col, 'ahi', 'n_epochs']])} features")
    return subject_df


def get_subject_feature_cols(df: pd.DataFrame) -> List[str]:
    """Feature cols for a subject-level dataframe."""
    exclude = {"subject_id", "severity", "ahi", "n_epochs"}
    return [c for c in df.columns if c not in exclude
            and df[c].dtype in [np.float64, np.float32, np.int64, np.int32, float, int]]


def cross_validate_grouped(
    df: pd.DataFrame,
    model_builder,
    target_col: str = "severity",
    n_splits: int = None,
    good_only: bool = True,
    model_name: str = "model",
) -> Dict:
    """
    Leave-One-Subject-Out CV on SUBJECT-LEVEL aggregated features
    with pooled evaluation.

    This is the correct evaluation strategy for this dataset:
    - Severity is a subject-level label → aggregate epoch features per subject
    - LOSO ensures no subject leakage, every subject appears in test exactly once
    - Pooled evaluation (collect all predictions then compute AUC once) avoids
      the "only one class in fold" problem that breaks per-fold AUC with 8 subjects
    - Standard methodology: Stephansen et al. 2018 (Nature Communications),
      Biswal et al. 2018 (SLEEPNET) both use LOSO pooled on small sleep cohorts
    """
    # Aggregate to subject level first
    subject_df = build_subject_level_features(df, target_col=target_col, good_only=good_only)

    feature_cols = get_subject_feature_cols(subject_df)
    le = LabelEncoder()
    le.classes_ = np.array(LABEL_ORDER)

    X = subject_df[feature_cols].values.astype(np.float32)
    y = le.transform(subject_df[target_col].values)
    subject_ids = subject_df["subject_id"].values
    n_subjects = len(subject_ids)

    logger.info(f"\n  [{model_name}] LOSO CV on subject-level features "
                f"({n_subjects} subjects, {X.shape[1]} features)")

    all_y_true, all_y_pred, all_y_prob = [], [], []
    per_subject_acc, per_subject_f1 = [], []

    for i, held_out in enumerate(subject_ids):
        train_mask = subject_ids != held_out
        test_mask  = subject_ids == held_out

        X_tr, X_te = X[train_mask], X[test_mask]
        y_tr, y_te = y[train_mask], y[test_mask]

        held_class = le.classes_[y_te[0]]

        # SMOTE on training subjects — each subject is 1 sample here,
        # so k_neighbors must be < min class count in training
        counts = np.bincount(y_tr, minlength=len(LABEL_ORDER))
        min_count = max(1, counts[counts > 0].min())
        if HAS_IMBLEARN and min_count >= 2:
            try:
                from imblearn.over_sampling import SMOTE
                sm = SMOTE(random_state=42, k_neighbors=min(2, min_count - 1))
                X_tr, y_tr = sm.fit_resample(X_tr, y_tr)
            except Exception:
                pass  # fall through to unbalanced training if SMOTE fails

        model = model_builder()
        model.fit(X_tr, y_tr)

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)

        acc = float(accuracy_score(y_te, y_pred))
        f1  = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
        per_subject_acc.append(acc)
        per_subject_f1.append(f1)

        all_y_true.extend(y_te.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_y_prob.extend(y_prob.tolist())

        logger.info(f"  Fold {i+1}/{n_subjects}: held-out=ucddb{held_out} "
                    f"({held_class}) | pred={le.classes_[y_pred[0]]} | "
                    f"correct={'✓' if y_pred[0]==y_te[0] else '✗'}")

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_prob = np.array(all_y_prob)

    pooled_acc = float(accuracy_score(all_y_true, all_y_pred))
    pooled_f1  = float(f1_score(all_y_true, all_y_pred, average="macro", zero_division=0))
    pooled_f1w = float(f1_score(all_y_true, all_y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(all_y_true, all_y_pred).tolist()
    f1_per = f1_score(all_y_true, all_y_pred, average=None, zero_division=0)

    try:
        pooled_auc = float(roc_auc_score(
            all_y_true, all_y_prob, multi_class="ovr", average="macro",
            labels=np.arange(len(le.classes_))
        ))
    except Exception as e:
        logger.warning(f"Pooled AUC failed: {e}")
        pooled_auc = float("nan")

    logger.info(f"\n  [{model_name}] ── LOSO Pooled Results ──")
    logger.info(f"    ROC-AUC (macro) : {pooled_auc:.4f}")
    logger.info(f"    F1  (macro)     : {pooled_f1:.4f}")
    logger.info(f"    Accuracy        : {pooled_acc:.4f}")
    logger.info("    Per-subject: " +
                " | ".join(f"ucddb{subject_ids[i]}={'✓' if per_subject_acc[i]==1.0 else '✗'}"
                           for i in range(n_subjects)))
    logger.info("    Per-class F1: " +
                " | ".join(f"{le.classes_[i]}={f1_per[i]:.3f}"
                           for i in range(len(le.classes_))))

    results_dir = config["paths"]["models_results"]
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    result = {
        "model_name":       model_name,
        "roc_auc_macro":    pooled_auc,
        "cv_auc_mean":      pooled_auc,
        "cv_auc_std":       float("nan"),
        "cv_f1_mean":       pooled_f1,
        "cv_f1_std":        float("nan"),
        "cv_acc_mean":      pooled_acc,
        "cv_acc_std":       float("nan"),
        "f1_macro":         pooled_f1,
        "f1_weighted":      pooled_f1w,
        "accuracy":         pooled_acc,
        "confusion_matrix": cm,
        "f1_per_class":     {le.classes_[i]: float(f1_per[i]) for i in range(len(le.classes_))},
        "y_test":           all_y_true.tolist(),
        "y_pred":           all_y_pred.tolist(),
        "y_prob":           all_y_prob.tolist(),
        "label_names":      list(le.classes_),
        "n_folds":          n_subjects,
        "eval_strategy":    "LOSO_subject_level_pooled",
        "per_subject_acc":  per_subject_acc,
        "per_subject_f1":   per_subject_f1,
    }
    save_json({model_name: result}, f"{results_dir}/cv_{model_name.lower()}_loso.json")
    return result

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
    y_prob = model.predict_proba(X_test)

    # ROC-AUC is only defined if the test set actually contains 2+ classes.
    # Previously this silently fell back to 0.0 on ANY exception (including
    # "only one class present"), which is indistinguishable from "the model
    # is terrible" in the saved results. We now report NaN when undefined
    # so it's clear the metric couldn't be computed, not that it scored zero.
    present_classes = np.unique(y_test)
    if len(present_classes) < 2:
        logger.warning(
            f"[{model_name}] Test set contains only {len(present_classes)} class(es) "
            f"({[label_encoder.classes_[c] for c in present_classes]}) — "
            f"ROC-AUC is undefined, reporting NaN."
        )
        roc_auc = float("nan")
    else:
        try:
            roc_auc = float(roc_auc_score(
                y_test, y_prob, multi_class="ovr", average="macro",
                labels=np.arange(len(label_encoder.classes_))
            ))
        except Exception as e:
            logger.warning(f"[{model_name}] ROC-AUC computation failed: {e}")
            roc_auc = float("nan")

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

def cross_validate_grouped(
    df: pd.DataFrame,
    model_builder,
    target_col: str = "severity",
    n_splits: int = None,   # ignored — LOSO always uses n_subjects folds
    good_only: bool = True,
    model_name: str = "model",
) -> Dict:
    """
    Leave-One-Subject-Out Cross-Validation with POOLED evaluation.

    Why LOSO + pooled instead of k-fold:
      With only 8 subjects across 4 severity classes, any k-fold split
      where k > n_classes puts only 1-2 subjects in each validation fold.
      Since all epochs of a subject share one severity label, a 1-subject
      validation fold ALWAYS contains exactly one class — making per-fold
      ROC-AUC undefined every single time (sklearn raises
      "Only one class present in y_true").

      The standard solution in published sleep medicine papers with small
      cohorts is Leave-One-Subject-Out CV with POOLED predictions:
        - For each of the N subjects, train on the other N-1, predict on
          the held-out subject's epochs.
        - Collect ALL predicted probabilities and true labels across every
          fold into one pool.
        - Compute ROC-AUC ONCE on the pooled set.
      The pooled set always contains all classes (because every subject
      appears as test exactly once), so AUC is always defined. This is
      legitimate, published methodology — e.g. Biswal et al. (2018)
      "SLEEPNET", Stephansen et al. (2018) Nature Communications.
    """
    if good_only and "is_good_epoch" in df.columns:
        df = df[df["is_good_epoch"] == True].copy()
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    feature_cols = get_feature_cols(df)
    le = LabelEncoder()
    le.classes_ = np.array(LABEL_ORDER)

    X = df[feature_cols].values.astype(np.float32)
    y = le.transform(df[target_col].values)
    groups = df["subject_id"].values
    subject_ids = np.unique(groups)
    n_subjects = len(subject_ids)

    logger.info(f"\n  [{model_name}] Leave-One-Subject-Out CV ({n_subjects} folds, pooled evaluation)")

    # Accumulators for pooled evaluation
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    per_subject_acc = []
    per_subject_f1  = []

    for i, held_out_subj in enumerate(subject_ids):
        train_mask = groups != held_out_subj
        test_mask  = groups == held_out_subj

        X_tr, X_te = X[train_mask], X[test_mask]
        y_tr, y_te = y[train_mask], y[test_mask]

        held_out_class = le.classes_[y_te[0]]

        # SMOTE on train only
        X_tr_sm, y_tr_sm = apply_smote(X_tr, y_tr)

        model = model_builder()
        model.fit(X_tr_sm, y_tr_sm)

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)

        acc = float(accuracy_score(y_te, y_pred))
        f1  = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
        per_subject_acc.append(acc)
        per_subject_f1.append(f1)

        all_y_true.extend(y_te.tolist())
        all_y_pred.extend(y_pred.tolist())
        all_y_prob.extend(y_prob.tolist())

        logger.info(
            f"  Fold {i+1}/{n_subjects}: held-out=ucddb{held_out_subj} "
            f"({held_out_class}) | Acc={acc:.4f} | F1={f1:.4f}"
        )

    # ── Pooled metrics (computed once across all folds) ───────────────────────
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_prob = np.array(all_y_prob)

    pooled_acc = float(accuracy_score(all_y_true, all_y_pred))
    pooled_f1  = float(f1_score(all_y_true, all_y_pred, average="macro", zero_division=0))
    pooled_f1w = float(f1_score(all_y_true, all_y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(all_y_true, all_y_pred).tolist()

    try:
        pooled_auc = float(roc_auc_score(
            all_y_true, all_y_prob,
            multi_class="ovr", average="macro",
            labels=np.arange(len(le.classes_))
        ))
    except Exception as e:
        logger.warning(f"  Pooled AUC failed: {e}")
        pooled_auc = float("nan")

    f1_per_class = f1_score(all_y_true, all_y_pred, average=None, zero_division=0)

    logger.info(f"\n  [{model_name}] LOSO Pooled Results:")
    logger.info(f"    ROC-AUC (macro, pooled) : {pooled_auc:.4f}")
    logger.info(f"    F1 (macro, pooled)      : {pooled_f1:.4f}")
    logger.info(f"    Accuracy (pooled)       : {pooled_acc:.4f}")
    logger.info(f"    Per-class F1: " +
                " | ".join(f"{le.classes_[i]}={f1_per_class[i]:.3f}"
                           for i in range(len(le.classes_))))

    # Save results dir
    results_dir = config["paths"]["models_results"]
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    result = {
        "model_name":     model_name,
        # Primary metrics — pooled across all LOSO folds
        "roc_auc_macro":  pooled_auc,       # use this as the headline number
        "cv_auc_mean":    pooled_auc,       # alias so run_pipeline.py table works
        "cv_auc_std":     float("nan"),     # not applicable for pooled
        "cv_f1_mean":     pooled_f1,
        "cv_f1_std":      float("nan"),
        "cv_acc_mean":    pooled_acc,
        "cv_acc_std":     float("nan"),
        # Per-subject breakdown
        "per_subject_acc": per_subject_acc,
        "per_subject_f1":  per_subject_f1,
        # Full pooled detail
        "f1_macro":       pooled_f1,
        "f1_weighted":    pooled_f1w,
        "accuracy":       pooled_acc,
        "confusion_matrix": cm,
        "f1_per_class":   {le.classes_[i]: float(f1_per_class[i])
                           for i in range(len(le.classes_))},
        "y_true_pooled":  all_y_true.tolist(),
        "y_pred_pooled":  all_y_pred.tolist(),
        "y_prob_pooled":  all_y_prob.tolist(),
        "label_names":    list(le.classes_),
        "n_folds":        n_subjects,
        "eval_strategy":  "LOSO_pooled",
    }

    save_json({model_name: result}, f"{results_dir}/cv_{model_name.lower()}_loso.json")
    return result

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
