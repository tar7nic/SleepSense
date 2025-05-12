"""
evaluator.py
-------------
Evaluation utilities: metrics, ROC curves, confusion matrix, SHAP explanations,
and model comparison report.
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, confusion_matrix,
    roc_curve, classification_report, average_precision_score,
)
from sklearn.preprocessing import LabelBinarizer

import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from src.utils import load_config, setup_logging, save_json

logger = setup_logging()
config = load_config()

LABEL_ORDER = ["None", "Mild", "Moderate", "Severe"]
SEVERITY_COLORS = {
    "None": "#4ade80",
    "Mild": "#facc15",
    "Moderate": "#fb923c",
    "Severe": "#ef4444",
}


# ── Classification Metrics ────────────────────────────────────────────────────

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    label_names: List[str] = None,
    model_name: str = "model",
) -> Dict:
    """Compute comprehensive multi-class classification metrics."""
    label_names = label_names or LABEL_ORDER
    acc = float(accuracy_score(y_true, y_pred))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_per = f1_score(y_true, y_pred, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    roc_auc = float("nan")
    if y_prob is not None and len(np.unique(y_true)) >= 2:
        try:
            roc_auc = float(roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro",
                labels=np.arange(len(label_names))
            ))
        except Exception:
            pass

    n_classes = len(label_names)
    f1_dict = {}
    for i in range(min(len(f1_per), n_classes)):
        f1_dict[label_names[i]] = float(f1_per[i])

    return {
        "model_name": model_name,
        "accuracy": acc,
        "roc_auc_macro": roc_auc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "f1_per_class": f1_dict,
        "confusion_matrix": cm.tolist(),
        "label_names": label_names,
        "n_samples": len(y_true),
    }


# ── ROC Curves ────────────────────────────────────────────────────────────────

def plot_roc_curves_plotly(
    results_dict: Dict,
    save_path: str = None,
) -> go.Figure:
    """
    Plot multi-class OvR ROC curves for all models using Plotly.
    results_dict: {model_name: {y_test, y_prob, label_names, ...}}
    """
    colors = px.colors.qualitative.Plotly
    fig = make_subplots(
        rows=1, cols=1,
        subplot_titles=["ROC Curves — All Models (Macro OvR)"]
    )

    for i, (model_name, res) in enumerate(results_dict.items()):
        y_test = np.array(res.get("y_test", []))
        y_prob = res.get("y_prob")
        if y_prob is None or len(y_test) == 0:
            continue
        y_prob = np.array(y_prob)
        try:
            # Macro OvR: average individual class AUCs
            lb = LabelBinarizer()
            y_bin = lb.fit_transform(y_test)
            if y_bin.shape[1] == 1:
                continue
            fpr_list, tpr_list = [], []
            for cls_idx in range(y_bin.shape[1]):
                fpr, tpr, _ = roc_curve(y_bin[:, cls_idx], y_prob[:, cls_idx])
                fpr_list.append(fpr)
                tpr_list.append(tpr)

            # Macro mean
            all_fpr = np.unique(np.concatenate(fpr_list))
            mean_tpr = np.zeros_like(all_fpr)
            for fpr_i, tpr_i in zip(fpr_list, tpr_list):
                mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
            mean_tpr /= len(fpr_list)
            auc_val = res.get("roc_auc_macro", 0.0)

            fig.add_trace(go.Scatter(
                x=all_fpr, y=mean_tpr,
                mode="lines",
                name=f"{model_name} (AUC={auc_val:.3f})",
                line=dict(color=colors[i % len(colors)], width=2),
            ))
        except Exception as e:
            logger.warning(f"ROC curve failed for {model_name}: {e}")

    # Diagonal
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color="gray", dash="dash"), name="Random", showlegend=True
    ))
    fig.update_layout(
        title="ROC Curves — Apnea Severity Classification",
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        template="plotly_dark", height=500,
        legend=dict(x=0.6, y=0.05),
    )

    if save_path:
        fig.write_html(save_path)
        logger.info(f"ROC curves saved → {save_path}")
    return fig


# ── Confusion Matrix ──────────────────────────────────────────────────────────

def plot_confusion_matrix_plotly(
    cm: np.ndarray,
    label_names: List[str] = None,
    model_name: str = "model",
    normalize: bool = True,
) -> go.Figure:
    """Render confusion matrix as a Plotly heatmap."""
    label_names = label_names or LABEL_ORDER
    cm = np.array(cm)
    if normalize:
        cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        text_vals = [[f"{cm_display[i,j]:.2f}<br>({cm[i,j]})" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
    else:
        cm_display = cm.astype(float)
        text_vals = [[str(cm[i, j]) for j in range(cm.shape[1])] for i in range(cm.shape[0])]

    fig = go.Figure(data=go.Heatmap(
        z=cm_display, x=label_names, y=label_names,
        text=text_vals, texttemplate="%{text}",
        colorscale="Blues", showscale=True,
        zmin=0, zmax=1 if normalize else None,
    ))
    fig.update_layout(
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Predicted", yaxis_title="True",
        template="plotly_dark", height=400,
    )
    return fig


# ── SHAP Explanations ─────────────────────────────────────────────────────────

def generate_shap_explanations(
    model,
    X: np.ndarray,
    feature_names: List[str],
    model_name: str = "model",
    max_display: int = 20,
    save_dir: str = None,
) -> Dict:
    """
    Compute SHAP values using TreeExplainer (for tree models) or KernelExplainer.
    Returns dict with shap_values, feature_names, mean_abs_shap.
    """
    try:
        import shap
    except ImportError:
        logger.warning("SHAP not installed — skipping explanations.")
        return {}

    save_dir = save_dir or config["paths"]["models_results"]
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Sample for efficiency
    n_sample = min(500, len(X))
    X_sample = X[:n_sample]

    logger.info(f"[SHAP] Computing explanations for {model_name} on {n_sample} samples...")

    try:
        # Try TreeExplainer first (fast for tree-based models)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    except Exception:
        try:
            # Fallback: LinearExplainer
            explainer = shap.LinearExplainer(model, X_sample)
            shap_values = explainer.shap_values(X_sample)
        except Exception:
            try:
                # Last resort: KernelExplainer (slow)
                background = shap.kmeans(X_sample, min(50, n_sample))
                explainer = shap.KernelExplainer(
                    lambda x: model.predict_proba(x) if hasattr(model, "predict_proba") else model.predict(x),
                    background
                )
                shap_values = explainer.shap_values(X_sample[:50])
            except Exception as e:
                logger.error(f"All SHAP methods failed for {model_name}: {e}")
                return {}

    # Handle multi-class (shap_values is a list of arrays)
    if isinstance(shap_values, list):
        # Average absolute SHAP across classes
        mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        shap_array = shap_values  # list of (n_samples, n_features) per class
    else:
        mean_abs = np.abs(shap_values).mean(axis=0)
        shap_array = shap_values

    # Feature importance ranking
    top_idx = np.argsort(mean_abs)[::-1][:max_display]
    top_features = [(feature_names[i], float(mean_abs[i])) for i in top_idx]

    result = {
        "model_name": model_name,
        "top_features": top_features,
        "mean_abs_shap": mean_abs.tolist(),
        "feature_names": feature_names,
        "shap_values": shap_array,
        "X_sample": X_sample,
    }

    logger.info(f"[SHAP] Top feature: {top_features[0][0]} (mean |SHAP|={top_features[0][1]:.4f})")
    return result


def plot_shap_importance_plotly(shap_result: Dict, top_n: int = 20) -> go.Figure:
    """Plot SHAP feature importance as horizontal bar chart."""
    if not shap_result:
        return go.Figure()
    top = shap_result["top_features"][:top_n]
    names = [t[0] for t in reversed(top)]
    vals = [t[1] for t in reversed(top)]

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=px.colors.sequential.Viridis[::-1][:len(vals)],
    ))
    fig.update_layout(
        title=f"SHAP Feature Importance — {shap_result.get('model_name', '')} (Top {top_n})",
        xaxis_title="Mean |SHAP Value|", yaxis_title="Feature",
        template="plotly_dark", height=max(400, top_n * 22),
        margin=dict(l=250),
    )
    return fig


# ── Model Comparison Scorecard ────────────────────────────────────────────────

def model_comparison_report(all_results: Dict) -> pd.DataFrame:
    """
    Build a comparison DataFrame from all model metrics dicts.
    all_results: {model_name: metrics_dict}
    """
    rows = []
    for name, m in all_results.items():
        roc_auc_val = m.get("roc_auc_macro")
        row = {
            "Model": name,
            "ROC-AUC (macro)": round(roc_auc_val, 4) if roc_auc_val is not None and not pd.isna(roc_auc_val) else float("nan"),
            "F1 (macro)": round(m.get("f1_macro", 0.0), 4),
            "F1 (weighted)": round(m.get("f1_weighted", 0.0), 4),
            "Accuracy": round(m.get("accuracy", 0.0), 4),
        }
        # Per-class F1
        f1_per = m.get("f1_per_class", {})
        for cls in LABEL_ORDER:
            row[f"F1-{cls}"] = round(f1_per.get(cls, 0.0), 4)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(
        "ROC-AUC (macro)", ascending=False, na_position="last"
    ).reset_index(drop=True)
    return df


def plot_model_scorecard_plotly(comparison_df: pd.DataFrame) -> go.Figure:
    """Plot model scorecard as grouped bar chart."""
    metrics = ["ROC-AUC (macro)", "F1 (macro)", "F1 (weighted)", "Accuracy"]
    colors = px.colors.qualitative.Safe

    fig = go.Figure()
    for i, model_name in enumerate(comparison_df["Model"]):
        y_vals = [comparison_df.loc[comparison_df["Model"] == model_name, m].values[0] for m in metrics]
        fig.add_trace(go.Bar(
            name=model_name,
            x=metrics, y=y_vals,
            marker_color=colors[i % len(colors)],
            text=[f"{v:.3f}" for v in y_vals],
            textposition="outside",
        ))

    fig.update_layout(
        title="Model Comparison Scorecard",
        yaxis=dict(range=[0, 1.05]),
        barmode="group",
        template="plotly_dark", height=500,
        legend=dict(x=0.01, y=0.99),
    )
    return fig


# ── Save All Results ──────────────────────────────────────────────────────────

def save_all_results(
    all_metrics: Dict,
    comparison_df: pd.DataFrame,
    anomaly_metrics: Dict = None,
    save_dir: str = None,
):
    """Save metrics JSON, comparison CSV, and ROC figure."""
    save_dir = save_dir or config["paths"]["models_results"]
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # Serializable metrics
    def serialize(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        return str(obj)

    serializable = {}
    for name, m in all_metrics.items():
        if not isinstance(m, dict):
            continue
        serializable[name] = {k: serialize(v) if not isinstance(v, (dict, list, str, int, float, bool, type(None))) else v
                               for k, v in m.items()}

    save_json({"classification": serializable, "anomaly": anomaly_metrics or {}},
              f"{save_dir}/all_results.json")

    comparison_df.to_csv(f"{save_dir}/model_comparison.csv", index=False)
    logger.info(f"Results saved → {save_dir}/")

    # ROC curves HTML
    roc_fig = plot_roc_curves_plotly(all_metrics, save_path=f"{save_dir}/roc_curves.html")
    return roc_fig
