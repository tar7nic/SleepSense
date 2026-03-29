"""
shap_panel.py
--------------
SHAP visualization components for the SleepSense dashboard.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional
import streamlit as st


DARK_TEMPLATE = dict(template="plotly_dark", paper_bgcolor="#0f172a", plot_bgcolor="#1e293b")


def render_shap_importance(shap_result: Dict, top_n: int = 20) -> go.Figure:
    """
    Horizontal bar chart of mean |SHAP| values (global feature importance).
    shap_result: output from evaluator.generate_shap_explanations()
    """
    if not shap_result or "top_features" not in shap_result:
        fig = go.Figure()
        fig.update_layout(title="SHAP — No data available", **DARK_TEMPLATE)
        return fig

    top = shap_result["top_features"][:top_n]
    names = [t[0] for t in reversed(top)]
    vals = [t[1] for t in reversed(top)]

    # Gradient coloring
    norm_vals = np.array(vals) / (max(vals) + 1e-8)
    colors = px.colors.sample_colorscale("Viridis", norm_vals.tolist())

    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker_color=colors,
        text=[f"{v:.4f}" for v in vals],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"SHAP Feature Importance — {shap_result.get('model_name', '')} (Top {top_n})",
        xaxis_title="Mean |SHAP Value|",
        yaxis_title="Feature",
        height=max(400, top_n * 24),
        margin=dict(l=280, r=80, t=60, b=40),
        **DARK_TEMPLATE,
    )
    return fig


def render_shap_beeswarm_plotly(shap_result: Dict, top_n: int = 15) -> go.Figure:
    """
    Beeswarm-style scatter plot: x=SHAP value, y=feature, color=feature value.
    Approximated using scatter for multi-class (uses class 3 = Severe by default).
    """
    if not shap_result or "shap_values" not in shap_result:
        fig = go.Figure()
        fig.update_layout(title="SHAP Beeswarm — No data", **DARK_TEMPLATE)
        return fig

    shap_vals = shap_result["shap_values"]
    X_sample = shap_result.get("X_sample")
    feat_names = shap_result.get("feature_names", [])

    # Handle multi-class (list of arrays)
    if isinstance(shap_vals, list):
        sv = np.array(shap_vals[-1])  # use last class (Severe)
    else:
        sv = np.array(shap_vals)

    if sv.ndim == 1:
        sv = sv.reshape(1, -1)

    # Top features by mean absolute SHAP
    mean_abs = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n]

    fig = go.Figure()
    for rank, fi in enumerate(reversed(top_idx)):
        fname = feat_names[fi] if fi < len(feat_names) else f"feat_{fi}"
        sv_col = sv[:, fi]

        # Color by feature value
        if X_sample is not None and fi < X_sample.shape[1]:
            fv = X_sample[:, fi]
            norm_fv = (fv - fv.min()) / (fv.max() - fv.min() + 1e-8)
            colors = px.colors.sample_colorscale("RdBu_r", norm_fv.tolist())
        else:
            colors = ["#38bdf8"] * len(sv_col)

        # Jitter y-axis
        y_jitter = np.full(len(sv_col), rank) + np.random.uniform(-0.2, 0.2, len(sv_col))

        fig.add_trace(go.Scatter(
            x=sv_col, y=y_jitter,
            mode="markers",
            marker=dict(color=colors, size=4, opacity=0.7),
            name=fname,
            hovertemplate=f"<b>{fname}</b><br>SHAP: %{{x:.4f}}<extra></extra>",
            showlegend=False,
        ))

    fig.add_vline(x=0, line_color="#94a3b8", line_width=1)
    y_labels = [feat_names[fi] if fi < len(feat_names) else f"feat_{fi}" for fi in reversed(top_idx)]

    fig.update_layout(
        title=f"SHAP Beeswarm — {shap_result.get('model_name', '')} (Class: Severe)",
        xaxis_title="SHAP Value (impact on model output)",
        yaxis=dict(tickvals=list(range(top_n)), ticktext=y_labels),
        height=max(400, top_n * 28),
        margin=dict(l=280, r=60, t=60, b=40),
        **DARK_TEMPLATE,
    )
    return fig


def render_shap_waterfall(shap_result: Dict, sample_idx: int = 0) -> go.Figure:
    """
    Waterfall chart of SHAP contributions for a single prediction.
    """
    if not shap_result or "shap_values" not in shap_result:
        fig = go.Figure()
        fig.update_layout(title="SHAP Waterfall — No data", **DARK_TEMPLATE)
        return fig

    shap_vals = shap_result["shap_values"]
    feat_names = shap_result.get("feature_names", [])

    if isinstance(shap_vals, list):
        sv = np.array(shap_vals[-1])  # Severe class
    else:
        sv = np.array(shap_vals)

    if sv.ndim == 1 or sample_idx >= sv.shape[0]:
        sample_idx = 0

    sample_sv = sv[sample_idx]
    top_idx = np.argsort(np.abs(sample_sv))[::-1][:15]
    names = [feat_names[i] if i < len(feat_names) else f"feat_{i}" for i in top_idx]
    values = sample_sv[top_idx]

    colors = ["#ef4444" if v > 0 else "#4ade80" for v in values]

    fig = go.Figure(go.Waterfall(
        orientation="h",
        x=values, y=names,
        measure=["relative"] * len(values),
        connector=dict(line=dict(color="#475569", width=1)),
        increasing=dict(marker_color="#ef4444"),
        decreasing=dict(marker_color="#4ade80"),
        text=[f"{v:+.4f}" for v in values],
        textposition="outside",
    ))

    fig.update_layout(
        title=f"SHAP Waterfall — Sample {sample_idx} Contributions",
        xaxis_title="SHAP Contribution",
        height=max(400, len(names) * 28),
        margin=dict(l=280, r=80, t=60, b=40),
        **DARK_TEMPLATE,
    )
    return fig


def render_shap_summary_table(shap_result: Dict, top_n: int = 20) -> pd.DataFrame:
    """Return top features as a formatted DataFrame for st.dataframe()."""
    if not shap_result or "top_features" not in shap_result:
        return pd.DataFrame({"Feature": [], "Mean |SHAP|": []})

    rows = [
        {"Rank": i + 1, "Feature": name, "Mean |SHAP|": round(val, 6)}
        for i, (name, val) in enumerate(shap_result["top_features"][:top_n])
    ]
    return pd.DataFrame(rows)
