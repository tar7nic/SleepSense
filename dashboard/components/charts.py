"""
charts.py
----------
Reusable Plotly chart components for the SleepSense dashboard.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional

SEVERITY_COLORS = {
    "None":     "#4ade80",
    "Mild":     "#facc15",
    "Moderate": "#fb923c",
    "Severe":   "#ef4444",
}
STAGE_NAMES = {0: "Wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM", -1: "Unknown"}
STAGE_COLORS = {0: "#94a3b8", 1: "#818cf8", 2: "#60a5fa", 3: "#34d399", 4: "#f472b6", -1: "#475569"}
DARK_TEMPLATE = dict(template="plotly_dark", paper_bgcolor="#0f172a", plot_bgcolor="#1e293b")


def plot_spo2_timeline(
    spo2_epochs: np.ndarray,
    anomaly_scores: Optional[np.ndarray] = None,
    anomaly_predictions: Optional[np.ndarray] = None,
    severity_preds: Optional[List[str]] = None,
    sfreq: float = 100.0,
    epoch_duration: float = 30.0,
    title: str = "SpO₂ Timeline — Full Night",
) -> go.Figure:
    """
    Plot full-night SpO2 signal with anomaly overlay.
    spo2_epochs: (n_epochs, samples_per_epoch)
    """
    n_epochs, spe = spo2_epochs.shape
    spo2_flat = spo2_epochs.reshape(-1)
    t_minutes = np.linspace(0, n_epochs * epoch_duration / 60, len(spo2_flat))

    fig = go.Figure()

    # Main SpO2 trace
    fig.add_trace(go.Scatter(
        x=t_minutes, y=spo2_flat,
        mode="lines", name="SpO₂ (%)",
        line=dict(color="#38bdf8", width=1),
    ))

    # 90% and 95% threshold lines
    fig.add_hline(y=90, line_dash="dash", line_color="#ef4444", opacity=0.7,
                  annotation_text="90% threshold")
    fig.add_hline(y=95, line_dash="dot", line_color="#f59e0b", opacity=0.7,
                  annotation_text="95% threshold")

    # Anomaly overlay (red regions)
    if anomaly_predictions is not None:
        for ep_idx, is_anom in enumerate(anomaly_predictions):
            if is_anom:
                x0 = ep_idx * epoch_duration / 60
                x1 = (ep_idx + 1) * epoch_duration / 60
                fig.add_vrect(
                    x0=x0, x1=x1,
                    fillcolor="rgba(239,68,68,0.15)", line_width=0,
                    annotation_text="" if ep_idx > 0 else "Anomaly",
                    annotation_position="top left",
                )

    fig.update_layout(
        title=title,
        xaxis_title="Time (minutes)", yaxis_title="SpO₂ (%)",
        yaxis=dict(range=[70, 102]),
        height=350, **DARK_TEMPLATE,
        margin=dict(t=50, b=40),
    )
    return fig


def plot_full_night_signals(
    epoch_dict: Dict[str, np.ndarray],
    sfreq: float = 100.0,
    epoch_duration: float = 30.0,
    channels: List[str] = None,
    max_epochs: int = 200,
) -> go.Figure:
    """Multi-channel signal viewer (downsampled for performance)."""
    channels = channels or list(epoch_dict.keys())[:4]
    n_rows = len(channels)

    fig = make_subplots(
        rows=n_rows, cols=1,
        shared_xaxes=True,
        subplot_titles=[f"Channel: {ch}" for ch in channels],
        vertical_spacing=0.04,
    )

    colors = ["#38bdf8", "#4ade80", "#f472b6", "#facc15", "#fb923c"]

    for row, ch in enumerate(channels, start=1):
        if ch not in epoch_dict:
            continue
        epochs_arr = epoch_dict[ch][:max_epochs]
        signal = epochs_arr.reshape(-1)
        t_mins = np.linspace(0, len(epochs_arr) * epoch_duration / 60, len(signal))

        # Downsample for display
        ds = max(1, len(signal) // 5000)
        fig.add_trace(go.Scatter(
            x=t_mins[::ds], y=signal[::ds],
            mode="lines", name=ch,
            line=dict(color=colors[row % len(colors)], width=1),
            showlegend=True,
        ), row=row, col=1)
        fig.update_yaxes(title_text=ch[:15], row=row, col=1)

    fig.update_xaxes(title_text="Time (minutes)", row=n_rows, col=1)
    fig.update_layout(
        title="Full-Night Polysomnography Signals",
        height=200 * n_rows, **DARK_TEMPLATE,
        margin=dict(t=60, b=40),
    )
    return fig


def plot_hypnogram(
    sleep_stages: np.ndarray,
    epoch_duration: float = 30.0,
) -> go.Figure:
    """Plot sleep stage hypnogram as a step chart."""
    n_epochs = len(sleep_stages)
    t_mins = np.arange(n_epochs) * epoch_duration / 60

    # Invert for conventional hypnogram (deeper = lower)
    stage_inv = {0: 0, 1: -1, 2: -2, 3: -3, 4: 1, -1: 0}
    y_vals = [stage_inv.get(int(s), 0) for s in sleep_stages]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t_mins, y=y_vals,
        mode="lines", name="Sleep Stage",
        line=dict(color="#818cf8", width=2, shape="hv"),
        fill="tozeroy", fillcolor="rgba(129,140,248,0.15)",
    ))

    # Add color patches per stage (using rgba for compatibility)
    _stage_rgba = {
        0: "rgba(148,163,184,0.13)",  # Wake
        1: "rgba(129,140,248,0.13)",  # N1
        2: "rgba(96,165,250,0.13)",   # N2
        3: "rgba(52,211,153,0.13)",   # N3
        4: "rgba(244,114,182,0.13)",  # REM
    }
    for s_int, s_name in STAGE_NAMES.items():
        if s_int == -1:
            continue
        mask = sleep_stages == s_int
        if not mask.any():
            continue
        for ep_idx in np.where(mask)[0]:
            x0 = ep_idx * epoch_duration / 60
            x1 = (ep_idx + 1) * epoch_duration / 60
            fig.add_vrect(
                x0=x0, x1=x1,
                fillcolor=_stage_rgba.get(s_int, "rgba(148,163,184,0.1)"),
                line_width=0, layer="below",
            )

    fig.update_layout(
        title="Sleep Hypnogram",
        xaxis_title="Time (minutes)",
        yaxis=dict(
            tickvals=[1, 0, -1, -2, -3],
            ticktext=["REM", "Wake", "N1", "N2", "N3"],
            title="Sleep Stage",
        ),
        height=250, **DARK_TEMPLATE,
        margin=dict(t=40, b=40),
    )
    return fig


def plot_epoch_detail(
    epoch_dict: Dict[str, np.ndarray],
    epoch_idx: int,
    sfreq: float = 100.0,
    epoch_duration: float = 30.0,
) -> go.Figure:
    """Detailed view of a single epoch across all channels."""
    t = np.linspace(0, epoch_duration, int(sfreq * epoch_duration))
    n_ch = len(epoch_dict)
    colors = px.colors.qualitative.Plotly

    fig = make_subplots(rows=n_ch, cols=1, shared_xaxes=True,
                        vertical_spacing=0.04,
                        subplot_titles=[ch for ch in epoch_dict.keys()])

    for row, (ch, epochs_arr) in enumerate(epoch_dict.items(), start=1):
        if epoch_idx >= len(epochs_arr):
            continue
        ep = epochs_arr[epoch_idx]
        fig.add_trace(go.Scatter(
            x=t, y=ep, mode="lines", name=ch,
            line=dict(color=colors[row % len(colors)], width=1),
        ), row=row, col=1)

    fig.update_xaxes(title_text="Time (seconds)", row=n_ch, col=1)
    fig.update_layout(
        title=f"Epoch {epoch_idx} Detail View",
        height=160 * n_ch, **DARK_TEMPLATE,
        margin=dict(t=60, b=40),
    )
    return fig


def plot_severity_timeline(
    severity_preds: List[str],
    epoch_duration: float = 30.0,
) -> go.Figure:
    """Bar chart of predicted severity per epoch over time."""
    n = len(severity_preds)
    t_mins = [i * epoch_duration / 60 for i in range(n)]
    colors = [SEVERITY_COLORS.get(s, "#94a3b8") for s in severity_preds]

    fig = go.Figure(go.Bar(
        x=t_mins, y=[1] * n,
        marker_color=colors,
        hovertext=[f"Epoch {i}: {s}" for i, s in enumerate(severity_preds)],
        hoverinfo="text",
    ))

    # Add legend annotation
    for sev, col in SEVERITY_COLORS.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(size=12, color=col, symbol="square"),
            name=sev, showlegend=True,
        ))

    fig.update_layout(
        title="Epoch-by-Epoch Severity Predictions",
        xaxis_title="Time (minutes)", yaxis_visible=False,
        height=200, **DARK_TEMPLATE,
        margin=dict(t=50, b=40), showlegend=True,
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.3),
    )
    return fig


def plot_anomaly_timeline(
    anomaly_scores: np.ndarray,
    anomaly_predictions: np.ndarray,
    epoch_duration: float = 30.0,
    threshold: float = None,
) -> go.Figure:
    """Plot anomaly scores over time with threshold line."""
    n = len(anomaly_scores)
    t_mins = [i * epoch_duration / 60 for i in range(n)]

    colors = ["#ef4444" if p else "#38bdf8" for p in anomaly_predictions]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t_mins, y=anomaly_scores,
        mode="lines+markers",
        marker=dict(color=colors, size=5),
        line=dict(color="#475569", width=1),
        name="Anomaly Score",
    ))

    if threshold is not None:
        fig.add_hline(y=threshold, line_dash="dash", line_color="#f59e0b",
                      annotation_text=f"Threshold ({threshold:.3f})")

    fig.update_layout(
        title="Anomaly Scores — Full Night Timeline",
        xaxis_title="Time (minutes)", yaxis_title="Anomaly Score",
        height=320, **DARK_TEMPLATE,
        margin=dict(t=50, b=40),
    )
    return fig


def plot_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Donut chart of severity class distribution."""
    counts = df["severity"].value_counts()
    colors = [SEVERITY_COLORS.get(s, "#94a3b8") for s in counts.index]

    fig = go.Figure(go.Pie(
        labels=counts.index.tolist(),
        values=counts.values.tolist(),
        marker_colors=colors,
        hole=0.5,
        textinfo="label+percent",
    ))
    fig.update_layout(
        title="Severity Class Distribution",
        height=350, **DARK_TEMPLATE,
        margin=dict(t=50),
    )
    return fig


def plot_feature_distributions(df: pd.DataFrame, feature: str) -> go.Figure:
    """Violin + box plot of a feature broken down by severity."""
    fig = go.Figure()
    for sev in ["None", "Mild", "Moderate", "Severe"]:
        sub = df[df["severity"] == sev][feature].dropna()
        if sub.empty:
            continue
        col = SEVERITY_COLORS[sev]
        fig.add_trace(go.Violin(
            x=[sev] * len(sub), y=sub.values,
            name=sev, fillcolor=col + "44",
            line_color=col, box_visible=True, meanline_visible=True,
        ))
    fig.update_layout(
        title=f"Feature Distribution: {feature}",
        xaxis_title="Severity", yaxis_title=feature,
        height=380, **DARK_TEMPLATE,
        margin=dict(t=50, b=40),
    )
    return fig
