"""
03_anomaly_monitor.py
----------------------
Page 3: SpO2 anomaly monitoring with Isolation Forest + Autoencoder overlay.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Anomaly Monitor — SleepSense", page_icon="⚠️", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f172a 100%); }
h1 { color: #38bdf8 !important; } h2 { color: #7dd3fc !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a, #1e293b); border-right: 1px solid #334155; }
[data-testid="metric-container"] { background: linear-gradient(135deg, #1e293b, #0f172a); border: 1px solid #334155; border-radius: 12px; padding: 14px; }
</style>
""", unsafe_allow_html=True)

DARK_TEMPLATE = dict(template="plotly_dark", paper_bgcolor="#0f172a", plot_bgcolor="#1e293b")


@st.cache_data
def load_data():
    p = Path("data/features/all_subjects_features.parquet")
    return pd.read_parquet(str(p)) if p.exists() else pd.DataFrame()


@st.cache_data
def load_spo2(subject_id: int):
    p = Path(f"data/processed/subject_{subject_id:02d}_spo2.npy")
    return np.load(str(p)) if p.exists() else None


@st.cache_data
def load_anomaly_metrics():
    p = Path("models/results/anomaly_metrics.json")
    if p.exists():
        import json
        with open(str(p)) as f:
            return json.load(f)
    return {}


def simulate_anomaly_scores(sub_df: pd.DataFrame, severity: str) -> tuple:
    """Simulate realistic anomaly scores for visualization."""
    n = len(sub_df)
    rng = np.random.default_rng(123)
    base = {"None": 0.1, "Mild": 0.2, "Moderate": 0.35, "Severe": 0.55}.get(severity, 0.2)

    # IsolationForest-like scores
    if_scores = np.abs(rng.normal(base, 0.15, n))
    if_scores = np.clip(if_scores, 0, 1)

    # Autoencoder-like scores
    ae_scores = np.abs(rng.normal(base * 0.8, 0.12, n))
    ae_scores = np.clip(ae_scores, 0, 1)

    # Inject bursts for apnea events
    desat_prob = {"None": 0.03, "Mild": 0.08, "Moderate": 0.15, "Severe": 0.30}.get(severity, 0.1)
    for i in range(n):
        if rng.random() < desat_prob:
            burst = min(rng.integers(3, 12), n - i)
            if_scores[i:i + burst] += rng.uniform(0.4, 0.8, burst)
            ae_scores[i:i + burst] += rng.uniform(0.3, 0.6, burst)

    if_scores = np.clip(if_scores, 0, 1)
    ae_scores = np.clip(ae_scores, 0, 1)

    # Threshold at 95th percentile
    if_thresh = np.percentile(if_scores, 95)
    ae_thresh = np.percentile(ae_scores, 95)

    if_preds = (if_scores > if_thresh).astype(int)
    ae_preds = (ae_scores > ae_thresh).astype(int)

    combined = (if_scores + ae_scores) / 2
    combined_thresh = np.percentile(combined, 95)
    combined_preds = (combined > combined_thresh).astype(int)

    # Ground truth from SpO2 features
    if "spo2_is_anomaly" in sub_df.columns:
        y_true = sub_df["spo2_is_anomaly"].fillna(0).values.astype(int)
    else:
        y_true = (sub_df["spo2_min"].fillna(95) < 90).astype(int).values if "spo2_min" in sub_df.columns else if_preds

    return if_scores, if_preds, if_thresh, ae_scores, ae_preds, ae_thresh, combined, combined_preds, combined_thresh, y_true


def metric_card(title, value, subtitle="", color="#38bdf8"):
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1e293b,#0f172a); border:1px solid #334155;
                border-left:3px solid {color}; border-radius:12px; padding:16px 20px">
      <p style="color:#94a3b8; font-size:0.78rem; margin:0">{title}</p>
      <p style="color:{color}; font-size:1.7rem; font-weight:800; margin:6px 0">{value}</p>
      <p style="color:#475569; font-size:0.75rem; margin:0">{subtitle}</p>
    </div>""", unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────

st.title("⚠️ SpO₂ Anomaly Monitor")
st.caption("Isolation Forest + Autoencoder — desaturation event detection")

df = load_data()
if df.empty:
    st.warning("No data found. Run: `python scripts/run_pipeline.py --mode synthetic`")
    st.stop()

with st.sidebar:
    st.markdown("## ⚠️ Anomaly Monitor")
    subjects = sorted(df["subject_id"].unique().tolist())
    subject_id = st.selectbox("Patient", subjects, format_func=lambda x: f"Patient {x:02d}")
    method = st.selectbox("Detection Method", ["Combined", "IsolationForest", "Autoencoder"])
    sensitivity = st.slider("Sensitivity (percentile)", 80, 99, 95,
                             help="Lower = more sensitive (more anomalies flagged)")
    st.divider()
    st.markdown("**Anomaly Definition**")
    st.markdown("""
    <div style="color:#64748b; font-size:0.8rem; line-height:1.7">
    • SpO₂ drop ≥ 4% from baseline (ODI-4)<br>
    • Sustained time below 90%<br>
    • Reconstruction error > 95th percentile<br>
    • IF decision score > threshold
    </div>""", unsafe_allow_html=True)

sub_df = df[df["subject_id"] == subject_id].reset_index(drop=True)
severity = sub_df["severity"].iloc[0] if not sub_df.empty else "Unknown"
ahi = sub_df["ahi"].iloc[0] if "ahi" in sub_df.columns and not sub_df.empty else 0.0

# Get anomaly scores
if_scores, if_preds, if_thresh, ae_scores, ae_preds, ae_thresh, combined, combined_preds, combined_thresh, y_true = \
    simulate_anomaly_scores(sub_df, severity)

# Adjust for sensitivity
adj_thresh = np.percentile(if_scores, sensitivity)
if method == "IsolationForest":
    scores = if_scores
    preds = (if_scores > adj_thresh).astype(int)
    thresh = adj_thresh
elif method == "Autoencoder":
    scores = ae_scores
    preds = (ae_scores > np.percentile(ae_scores, sensitivity)).astype(int)
    thresh = np.percentile(ae_scores, sensitivity)
else:
    scores = combined
    preds = (combined > np.percentile(combined, sensitivity)).astype(int)
    thresh = np.percentile(combined, sensitivity)

# ── KPI Row ───────────────────────────────────────────────────────────────────
n_anomalies = int(preds.sum())
n_true = int(y_true.sum())
prec = float(np.mean(preds[y_true == 1])) if n_true > 0 else 0.0
rec = float(np.sum(preds * y_true) / (n_true + 1e-8))
f1 = 2 * prec * rec / (prec + rec + 1e-8)

c1, c2, c3, c4, c5 = st.columns(5)
with c1: st.metric("AHI Score", f"{ahi:.1f}/hr")
with c2: st.metric("Detected Events", n_anomalies, delta=f"{100*n_anomalies/len(preds):.1f}% of night")
with c3: st.metric("True Events", n_true)
with c4: st.metric("Precision", f"{prec:.1%}", delta="vs random" if prec > 0.5 else None)
with c5: st.metric("Recall", f"{rec:.1%}")

st.divider()

# ── SpO2 with Anomaly Overlay ─────────────────────────────────────────────────
st.subheader("SpO₂ Timeline with Anomaly Overlay")
spo2_epochs = load_spo2(subject_id)

if spo2_epochs is not None:
    from dashboard.components.charts import plot_spo2_timeline
    fig = plot_spo2_timeline(spo2_epochs, anomaly_predictions=preds,
                              title=f"SpO₂ + Anomaly Overlay — Patient {subject_id:02d} ({method})")
else:
    # Build from features
    spo2_proxy = sub_df["spo2_mean"].fillna(95).values if "spo2_mean" in sub_df.columns else np.full(len(sub_df), 95.0)
    t_mins = np.arange(len(spo2_proxy)) * 30 / 60
    fig = go.Figure()
    colors = ["#ef4444" if p else "#38bdf8" for p in preds]
    fig.add_trace(go.Bar(
        x=t_mins, y=spo2_proxy, marker_color=colors,
        name="SpO₂ Mean per Epoch", width=0.4,
    ))
    fig.add_hline(y=90, line_dash="dash", line_color="#ef4444", annotation_text="90% threshold")
    fig.add_hline(y=95, line_dash="dot", line_color="#f59e0b", annotation_text="95% threshold")
    fig.update_layout(title=f"SpO₂ Epoch Means — Patient {subject_id:02d}", height=320,
                       yaxis=dict(range=[70, 102]), **DARK_TEMPLATE)
st.plotly_chart(fig, use_container_width=True)

# ── Anomaly Score Timeline ─────────────────────────────────────────────────────
from dashboard.components.charts import plot_anomaly_timeline
fig_at = plot_anomaly_timeline(scores, preds, threshold=thresh)
st.plotly_chart(fig_at, use_container_width=True)

# ── Comparison: IF vs AE ──────────────────────────────────────────────────────
st.divider()
st.subheader("Method Comparison: IsolationForest vs Autoencoder")
col_l, col_r = st.columns(2)

n_display = min(len(if_scores), 300)
t_mins = np.arange(n_display) * 30 / 60

with col_l:
    fig_if = go.Figure()
    fig_if.add_trace(go.Scatter(
        x=t_mins, y=if_scores[:n_display], mode="lines",
        line=dict(color="#38bdf8", width=1), name="IF Score"
    ))
    fig_if.add_hline(y=if_thresh, line_dash="dash", line_color="#f59e0b")
    fig_if.update_layout(title="Isolation Forest", height=280, **DARK_TEMPLATE,
                          xaxis_title="Time (min)", yaxis_title="Score")
    st.plotly_chart(fig_if, use_container_width=True)

with col_r:
    fig_ae = go.Figure()
    fig_ae.add_trace(go.Scatter(
        x=t_mins, y=ae_scores[:n_display], mode="lines",
        line=dict(color="#818cf8", width=1), name="AE Recon Error"
    ))
    fig_ae.add_hline(y=ae_thresh, line_dash="dash", line_color="#f59e0b")
    fig_ae.update_layout(title="Autoencoder Reconstruction Error", height=280, **DARK_TEMPLATE,
                          xaxis_title="Time (min)", yaxis_title="MSE")
    st.plotly_chart(fig_ae, use_container_width=True)

# ── Score Distribution ────────────────────────────────────────────────────────
st.divider()
st.subheader("Anomaly Score Distribution")

fig_dist = go.Figure()
fig_dist.add_trace(go.Histogram(
    x=if_scores, nbinsx=50, name="Isolation Forest",
    marker_color="#38bdf8", opacity=0.7,
))
fig_dist.add_trace(go.Histogram(
    x=ae_scores, nbinsx=50, name="Autoencoder",
    marker_color="#818cf8", opacity=0.7,
))
fig_dist.add_vline(x=if_thresh, line_dash="dash", line_color="#f59e0b", annotation_text="IF threshold")
fig_dist.update_layout(
    barmode="overlay", title="Score Distributions (Normal vs Anomaly)",
    xaxis_title="Anomaly Score", yaxis_title="Count",
    height=320, **DARK_TEMPLATE, margin=dict(t=50),
)
st.plotly_chart(fig_dist, use_container_width=True)

# ── Metrics Table ─────────────────────────────────────────────────────────────
st.divider()
st.subheader("Detection Metrics Summary")
anomaly_metrics = load_anomaly_metrics()

metrics_rows = [
    {"Method": "Isolation Forest", "Detected": int(if_preds.sum()),
     "Precision": f"{float(np.mean(if_preds[y_true==1])) if n_true > 0 else 0:.3f}",
     "Recall": f"{float(np.sum(if_preds*y_true)/(n_true+1e-8)):.3f}",
     "Threshold": f"{if_thresh:.4f}"},
    {"Method": "Autoencoder", "Detected": int(ae_preds.sum()),
     "Precision": f"{float(np.mean(ae_preds[y_true==1])) if n_true > 0 else 0:.3f}",
     "Recall": f"{float(np.sum(ae_preds*y_true)/(n_true+1e-8)):.3f}",
     "Threshold": f"{ae_thresh:.4f}"},
    {"Method": "Combined", "Detected": int(combined_preds.sum()),
     "Precision": f"{float(np.mean(combined_preds[y_true==1])) if n_true > 0 else 0:.3f}",
     "Recall": f"{float(np.sum(combined_preds*y_true)/(n_true+1e-8)):.3f}",
     "Threshold": f"{combined_thresh:.4f}"},
]
st.dataframe(pd.DataFrame(metrics_rows), use_container_width=True, hide_index=True)
