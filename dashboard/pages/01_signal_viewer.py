"""
01_signal_viewer.py
--------------------
Page 1: Full-night polysomnography signal visualization.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Signal Viewer — SleepSense", page_icon="📡", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f172a 100%); }
h1 { color: #38bdf8 !important; } h2 { color: #7dd3fc !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a, #1e293b); border-right: 1px solid #334155; }
[data-testid="metric-container"] { background: linear-gradient(135deg, #1e293b, #0f172a); border: 1px solid #334155; border-radius: 12px; padding: 14px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    feat_path = Path("data/features/all_subjects_features.parquet")
    if feat_path.exists():
        return pd.read_parquet(str(feat_path))
    return pd.DataFrame()


@st.cache_data
def load_spo2(subject_id: int):
    path = Path(f"data/processed/subject_{subject_id:02d}_spo2.npy")
    return np.load(str(path)) if path.exists() else None


@st.cache_data
def load_labels(subject_id: int):
    path = Path(f"data/labels/subject_{subject_id:02d}_labels.parquet")
    return pd.read_parquet(str(path)) if path.exists() else pd.DataFrame()


def generate_demo_signals(subject_df, n_epochs, severity):
    """Generate demo multi-channel signals for visualization when .npy not available."""
    from scipy import signal as sp_signal
    rng = np.random.default_rng(42)
    spe = 3000  # 30s × 100Hz
    signals = {}

    spo2_base = {"None": 97.5, "Mild": 96.5, "Moderate": 95.0, "Severe": 93.0}.get(severity, 96.0)
    spo2 = np.zeros((n_epochs, spe))
    eeg = np.zeros((n_epochs, spe))
    resp = np.zeros((n_epochs, spe))
    emg = np.zeros((n_epochs, spe))

    t = np.linspace(0, 30, spe)
    for i in range(n_epochs):
        spo2[i] = spo2_base + rng.normal(0, 0.4, spe) + 0.3 * np.sin(2 * np.pi * 0.2 * t)
        spo2[i] = np.clip(spo2[i], 70, 100)
        eeg[i] = (rng.normal(0, 0.5, spe) + 2.0 * np.sin(2 * np.pi * 2 * t) +
                  1.0 * np.sin(2 * np.pi * 6 * t)) * 1e-5
        resp[i] = np.sin(2 * np.pi * 0.25 * t) + rng.normal(0, 0.05, spe)
        emg[i] = rng.normal(0, 0.5, spe)

    return {"SpO2 (%)": spo2, "EEG Fpz-Cz": eeg, "Respiration": resp, "EMG": emg}


# ── Main ──────────────────────────────────────────────────────────────────────

st.title("📡 Full-Night Signal Viewer")
st.caption("Visualize polysomnography channels and sleep architecture")

df = load_data()
if df.empty:
    st.warning("⚠️ No data found. Run the pipeline first: `python scripts/run_pipeline.py --mode synthetic`")
    st.stop()

# Sidebar controls
with st.sidebar:
    st.markdown("## 📡 Signal Viewer")
    subjects = sorted(df["subject_id"].unique().tolist())
    subject_id = st.selectbox("Patient", subjects, format_func=lambda x: f"Patient {x:02d}")
    epoch_range = st.slider("Epoch Range", 0, 800, (0, 200))
    st.divider()
    st.markdown("**Channels**")
    show_spo2 = st.checkbox("SpO₂", value=True)
    show_eeg = st.checkbox("EEG", value=True)
    show_resp = st.checkbox("Respiration", value=True)
    show_emg = st.checkbox("EMG", value=False)

sub_df = df[df["subject_id"] == subject_id]
label_df = load_labels(subject_id)
spo2_epochs = load_spo2(subject_id)
severity = sub_df["severity"].iloc[0] if not sub_df.empty else "Unknown"
ahi = sub_df["ahi"].iloc[0] if "ahi" in sub_df.columns and not sub_df.empty else 0.0

ep0, ep1 = epoch_range
ep_slice = slice(ep0, ep1)

# ── Patient Summary ────────────────────────────────────────────────────────────
sev_colors = {"None": "#4ade80", "Mild": "#facc15", "Moderate": "#fb923c", "Severe": "#ef4444"}
sev_col = sev_colors.get(severity, "#94a3b8")

col1, col2, col3, col4 = st.columns(4)
with col1: st.metric("Patient", f"#{subject_id:02d}")
with col2: st.metric("AHI Score", f"{ahi:.1f} /hr")
with col3:
    st.markdown(f"""<div style="padding:16px; background:#1e293b; border-radius:12px; border:1px solid #334155">
    <p style="color:#94a3b8; font-size:0.8rem; margin:0">Severity</p>
    <p style="color:{sev_col}; font-size:1.8rem; font-weight:800; margin:0">{severity}</p>
    </div>""", unsafe_allow_html=True)
with col4:
    n_ep = min(ep1 - ep0, len(sub_df))
    dur_h = n_ep * 30 / 3600
    st.metric("Displayed Duration", f"{dur_h:.1f} hrs")

st.divider()

# ── Hypnogram ─────────────────────────────────────────────────────────────────
if not label_df.empty and "sleep_stage" in label_df.columns:
    from dashboard.components.charts import plot_hypnogram
    stages_slice = label_df["sleep_stage"].values[ep_slice]
    st.subheader("Sleep Architecture")
    st.plotly_chart(plot_hypnogram(stages_slice), use_container_width=True)
    st.divider()

# ── SpO2 Signal ───────────────────────────────────────────────────────────────
if show_spo2:
    st.subheader("SpO₂ Signal")
    if spo2_epochs is not None:
        spo2_slice = spo2_epochs[ep_slice]
    else:
        rng = np.random.default_rng(subject_id)
        n_ep = ep1 - ep0
        spo2_slice = np.clip(
            np.column_stack([
                sub_df["spo2_mean"].values[ep_slice] if "spo2_mean" in sub_df.columns
                else np.full(n_ep, ahi + 90),
            ] * 30),
            70, 100
        ) if not sub_df.empty else np.full((n_ep, 3000), 96.0)
        spo2_slice += rng.normal(0, 0.3, spo2_slice.shape)

    from dashboard.components.charts import plot_spo2_timeline
    fig = plot_spo2_timeline(spo2_slice, title=f"SpO₂ Timeline — Patient {subject_id:02d}")
    st.plotly_chart(fig, use_container_width=True)

# ── Multi-Channel View ────────────────────────────────────────────────────────
st.subheader("Multi-Channel Signals")

channels_to_show = []
if show_eeg: channels_to_show.append("EEG Fpz-Cz")
if show_resp: channels_to_show.append("Respiration")
if show_emg: channels_to_show.append("EMG")

if channels_to_show:
    n_ep_display = ep1 - ep0
    spe = 3000
    rng = np.random.default_rng(subject_id + 999)
    t = np.linspace(0, 30, spe)
    epoch_dict = {}

    for ch in channels_to_show:
        arr = np.zeros((n_ep_display, spe))
        for i in range(n_ep_display):
            if "EEG" in ch:
                arr[i] = (rng.normal(0, 0.5, spe) + 2.0 * np.sin(2 * np.pi * 2 * t) +
                          1.0 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.28))) * 1e-5
            elif "Resp" in ch:
                arr[i] = np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 0.5)) + rng.normal(0, 0.05, spe)
            else:
                arr[i] = rng.normal(0, {"EMG": 0.5}.get(ch, 1.0), spe)
        epoch_dict[ch] = arr

    from dashboard.components.charts import plot_full_night_signals
    fig = plot_full_night_signals(epoch_dict, channels=channels_to_show, max_epochs=n_ep_display)
    st.plotly_chart(fig, use_container_width=True)

# ── Epoch Detail View ─────────────────────────────────────────────────────────
st.divider()
st.subheader("🔍 Epoch Detail Inspector")
epoch_idx = st.slider("Select Epoch", ep0, max(ep0 + 1, ep1 - 1), ep0)

rel_idx = epoch_idx - ep0
epoch_feats = sub_df.iloc[min(epoch_idx, len(sub_df) - 1)]

col_a, col_b, col_c = st.columns(3)
with col_a:
    spo2_val = epoch_feats.get("spo2_mean", 95.0)
    st.metric("SpO₂ Mean", f"{spo2_val:.1f}%",
              delta=f"{spo2_val - 95:.1f}%" if spo2_val != 95 else None)
with col_b:
    spo2_min = epoch_feats.get("spo2_min", 93.0)
    st.metric("SpO₂ Min", f"{spo2_min:.1f}%",
              delta=f"{spo2_min - 90:.1f}%" if spo2_min != 90 else None,
              delta_color="inverse")
with col_c:
    odi = epoch_feats.get("spo2_odi4", 0.0)
    st.metric("ODI-4", f"{odi:.0f}", help="Oxygen Desaturation Index (≥4% drops)")

# Feature table
st.markdown("**Selected Epoch Features (sample)**")
feat_cols_show = [c for c in sub_df.columns if c not in
                  ["epoch_idx", "subject_id", "severity", "ahi", "sleep_stage", "is_good_epoch", "spo2_is_anomaly"]
                  and "spo2" in c.lower() or "hrv" in c.lower() or "resp" in c.lower()][:12]
if feat_cols_show:
    feat_table = pd.DataFrame({
        "Feature": feat_cols_show,
        "Value": [f"{epoch_feats.get(c, 0.0):.4f}" for c in feat_cols_show],
    })
    st.dataframe(feat_table, use_container_width=True, hide_index=True)
