import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils import apply_dark_theme, load_spo2_signal, load_subject_labels, load_subject_summary


apply_dark_theme()

st.markdown("<div class='title'>Signal Viewer</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Inspect representative SpO₂ traces and the associated sleep-stage annotations for the selected subject.</div>", unsafe_allow_html=True)

summary = load_subject_summary()
subject_ids = sorted(summary["subject_id"].astype(int).tolist())
subject_id = st.selectbox("Subject", subject_ids, index=0)

labels = load_subject_labels(subject_id)
spo2 = load_spo2_signal(subject_id)

st.markdown("<div class='card'>", unsafe_allow_html=True)
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Subject context")
    subj = summary[summary["subject_id"] == subject_id].iloc[0]
    st.write(f"Severity: **{subj['severity']}**")
    st.write(f"AHI: **{subj['ahi']:.1f}**")
    st.write(f"Epochs: **{subj['n_epochs']}**")
with col2:
    stage_counts = labels["sleep_stage"].value_counts().sort_index()
    st.subheader("Sleep stages")
    st.bar_chart(stage_counts)
st.markdown("</div>", unsafe_allow_html=True)

fig = go.Figure()
fig.add_trace(go.Scatter(y=spo2[:1000], mode="lines", line=dict(color="#7c3aed", width=2), name="SpO₂ signal"))
fig.update_layout(
    template="plotly_dark",
    margin=dict(l=10, r=10, t=10, b=10),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=320,
)
fig.update_yaxes(title_text="SpO₂ (%)")
fig.update_xaxes(title_text="Samples")
st.plotly_chart(fig, use_container_width=True)

st.caption("The visualization uses the preprocessed SpO₂ trace available in the repository data folder.")
