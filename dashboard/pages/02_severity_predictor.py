import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from dashboard.utils import apply_dark_theme, load_subject_summary, load_subject_labels, severity_from_ahi


apply_dark_theme()

st.markdown("<div class='title'>Severity Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Explore the clinical risk flow from AHI-based labels into a severity interpretation panel.</div>", unsafe_allow_html=True)

summary = load_subject_summary()
subject_id = st.selectbox("Subject", sorted(summary["subject_id"].astype(int).tolist()), index=0)
subj = summary[summary["subject_id"] == subject_id].iloc[0]

ahi = float(subj["ahi"])
severity = severity_from_ahi(ahi)

st.markdown("<div class='card'>", unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("AHI", f"{ahi:.1f}", help="Apnea-Hypopnea Index")
with col2:
    st.metric("Assigned severity", severity)
with col3:
    st.metric("Epoch count", f"{int(subj['n_epochs']):,}")
st.markdown("</div>", unsafe_allow_html=True)

labels = load_subject_labels(subject_id)
stage_counts = labels["sleep_stage"].value_counts().sort_index()
fig = go.Figure(go.Bar(x=stage_counts.index.astype(str), y=stage_counts.values, marker_color="#22c55e"))
fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
fig.update_yaxes(title_text="Epoch count")
fig.update_xaxes(title_text="Sleep stage")
st.plotly_chart(fig, use_container_width=True)

st.info("The project uses subject-level severity labels derived from AHI thresholds, which makes this page a clinical summary rather than a per-epoch classifier UI.")
