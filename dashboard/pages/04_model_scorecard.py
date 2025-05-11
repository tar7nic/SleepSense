import streamlit as st
import plotly.express as px
import pandas as pd

from dashboard.utils import apply_dark_theme, load_model_comparison


apply_dark_theme()

st.markdown("<div class='title'>Model Scorecard</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Compare the trained classifiers using the stored model-comparison metrics from the repository.</div>", unsafe_allow_html=True)

frame = load_model_comparison().copy()
frame = frame.rename(columns={
    "ROC-AUC (macro)": "ROC-AUC",
    "F1 (macro)": "F1 Macro",
    "F1 (weighted)": "F1 Weighted",
    "Accuracy": "Accuracy",
})

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.dataframe(frame, use_container_width=True, hide_index=True)
st.markdown("</div>", unsafe_allow_html=True)

fig = px.bar(
    frame.sort_values(by="ROC-AUC", ascending=False),
    x="Model",
    y="ROC-AUC",
    color="Model",
    text="ROC-AUC",
    color_discrete_sequence=["#7c3aed", "#22c55e", "#f59e0b", "#ef4444", "#64748b", "#38bdf8"],
)
fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
st.plotly_chart(fig, use_container_width=True)

st.caption("These values come from the repository’s model_comparison.csv artifact, not the earlier placeholder classification JSON.")
