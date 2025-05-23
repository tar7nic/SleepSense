import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.utils import (
    apply_dark_theme,
    load_json_results,
    load_subject_summary,
    metric_card,
)


def main() -> None:
    apply_dark_theme()

    st.markdown("<div class='title'>SleepSense</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>A dark-mode monitoring workspace for apnea severity detection and SpO₂ anomaly analysis.</div>", unsafe_allow_html=True)

    summary = load_subject_summary()
    all_results = load_json_results("all_results.json")
    anomaly_metrics = load_json_results("anomaly_metrics.json")
    comparison = pd.read_csv("models/results/model_comparison.csv")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Subjects", f"{summary['subject_id'].nunique()}", "10 curated records", "Available cohort entries")
    with col2:
        metric_card("Epochs", f"{summary['n_epochs'].sum():,}", "800 per subject", "Total epochs in the label summary")
    with col3:
        best_model = comparison.sort_values(by="ROC-AUC (macro)", ascending=False).iloc[0]
        metric_card("Best model", best_model["Model"], f"AUC {best_model['ROC-AUC (macro)']:.2f}", "Highest macro ROC-AUC from the comparison CSV")
    with col4:
        metric_card("Anomalies", f"{anomaly_metrics.get('n_anomalies_combined', 0):,}", "Combined detector", "SpO₂ desaturation events flagged")

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Cohort overview")
    severity_counts = summary["severity"].value_counts(dropna=False).rename_axis("Severity").reset_index(name="Count")
    fig = px.bar(
        severity_counts,
        x="Severity",
        y="Count",
        color="Severity",
        text="Count",
        color_discrete_sequence=["#7c3aed", "#22c55e", "#f59e0b", "#ef4444", "#64748b"],
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
        margin=dict(l=10, r=10, t=10, b=10),
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='subtitle'>Use the pages in the sidebar to inspect signals, review severity risk, monitor desaturations, and compare model performance.</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
