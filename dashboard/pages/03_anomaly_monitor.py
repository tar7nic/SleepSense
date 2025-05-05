import streamlit as st
import plotly.graph_objects as go

from dashboard.utils import apply_dark_theme, load_json_results


apply_dark_theme()

st.markdown("<div class='title'>Anomaly Monitor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Review the SpO₂ anomaly detector results and how the combined pipeline behaves on the repository data.</div>", unsafe_allow_html=True)

metrics = load_json_results("anomaly_metrics.json")

st.markdown("<div class='card'>", unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Epochs", f"{metrics.get('n_epochs', 0):,}")
with col2:
    st.metric("Isolation Forest", f"{metrics['metrics_IsolationForest']['precision']:.2f} precision")
with col3:
    st.metric("Autoencoder", f"{metrics['metrics_Autoencoder']['recall']:.2f} recall")
with col4:
    st.metric("Combined", f"{metrics['metrics_Combined']['f1']:.2f} F1")
st.markdown("</div>", unsafe_allow_html=True)

labels = ["IsolationForest", "Autoencoder", "Combined"]
precision = [metrics['metrics_IsolationForest']['precision'], metrics['metrics_Autoencoder']['precision'], metrics['metrics_Combined']['precision']]
recall = [metrics['metrics_IsolationForest']['recall'], metrics['metrics_Autoencoder']['recall'], metrics['metrics_Combined']['recall']]

fig = go.Figure()
fig.add_trace(go.Bar(x=labels, y=precision, name="Precision", marker_color="#7c3aed"))
fig.add_trace(go.Bar(x=labels, y=recall, name="Recall", marker_color="#22c55e"))
fig.update_layout(template="plotly_dark", barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
fig.update_yaxes(title_text="Score")
st.plotly_chart(fig, use_container_width=True)

st.caption("The anomaly detector results are loaded from the repository’s model metrics artifact for a polished scorecard experience.")
