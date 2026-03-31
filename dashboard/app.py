"""
app.py
-------
SleepSense — Main Streamlit Dashboard Entry Point

Launch:
    streamlit run dashboard/app.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SleepSense — Sleep Apnea Monitor",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* Global dark theme refinements */
  .stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f172a 50%, #0d1829 100%); }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 20px;
    transition: transform 0.2s, border-color 0.2s;
  }
  [data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    border-color: #38bdf8;
  }
  [data-testid="metric-container"] label { color: #94a3b8 !important; font-size: 0.8rem !important; }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e2e8f0 !important; font-size: 1.8rem !important; font-weight: 700;
  }

  /* Sidebar styling */
  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a, #1e293b);
    border-right: 1px solid #334155;
  }

  /* Headers */
  h1 { color: #38bdf8 !important; font-weight: 800; letter-spacing: -0.5px; }
  h2 { color: #7dd3fc !important; font-weight: 700; }
  h3 { color: #bae6fd !important; font-weight: 600; }

  /* Badges */
  .severity-badge {
    display: inline-block; padding: 4px 14px; border-radius: 20px;
    font-size: 0.85rem; font-weight: 700; letter-spacing: 0.5px;
    text-transform: uppercase;
  }
  .sev-none     { background: #14532d; color: #4ade80; border: 1px solid #4ade80; }
  .sev-mild     { background: #713f12; color: #facc15; border: 1px solid #facc15; }
  .sev-moderate { background: #7c2d12; color: #fb923c; border: 1px solid #fb923c; }
  .sev-severe   { background: #450a0a; color: #ef4444; border: 1px solid #ef4444; }

  /* Cards */
  .info-card {
    background: linear-gradient(135deg, #1e293b, #162032);
    border: 1px solid #334155; border-radius: 12px;
    padding: 20px 24px; margin: 8px 0;
  }
  .info-card p { color: #94a3b8; margin: 4px 0; font-size: 0.9rem; }
  .info-card strong { color: #e2e8f0; }

  /* Tabs */
  [data-testid="stTabs"] button {
    color: #64748b; font-weight: 600;
    border-radius: 8px 8px 0 0;
  }
  [data-testid="stTabs"] button[aria-selected="true"] {
    color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8;
  }

  /* Dividers */
  hr { border-color: #334155; }

  /* Selectbox / slider */
  .stSelectbox label, .stSlider label { color: #94a3b8 !important; font-size: 0.85rem; }

  /* Footer */
  .footer {
    position: fixed; bottom: 0; width: 100%;
    text-align: center; padding: 8px;
    background: rgba(15,23,42,0.9); color: #475569;
    font-size: 0.75rem; border-top: 1px solid #1e293b;
  }
</style>
""", unsafe_allow_html=True)


# ── Data Loading ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner="Loading dataset...")
def load_features() -> pd.DataFrame:
    """Load feature dataset (synthetic or real)."""
    feat_path = Path("data/features/all_subjects_features.parquet")
    if feat_path.exists():
        return pd.read_parquet(str(feat_path))
    return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner="Loading models...")
def load_model_results() -> dict:
    """Load saved classification metrics."""
    results_path = Path("models/results/classification_metrics.json")
    if results_path.exists():
        import json
        with open(str(results_path)) as f:
            data = json.load(f)
        return data.get("models", {})
    return {}


@st.cache_data(ttl=3600)
def load_anomaly_results() -> dict:
    """Load saved anomaly detection metrics."""
    path = Path("models/results/anomaly_metrics.json")
    if path.exists():
        import json
        with open(str(path)) as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=3600)
def load_shap_results() -> dict:
    """Load SHAP importance JSON."""
    path = Path("models/results/shap_importance.json")
    if path.exists():
        import json
        with open(str(path)) as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=3600)
def load_spo2_epochs(subject_id: int) -> np.ndarray:
    """Load SpO2 epoch array for a subject."""
    path = Path(f"data/processed/subject_{subject_id:02d}_spo2.npy")
    if path.exists():
        return np.load(str(path))
    return None


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar(df: pd.DataFrame):
    """Render sidebar controls and return selected parameters."""
    with st.sidebar:
        st.markdown("## 🫁 SleepSense")
        st.markdown("*Sleep Apnea Severity Detection*")
        st.divider()

        # Pipeline status indicator
        feat_exists = Path("data/features/all_subjects_features.parquet").exists()
        models_exist = Path("models/results/classification_metrics.json").exists()

        st.markdown("**Pipeline Status**")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f"{'✅' if feat_exists else '⏳'} Features",
                help="Run pipeline to generate features"
            )
        with col2:
            st.markdown(
                f"{'✅' if models_exist else '⏳'} Models",
                help="Run pipeline to train models"
            )

        if not feat_exists:
            if st.button("⚡ Run Pipeline", use_container_width=True, type="primary"):
                with st.spinner("Generating synthetic data & training models..."):
                    try:
                        import subprocess
                        subprocess.run(
                            ["python", "scripts/run_pipeline.py", "--mode", "synthetic", "--skip-deep"],
                            capture_output=True, text=True, timeout=300
                        )
                        st.success("Pipeline complete! Refresh the page.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Pipeline failed: {e}")

        st.divider()

        # Subject selector
        if not df.empty and "subject_id" in df.columns:
            subjects = sorted(df["subject_id"].unique().tolist())
            subject_id = st.selectbox(
                "🔍 Select Patient", subjects,
                format_func=lambda x: f"Patient {x:02d}"
            )
            sub_df = df[df["subject_id"] == subject_id]
            severity = sub_df["severity"].iloc[0] if not sub_df.empty else "Unknown"
            ahi = sub_df["ahi"].iloc[0] if "ahi" in sub_df.columns and not sub_df.empty else 0.0

            # Severity badge
            sev_class = {"None": "sev-none", "Mild": "sev-mild",
                         "Moderate": "sev-moderate", "Severe": "sev-severe"}.get(severity, "sev-none")
            st.markdown(
                f'<div style="margin:10px 0"><span class="severity-badge {sev_class}">{severity}</span>'
                f'<span style="color:#94a3b8; margin-left:10px; font-size:0.85rem">AHI: {ahi:.1f}</span></div>',
                unsafe_allow_html=True
            )
        else:
            subject_id = 0
            severity = "Unknown"
            ahi = 0.0

        st.divider()
        st.markdown("**Settings**")
        epoch_window = st.slider("Epoch Display Window", 50, 800, 200, step=50)
        show_artifacts = st.checkbox("Show Artifact Epochs", value=False)

        st.divider()
        st.markdown("""
        <div style="color:#475569; font-size:0.75rem; line-height:1.6">
        <strong style="color:#64748b">Tech Stack</strong><br>
        Python · Scikit-learn · XGBoost<br>
        LightGBM · PyTorch · SHAP<br>
        MNE · Streamlit · Plotly
        </div>
        """, unsafe_allow_html=True)

    return subject_id, severity, ahi, epoch_window, show_artifacts


# ── Main Page ─────────────────────────────────────────────────────────────────

def main():
    # Load data
    df = load_features()
    model_results = load_model_results()
    anomaly_results = load_anomaly_results()
    shap_data = load_shap_results()

    # Sidebar
    subject_id, severity, ahi, epoch_window, show_artifacts = render_sidebar(df)

    # Header
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 10px 0">
      <h1 style="font-size:2.8rem; margin:0; background: linear-gradient(135deg, #38bdf8, #818cf8);
                 -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 900">
        🫁 SleepSense
      </h1>
      <p style="color:#64748b; font-size:1.1rem; margin-top:6px">
        Sleep Apnea Severity Detection &amp; SpO₂ Anomaly Monitoring
      </p>
    </div>
    """, unsafe_allow_html=True)

    # Pipeline not run yet
    if df.empty:
        st.markdown("---")
        st.markdown("""
        <div class="info-card" style="text-align:center; padding:40px">
          <div style="font-size:3rem">⚡</div>
          <h2 style="color:#38bdf8">Pipeline Not Yet Run</h2>
          <p style="font-size:1rem; color:#94a3b8; max-width:600px; margin:0 auto">
            Click <strong style="color:#38bdf8">Run Pipeline</strong> in the sidebar to generate synthetic
            physiological data, extract 50+ features, train 5 ML models, and run anomaly detection.
            This takes about 3–5 minutes.
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        with st.expander("ℹ️ How to use SleepSense", expanded=True):
            st.markdown("""
            **Option 1 — Synthetic Mode (Instant Demo)**
            ```bash
            python scripts/run_pipeline.py --mode synthetic
            streamlit run dashboard/app.py
            ```

            **Option 2 — Real Data (Sleep-EDF from PhysioNet)**
            ```bash
            python scripts/run_pipeline.py --mode real
            streamlit run dashboard/app.py
            ```

            **Option 3 — Just Generate Data**
            ```bash
            python scripts/generate_synthetic_data.py
            ```
            """)
        return

    # ── Summary KPIs ──────────────────────────────────────────────────────────
    st.markdown("---")

    # Compute summary stats
    n_subjects = df["subject_id"].nunique()
    n_epochs = len(df)
    n_features = len([c for c in df.columns if c not in
                      ["epoch_idx", "subject_id", "severity", "ahi", "sleep_stage", "is_good_epoch", "spo2_is_anomaly"]])
    best_auc = max((v.get("roc_auc_macro", 0) for v in model_results.values()), default=0.0)
    n_anomalies = int(df.get("spo2_is_anomaly", pd.Series([0])).sum()) if "spo2_is_anomaly" in df.columns else 0
    n_models = len(model_results)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1: st.metric("Subjects", n_subjects)
    with c2: st.metric("Epochs", f"{n_epochs:,}")
    with c3: st.metric("Features", n_features)
    with c4: st.metric("Best AUC", f"{best_auc:.3f}" if best_auc else "—")
    with c5: st.metric("Anomalies", f"{n_anomalies:,}")
    with c6: st.metric("Models", n_models if n_models else "—")

    # ── Quick Charts ──────────────────────────────────────────────────────────
    st.markdown("---")
    col_left, col_right = st.columns([1, 1])

    with col_left:
        from dashboard.components.charts import plot_class_distribution
        fig_dist = plot_class_distribution(df)
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_right:
        # Model AUC comparison
        if model_results:
            import plotly.express as px
            names = list(model_results.keys())
            aucs = [model_results[n].get("roc_auc_macro", 0) for n in names]
            f1s = [model_results[n].get("f1_macro", 0) for n in names]
            bar_df = pd.DataFrame({"Model": names, "ROC-AUC": aucs, "F1-macro": f1s})
            fig_bar = px.bar(bar_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
                             x="Model", y="Score", color="Metric", barmode="group",
                             template="plotly_dark",
                             color_discrete_map={"ROC-AUC": "#38bdf8", "F1-macro": "#818cf8"})
            fig_bar.update_layout(
                title="Model Performance at a Glance",
                paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
                height=350, yaxis=dict(range=[0, 1.05]),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("Train models to see performance charts here.")

    # ── Navigation hint ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; padding:20px 0">
      <p style="color:#64748b; font-size:0.95rem">
        Navigate using the <strong style="color:#38bdf8">pages</strong> in the sidebar →
        Signal Viewer · Severity Predictor · Anomaly Monitor · Model Scorecard
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="footer">SleepSense v1.0 · Sleep Apnea Detection from Physiological Time-Series · '
        'Data: PhysioNet Sleep-EDF</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
