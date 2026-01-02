"""
02_severity_predictor.py
-------------------------
Page 2: Real-time epoch-by-epoch apnea severity prediction.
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

st.set_page_config(page_title="Severity Predictor — SleepSense", page_icon="🔴", layout="wide")

st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0a0e1a 0%, #0f172a 100%); }
h1 { color: #38bdf8 !important; } h2 { color: #7dd3fc !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a, #1e293b); border-right: 1px solid #334155; }
[data-testid="metric-container"] { background: linear-gradient(135deg, #1e293b, #0f172a); border: 1px solid #334155; border-radius: 12px; padding: 14px; }
.prob-bar-wrap { margin: 6px 0; }
</style>
""", unsafe_allow_html=True)

SEVERITY_COLORS = {"None": "#4ade80", "Mild": "#facc15", "Moderate": "#fb923c", "Severe": "#ef4444"}
LABEL_ORDER = ["None", "Mild", "Moderate", "Severe"]
DARK_TEMPLATE = dict(template="plotly_dark", paper_bgcolor="#0f172a", plot_bgcolor="#1e293b")


@st.cache_data
def load_data():
    feat_path = Path("data/features/all_subjects_features.parquet")
    return pd.read_parquet(str(feat_path)) if feat_path.exists() else pd.DataFrame()


@st.cache_resource
def load_model(model_name: str):
    import joblib
    path = Path(f"models/saved/{model_name.lower()}_model.pkl")
    if path.exists():
        return joblib.load(str(path))
    return None


@st.cache_data
def get_feature_cols(df: pd.DataFrame):
    meta = ["epoch_idx", "subject_id", "is_good_epoch", "sleep_stage",
            "severity", "ahi", "saved_at", "spo2_is_anomaly"]
    return [c for c in df.columns if c not in meta
            and pd.api.types.is_numeric_dtype(df[c])]


def predict_with_model(model, X: np.ndarray):
    """Safe model prediction with probability output."""
    try:
        # Handle NaN/inf
        X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        probs = model.predict_proba(X_clean)
        # Ensure 4 class columns
        if probs.shape[1] < 4:
            pad = np.zeros((len(probs), 4 - probs.shape[1]))
            probs = np.hstack([probs, pad])
        preds = probs.argmax(axis=1)
        return preds, probs
    except Exception as e:
        st.warning(f"Model prediction error: {e}. Using simulated predictions.")
        return None, None


def simulate_predictions(sub_df: pd.DataFrame) -> tuple:
    """Generate realistic simulated predictions when no model available."""
    n = len(sub_df)
    severity = sub_df["severity"].iloc[0] if not sub_df.empty else "Mild"
    true_label = LABEL_ORDER.index(severity)

    rng = np.random.default_rng(int(sub_df["subject_id"].iloc[0]) * 77 + 42 if "subject_id" in sub_df.columns else 42)

    # Use SpO2 features to create more realistic varied predictions
    probs = np.zeros((n, 4))
    spo2_pct = sub_df["spo2_pct_below_95"].values if "spo2_pct_below_95" in sub_df.columns else np.zeros(n)
    for i in range(n):
        # Higher SpO2 drops → higher severity probability
        spo2_stress = float(np.clip(spo2_pct[i] / 30.0, 0, 1))
        base = [0.6 - spo2_stress * 0.4, 0.25, 0.1 + spo2_stress * 0.15, 0.05 + spo2_stress * 0.25]
        # Shift toward true class
        base[true_label] += 0.3
        total = sum(base)
        base = [b / total for b in base]
        # Add noise
        p = rng.dirichlet([max(0.1, b * 8) for b in base])
        probs[i] = p
    preds = probs.argmax(axis=1)
    return preds, probs


def render_prob_bars(probs_single: np.ndarray, predicted_idx: int):
    """Render four probability bars with color coding."""
    for j, (label, color) in enumerate(zip(LABEL_ORDER, SEVERITY_COLORS.values())):
        p = float(probs_single[j])
        bar_width = int(p * 100)
        is_pred = j == predicted_idx
        border = f"border: 2px solid {color};" if is_pred else f"border: 1px solid #334155;"
        st.markdown(f"""
        <div class="prob-bar-wrap">
          <div style="display:flex; align-items:center; gap:10px;">
            <span style="color:{color}; width:80px; font-size:0.85rem; font-weight:{'700' if is_pred else '400'}">{label}</span>
            <div style="flex:1; background:#1e293b; border-radius:6px; height:22px; overflow:hidden; {border}">
              <div style="width:{bar_width}%; height:100%; background:{color}; border-radius:4px;
                          transition:width 0.3s ease;"></div>
            </div>
            <span style="color:#94a3b8; width:50px; text-align:right; font-size:0.85rem">{p:.1%}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────

st.title("🔴 Severity Predictor")
st.caption("Epoch-by-epoch apnea severity classification with probability scores")

df = load_data()
if df.empty:
    st.warning("No data found. Run: `python scripts/run_pipeline.py --mode synthetic`")
    st.stop()

with st.sidebar:
    st.markdown("## 🔴 Severity Predictor")
    subjects = sorted(df["subject_id"].unique().tolist())
    subject_id = st.selectbox("Patient", subjects, format_func=lambda x: f"Patient {x:02d}")
    model_choice = st.selectbox("Model", ["RandomForest", "XGBoost", "LightGBM", "LogisticRegression"])
    epoch_idx = st.slider("Inspect Epoch", 0, 799, 0)
    st.divider()
    st.info("💡 Predictions use trained models.\nIf models not found, simulated predictions are shown.")

sub_df = df[df["subject_id"] == subject_id].reset_index(drop=True)
severity_true = sub_df["severity"].iloc[0] if not sub_df.empty else "Unknown"
ahi = sub_df["ahi"].iloc[0] if "ahi" in sub_df.columns and not sub_df.empty else 0.0
feat_cols = get_feature_cols(df)
X = sub_df[feat_cols].fillna(0).values.astype(np.float32)

# Load model or simulate
model = load_model(model_choice)
if model is not None:
    preds, probs = predict_with_model(model, X)
    if preds is None:
        preds, probs = simulate_predictions(sub_df)
        pred_source = f"⚠️ Simulated ({model_choice} error)"
    else:
        pred_source = f"✅ {model_choice}"
else:
    preds, probs = simulate_predictions(sub_df)
    pred_source = "⚠️ Simulated (model not trained yet)"

# ── KPI Row ───────────────────────────────────────────────────────────────────
from sklearn.metrics import accuracy_score
y_true_int = [LABEL_ORDER.index(s) for s in sub_df["severity"]]
acc = accuracy_score(y_true_int, preds) if len(y_true_int) > 0 else 0.0
sev_counts = pd.Series([LABEL_ORDER[p] for p in preds]).value_counts()

c1, c2, c3, c4 = st.columns(4)
with c1:
    sev_col = SEVERITY_COLORS.get(severity_true, "#94a3b8")
    st.markdown(f"""<div style="background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px">
    <p style="color:#94a3b8; font-size:0.8rem; margin:0">True Severity</p>
    <p style="color:{sev_col}; font-size:1.6rem; font-weight:800; margin:0">{severity_true}</p>
    </div>""", unsafe_allow_html=True)
with c2: st.metric("AHI", f"{ahi:.1f}/hr")
with c3: st.metric("Epoch Accuracy", f"{acc:.1%}")
with c4: st.metric("Model", pred_source, help="Source of predictions")

st.divider()

# ── Epoch Inspector ────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader(f"Epoch {epoch_idx} Prediction")
    ep_pred = preds[min(epoch_idx, len(preds) - 1)]
    ep_probs = probs[min(epoch_idx, len(probs) - 1)]
    pred_label = LABEL_ORDER[ep_pred]
    pred_color = SEVERITY_COLORS[pred_label]

    st.markdown(f"""
    <div style="text-align:center; padding:20px; background:linear-gradient(135deg,#1e293b,#162032);
                border:2px solid {pred_color}; border-radius:16px; margin:10px 0">
      <p style="color:#94a3b8; margin:0; font-size:0.85rem">PREDICTED SEVERITY</p>
      <p style="color:{pred_color}; font-size:2.5rem; font-weight:900; margin:8px 0">{pred_label}</p>
      <p style="color:#64748b; margin:0; font-size:0.8rem">Epoch {epoch_idx} of {len(preds)-1}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Class Probabilities**")
    render_prob_bars(ep_probs, ep_pred)

with col_right:
    st.subheader("Full-Night Severity Timeline")
    from dashboard.components.charts import plot_severity_timeline
    pred_labels_all = [LABEL_ORDER[p] for p in preds]
    fig = plot_severity_timeline(pred_labels_all)
    st.plotly_chart(fig, use_container_width=True)

    # Prediction distribution pie
    pred_counts = pd.Series(pred_labels_all).value_counts()
    fig_pie = go.Figure(go.Pie(
        labels=pred_counts.index.tolist(),
        values=pred_counts.values.tolist(),
        marker_colors=[SEVERITY_COLORS.get(s, "#94a3b8") for s in pred_counts.index],
        hole=0.5,
    ))
    fig_pie.update_layout(
        title="Predicted Severity Distribution",
        height=280, **DARK_TEMPLATE, margin=dict(t=50),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

# ── Probability Heatmap ────────────────────────────────────────────────────────
st.divider()
st.subheader("Probability Heatmap — All Epochs")
n_display = min(len(probs), 200)
fig_hm = go.Figure(go.Heatmap(
    z=probs[:n_display].T,
    x=[f"E{i}" for i in range(n_display)],
    y=LABEL_ORDER,
    colorscale="RdYlGn_r",
    showscale=True,
    zmin=0, zmax=1,
))
fig_hm.update_layout(
    title=f"Class Probability Heatmap (first {n_display} epochs)",
    xaxis_title="Epoch", yaxis_title="Severity Class",
    height=280, **DARK_TEMPLATE,
    margin=dict(t=50, b=40),
)
st.plotly_chart(fig_hm, use_container_width=True)

# ── Per-Class F1 ──────────────────────────────────────────────────────────────
st.divider()
st.subheader("Classification Report")
from sklearn.metrics import classification_report
y_pred_labels = [LABEL_ORDER[p] for p in preds]
y_true_labels = sub_df["severity"].tolist()
try:
    report_dict = {}
    for label in LABEL_ORDER:
        tp = sum(1 for t, p in zip(y_true_labels, y_pred_labels) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true_labels, y_pred_labels) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true_labels, y_pred_labels) if t == label and p != label)
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        report_dict[label] = {"Precision": round(prec, 3), "Recall": round(rec, 3), "F1": round(f1, 3),
                               "Count": sum(1 for s in y_true_labels if s == label)}
    report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Class"})
    st.dataframe(report_df, use_container_width=True, hide_index=True)
except Exception:
    st.info("Classification report unavailable.")
