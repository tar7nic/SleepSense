from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
LABELS_DIR = DATA_DIR / "labels"
RESULTS_DIR = ROOT / "models" / "results"


def apply_dark_theme() -> None:
    st.set_page_config(page_title="SleepSense", page_icon="🫁", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
        }
        .stApp {
            background: linear-gradient(135deg, #020617 0%, #111827 45%, #0f172a 100%);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.18);
            padding: 0.8rem 0.9rem;
            border-radius: 16px;
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.35);
        }
        div[data-testid="stMetricLabel"] {
            color: #cbd5e1;
        }
        div[data-testid="stMetricValue"] {
            color: #f8fafc;
            font-weight: 700;
        }
        .card {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 12px 30px rgba(2, 6, 23, 0.28);
        }
        .title {
            font-size: 2rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            color: #94a3b8;
            font-size: 1rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_subject_summary() -> pd.DataFrame:
    path = LABELS_DIR / "subject_summary.csv"
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_subject_labels(subject_id: int) -> pd.DataFrame:
    path = LABELS_DIR / f"subject_{subject_id:02d}_labels.parquet"
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_spo2_signal(subject_id: int, sample: int = 0) -> np.ndarray:
    path = PROCESSED_DIR / f"subject_{subject_id:02d}_spo2.npy"
    arr = np.load(path, allow_pickle=True)
    if arr.ndim == 2:
        return arr[sample]
    return arr


@st.cache_data(show_spinner=False)
def load_json_results(name: str) -> dict:
    path = RESULTS_DIR / name
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    path = RESULTS_DIR / "model_comparison.csv"
    return pd.read_csv(path)


def metric_card(title: str, value: str, delta: str | None = None, help_text: str | None = None) -> None:
    with st.container():
        st.markdown(f"<div class='card'><b>{title}</b><br><span style='font-size:1.25rem;font-weight:700'>{value}</span></div>", unsafe_allow_html=True)
        if delta:
            st.caption(delta)
        if help_text:
            st.caption(help_text)


def severity_from_ahi(ahi: float) -> str:
    if ahi < 5:
        return "None"
    if ahi < 15:
        return "Mild"
    if ahi < 30:
        return "Moderate"
    return "Severe"
