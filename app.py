import os
import glob
from typing import Optional, Tuple

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


st.set_page_config(page_title="GNSS Error Forecasting", layout="wide")


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(path)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_parquet(path: str) -> Optional[pd.DataFrame]:
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def file_exists(path: str) -> bool:
    return path and os.path.exists(path)


def section_overview(base_dir: str):
    st.subheader("Overview")
    paths = {
        "Processed data": os.path.join(base_dir, "data/processed/train_15min.parquet"),
        "Metrics": os.path.join(base_dir, "reports/metrics.csv"),
        "Residual stats": os.path.join(base_dir, "reports/residual_stats.csv"),
        "Diagnostics PDF": os.path.join(base_dir, "reports/residual_diagnostics.pdf"),
        "LSTM checkpoint": os.path.join(base_dir, "models/checkpoints/lstm_best.pt"),
        "Transformer checkpoint": os.path.join(base_dir, "models/checkpoints/transformer_best.pt"),
        "Predictions (LSTM long)": os.path.join(base_dir, "predictions/day8_predictions_long.csv"),
        "Predictions (LSTM flat)": os.path.join(base_dir, "predictions/day8_predictions_flat.csv"),
        "Predictions (Transformer long)": os.path.join(base_dir, "predictions/day8_predictions_long_transformer.csv"),
        "Predictions (Ensemble long)": os.path.join(base_dir, "predictions/day8_predictions_long_ensemble.csv"),
        "Submission zip": os.path.join(base_dir, "final_submission.zip"),
    }
    rows = []
    for name, p in paths.items():
        exists = file_exists(p)
        size = os.path.getsize(p) if exists else 0
        rows.append({"file": name, "path": p, "exists": exists, "size_bytes": size})
    st.dataframe(pd.DataFrame(rows))

    pdf_path = paths["Diagnostics PDF"]
    if file_exists(pdf_path):
        with open(pdf_path, "rb") as f:
            st.download_button("Download residual_diagnostics.pdf", f, file_name="residual_diagnostics.pdf")


def section_data(base_dir: str):
    st.subheader("Data")
    processed_path = os.path.join(base_dir, "data/processed/train_15min.parquet")
    df = load_parquet(processed_path)
    if df is None or len(df) == 0:
        st.warning("Processed dataset not found or empty.")
        return
    st.caption(f"Loaded: {processed_path}")
    st.dataframe(df.head(20))
    if "timestamp" in df.columns:
        df["date"] = pd.to_datetime(df["timestamp"]).dt.floor("D")
    counts = df.groupby(["satellite_id", "date"]).size().reset_index(name="count") if "date" in df.columns else None
    if counts is not None and len(counts) > 0:
        st.write("Counts per day per satellite")
        st.dataframe(counts.pivot(index="date", columns="satellite_id", values="count").fillna(0).tail(20))


def section_metrics(base_dir: str):
    st.subheader("Metrics")
    m_main = load_csv(os.path.join(base_dir, "reports/metrics.csv"))
    m_arima = load_csv(os.path.join(base_dir, "reports/metrics_arima.csv"))
    if m_main is None and m_arima is None:
        st.warning("No metrics found.")
        return
    if m_arima is not None:
        st.write("ARIMA/ETS metrics")
        st.dataframe(m_arima)
    if m_main is not None:
        st.write("Neural/other metrics")
        st.dataframe(m_main)
        # Plot MAE vs horizon per model
        if {"model", "horizon_min", "MAE"}.issubset(m_main.columns):
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, g in m_main.groupby("model"):
                ax.plot(g["horizon_min"], g["MAE"], marker="o", label=name)
            ax.set_xlabel("Horizon (minutes)")
            ax.set_ylabel("MAE")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)


def section_residuals(base_dir: str):
    st.subheader("Residual diagnostics")
    stats_df = load_csv(os.path.join(base_dir, "reports/residual_stats.csv"))
    if stats_df is not None:
        st.dataframe(stats_df)
    imgs = sorted(glob.glob(os.path.join(base_dir, "reports/qq_h*.png")))
    imgs += sorted(glob.glob(os.path.join(base_dir, "reports/pit_h*.png")))
    if imgs:
        cols = st.columns(3)
        for i, p in enumerate(imgs):
            cols[i % 3].image(p, caption=os.path.basename(p), use_column_width=True)
    else:
        st.info("No QQ/PIT plots found.")


def section_predictions(base_dir: str):
    st.subheader("Predictions (Day 8)")
    options = {
        "LSTM": os.path.join(base_dir, "predictions/day8_predictions_long.csv"),
        "Transformer": os.path.join(base_dir, "predictions/day8_predictions_long_transformer.csv"),
        "Ensemble": os.path.join(base_dir, "predictions/day8_predictions_long_ensemble.csv"),
    }
    model_choice = st.selectbox("Prediction file", list(options.keys()))
    path = options[model_choice]
    df = load_csv(path)
    if df is None or len(df) == 0:
        st.warning("Prediction file not found or empty.")
        return
    st.caption(f"Loaded: {path}")
    # Ensure timestamp as datetime
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    sat_ids = sorted(df["satellite_id"].dropna().unique().tolist())
    sid = st.selectbox("Satellite", sat_ids)
    g = df[df["satellite_id"] == sid].copy()
    if len(g) == 0:
        st.warning("No rows for selected satellite.")
        return
    st.dataframe(g.head(20))
    # Plot mean with std band if available
    has_std = "pred_std" in g.columns
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(g["timestamp"], g["pred_mean"], label="mean")
    if has_std:
        std = g["pred_std"].to_numpy()
        mu = g["pred_mean"].to_numpy()
        ax.fill_between(g["timestamp"], mu - 2 * std, mu + 2 * std, color="C0", alpha=0.2, label="±2σ")
    ax.set_title(f"Forecast: {model_choice} — {sid}")
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Predicted error (m)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)

    # Download
    csv_bytes = g.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered predictions (CSV)", csv_bytes, file_name=f"predictions_{model_choice}_{sid}.csv"
    )


def section_files(base_dir: str):
    st.subheader("Files & Downloads")
    zip_path = os.path.join(base_dir, "final_submission.zip")
    if file_exists(zip_path):
        with open(zip_path, "rb") as f:
            st.download_button("Download final_submission.zip", f, file_name="final_submission.zip")
    else:
        st.info("final_submission.zip not found.")

    pred_dir = os.path.join(base_dir, "predictions")
    if os.path.isdir(pred_dir):
        files = sorted(glob.glob(os.path.join(pred_dir, "*.csv")))
        for p in files:
            with open(p, "rb") as f:
                st.download_button(f"Download {os.path.basename(p)}", f, file_name=os.path.basename(p))


def main():
    st.title("GNSS Satellite Error Forecasting — Dashboard")
    st.caption("Explore data, metrics, residual diagnostics, and predictions.")

    base_dir = st.sidebar.text_input("Base directory", value=".")
    page = st.sidebar.radio("Navigate", ["Overview", "Data", "Metrics", "Residuals", "Predictions", "Files"], index=0)

    if page == "Overview":
        section_overview(base_dir)
    elif page == "Data":
        section_data(base_dir)
    elif page == "Metrics":
        section_metrics(base_dir)
    elif page == "Residuals":
        section_residuals(base_dir)
    elif page == "Predictions":
        section_predictions(base_dir)
    elif page == "Files":
        section_files(base_dir)


if __name__ == "__main__":
    main()


