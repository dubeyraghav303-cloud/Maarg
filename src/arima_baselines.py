import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def last_day_split(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    df = df.copy()
    df["date"] = df["timestamp"].dt.floor("D")
    last = df["date"].max()
    train = df[df["date"] < last].drop(columns=["date"]) 
    test = df[df["date"] == last].drop(columns=["date"]) 
    return {"train": train, "test": test, "last_date": last}


def compute_horizon_metrics(train_df: pd.DataFrame, test_df: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    horizons = [15, 30, 60, 120, 24 * 60]
    step = 15
    metrics = []
    for h in horizons:
        k = h // step
        # align predictions generated at time t to future observation at t+h
        merged = preds.copy()
        merged["timestamp_y"] = merged["timestamp"] + pd.Timedelta(minutes=h)
        future = test_df[["satellite_id", "timestamp", "target"]].rename(columns={"timestamp": "timestamp_y", "target": "target_future"})
        merged = merged.merge(future, on=["satellite_id", "timestamp_y"], how="left")
        valid = merged["target_future"].notna() & merged["pred"].notna()
        if valid.sum() == 0:
            mae = np.nan
            rmse = np.nan
        else:
            err = merged.loc[valid, "target_future"] - merged.loc[valid, "pred"]
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
        metrics.append({"horizon_min": h, "MAE": mae, "RMSE": rmse})
    return pd.DataFrame(metrics)


def forecast_with_ets(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    preds = []
    for sid, gtr in train_df.groupby("satellite_id"):
        gte = test_df[test_df["satellite_id"] == sid].sort_values("timestamp")
        if len(gtr) < 10 or len(gte) == 0:
            continue
        y = gtr.sort_values("timestamp")["target"].to_numpy(dtype=float)
        try:
            model = ExponentialSmoothing(y, trend=None, seasonal=None, initialization_method="estimated")
            fit = model.fit(optimized=True)
            fh = len(gte)
            fc = fit.forecast(fh)
        except Exception:
            fc = np.full(len(gte), np.nan)
        preds.append(pd.DataFrame({
            "satellite_id": sid,
            "timestamp": gte["timestamp"].to_numpy(),
            "pred": fc,
        }))
    if not preds:
        return pd.DataFrame(columns=["satellite_id", "timestamp", "pred"])
    return pd.concat(preds, ignore_index=True)


def forecast_with_arima(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    preds = []
    for sid, gtr in train_df.groupby("satellite_id"):
        gte = test_df[test_df["satellite_id"] == sid].sort_values("timestamp")
        if len(gtr) < 20 or len(gte) == 0:
            continue
        y = gtr.sort_values("timestamp")["target"].to_numpy(dtype=float)
        try:
            # Simple SARIMAX with small order, robust to tiny samples
            model = SARIMAX(y, order=(1, 0, 0), enforce_stationarity=False, enforce_invertibility=False)
            fit = model.fit(disp=False)
            fh = len(gte)
            fc = fit.forecast(fh)
        except Exception:
            fc = np.full(len(gte), np.nan)
        preds.append(pd.DataFrame({
            "satellite_id": sid,
            "timestamp": gte["timestamp"].to_numpy(),
            "pred": fc,
        }))
    if not preds:
        return pd.DataFrame(columns=["satellite_id", "timestamp", "pred"])
    return pd.concat(preds, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_path", type=str, default="data/processed/train_15min.parquet")
    ap.add_argument("--method", type=str, default="ets", choices=["ets", "arima"])
    ap.add_argument("--report", type=str, default="reports/metrics_arima_ets.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    df = pd.read_parquet(args.processed_path)
    split = last_day_split(df)
    if args.method == "ets":
        preds = forecast_with_ets(split["train"], split["test"])
        method_name = "ETS"
    else:
        preds = forecast_with_arima(split["train"], split["test"])
        method_name = "ARIMA(1,0,0)"
    metrics = compute_horizon_metrics(split["train"], split["test"], preds)
    metrics.insert(0, "model", method_name)
    metrics.to_csv(args.report, index=False)
    print(metrics)


if __name__ == "__main__":
    main()


