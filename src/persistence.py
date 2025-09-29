import argparse
import json
import os
from typing import Dict

import numpy as np
import pandas as pd


def load_processed(processed_path: str) -> pd.DataFrame:
    return pd.read_parquet(processed_path)


def last_day_holdout(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    # Determine last day by date in UTC
    df = df.copy()
    df["date"] = df["timestamp"].dt.floor("D")
    last_date = df["date"].max()
    train = df[df["date"] < last_date].drop(columns=["date"]) 
    test = df[df["date"] == last_date].drop(columns=["date"]) 
    return {"train": train, "test": test, "last_date": last_date}


def persistence_forecast(test_df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    # For each satellite, use last available value from train or previous in test for recursive persistence
    preds = []
    horizons = [15, 30, 60, 120, 24 * 60]
    for sat_id, gtest in test_df.groupby("satellite_id"):
        gtest = gtest.sort_values("timestamp").reset_index(drop=True)
        glast_train = train_df[train_df["satellite_id"] == sat_id].sort_values("timestamp")
        last_val = glast_train["target"].dropna().iloc[-1] if len(glast_train) and glast_train["target"].notna().any() else np.nan

        values = []
        for _, row in gtest.iterrows():
            if np.isnan(last_val):
                values.append(np.nan)
            else:
                values.append(last_val)
            # update last_val to observed target (recursive not used for pure persistence)
        gpred = gtest[["timestamp"]].copy()
        gpred["satellite_id"] = sat_id
        gpred["pred"] = values
        preds.append(gpred)

    pred_df = pd.concat(preds, ignore_index=True)
    # compute metrics for specified horizons using aligned timestamps
    metrics = []
    for h in horizons:
        offset = pd.Timedelta(minutes=h)
        merged = test_df.merge(
            pred_df.assign(timestamp=lambda d: d["timestamp"]),
            on=["satellite_id", "timestamp"],
            how="inner",
            suffixes=("_y", "_pred"),
        )
        # For persistence, evaluate y(t+h) vs y_hat(t)
        merged["timestamp_y"] = merged["timestamp"].astype("datetime64[ns, UTC]") + offset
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

    return pred_df, pd.DataFrame(metrics)


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed_path", type=str, default="data/processed/train_15min.parquet")
    parser.add_argument("--report", type=str, default="reports/metrics.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    df = load_processed(args.processed_path)
    split = last_day_holdout(df)
    preds, metrics = persistence_forecast(split["test"], split["train"])
    metrics.to_csv(args.report, index=False)
    print(metrics)


if __name__ == "__main__":
    cli()


