import argparse
import os
from typing import List

import numpy as np
import pandas as pd
import torch

from .models import LSTMDirect, TransformerDirect


def load_model(checkpoint: str, model_name: str, horizon: int, device: str = "cpu"):
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt.get("config", {})
    hidden = int(cfg.get("hidden", 128))
    layers = int(cfg.get("layers", 2))
    dropout = float(cfg.get("dropout", 0.1))
    if model_name == "lstm":
        model = LSTMDirect(input_size=1, hidden_size=hidden, num_layers=layers, dropout=dropout, horizon=horizon)
    else:
        model = TransformerDirect(input_size=1, d_model=hidden, nhead=8, num_layers=layers, dim_feedforward=hidden * 2, dropout=dropout, horizon=horizon)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


def forecast_day8(df: pd.DataFrame, model, lookback: int, horizon: int, device: str):
    # For each satellite, take last lookback window from the max day (day 7) and forecast next 96 steps (day 8)
    df = df.copy()
    df["date"] = df["timestamp"].dt.floor("D")
    last = df["date"].max()
    hist = df[df["date"] <= last]
    results_long = []
    results_flat = []
    for sid, g in hist.groupby("satellite_id"):
        g = g.sort_values("timestamp")
        arr = g["target"].to_numpy(dtype=np.float32)
        if len(arr) < lookback:
            continue
        x = arr[-lookback:]
        if np.isnan(x).any():
            # backfill simple if needed
            x = pd.Series(x).fillna(method="ffill").fillna(method="bfill").to_numpy(dtype=np.float32)
        xb = torch.from_numpy(x[None, :, None]).to(device)
        with torch.no_grad():
            mu, logvar = model(xb)
            mu = mu.cpu().numpy()[0]
            std = np.sqrt(np.exp(logvar.cpu().numpy()[0]))
        start_ts = g["timestamp"].iloc[-1] + pd.Timedelta(minutes=15)
        times = [start_ts + pd.Timedelta(minutes=15 * i) for i in range(horizon)]
        for k, ts in enumerate(times, start=1):
            results_long.append({
                "satellite_id": sid,
                "timestamp": ts,
                "horizon_minutes": 15 * k,
                "pred_mean": float(mu[k - 1]),
                "pred_std": float(std[k - 1]),
            })
        flat = {"satellite_id": sid, "timestamp": times[0]}
        for k in range(horizon):
            flat[f"pred_mean_h{k+1}"] = float(mu[k])
        for k in range(horizon):
            flat[f"pred_std_h{k+1}"] = float(std[k])
        results_flat.append(flat)
    long_df = pd.DataFrame(results_long)
    flat_df = pd.DataFrame(results_flat)
    return long_df, flat_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_path", type=str, default="data/processed/train_15min.parquet")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--model", type=str, default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--lookback", type=int, default=96)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--out_long", type=str, default="predictions/day8_predictions_long.csv")
    ap.add_argument("--out_flat", type=str, default="predictions/day8_predictions_flat.csv")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_long), exist_ok=True)
    model = load_model(args.checkpoint, args.model, args.horizon, args.device)
    df = pd.read_parquet(args.processed_path)
    long_df, flat_df = forecast_day8(df, model, args.lookback, args.horizon, args.device)
    long_df.to_csv(args.out_long, index=False)
    flat_df.to_csv(args.out_flat, index=False)
    print(f"Saved: {args.out_long} and {args.out_flat}")


if __name__ == "__main__":
    main()


