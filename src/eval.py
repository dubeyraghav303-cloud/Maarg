import argparse
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy import stats
import matplotlib.pyplot as plt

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


def make_windows(series: np.ndarray, lookback: int, horizon: int):
    X, Y = [], []
    for t in range(lookback, len(series) - horizon):
        x = series[t - lookback : t]
        y = series[t : t + horizon]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        X.append(x)
        Y.append(y)
    if not X:
        return np.zeros((0, lookback, 1), dtype=np.float32), np.zeros((0, horizon), dtype=np.float32)
    X = np.array(X, dtype=np.float32)[..., None]
    Y = np.array(Y, dtype=np.float32)
    return X, Y


def evaluate(df: pd.DataFrame, model, device: str, lookback: int, horizon: int, out_dir: str, model_name: str):
    horizons = [15, 30, 60, 120, 24 * 60]
    step = 15
    results = []
    residual_stats = []
    os.makedirs(out_dir, exist_ok=True)

    all_residuals = {h: [] for h in horizons}
    all_stdres = {h: [] for h in horizons}

    for _, g in df.groupby("satellite_id"):
        series = g.sort_values("timestamp")["target"].to_numpy(dtype=np.float32)
        X, Y = make_windows(series, lookback, horizon)
        if len(X) == 0:
            continue
        with torch.no_grad():
            mu_list = []
            var_list = []
            bs = 256
            for i in range(0, len(X), bs):
                xb = torch.from_numpy(X[i : i + bs]).to(device)
                mu, logvar = model(xb)
                mu_list.append(mu.cpu().numpy())
                var_list.append(np.exp(logvar.cpu().numpy()))
            MU = np.concatenate(mu_list, axis=0)
            VAR = np.concatenate(var_list, axis=0)

        # compute metrics per requested horizon
        for h in horizons:
            k = h // step
            if k == 0 or k > horizon:
                mae = np.nan
                rmse = np.nan
            else:
                y_true = Y[:, k - 1]
                y_pred = MU[:, k - 1]
                v_pred = VAR[:, k - 1]
                resid = y_true - y_pred
                stdres = resid / np.maximum(np.sqrt(v_pred), 1e-6)
                all_residuals[h].append(resid)
                all_stdres[h].append(stdres)
                mae = float(np.mean(np.abs(resid)))
                rmse = float(np.sqrt(np.mean(resid ** 2)))
            results.append({"model": model_name, "horizon_min": h, "MAE": mae, "RMSE": rmse})

    # residual diagnostics
    for h in horizons:
        if len(all_stdres[h]) == 0:
            residual_stats.append({"model": model_name, "horizon_min": h, "KS": np.nan, "KS_p": np.nan, "skew": np.nan, "excess_kurt": np.nan})
            continue
        z = np.concatenate(all_stdres[h])
        ks, p = stats.kstest(z, "norm")
        skew = float(stats.skew(z, nan_policy="omit"))
        kurt = float(stats.kurtosis(z, fisher=True, nan_policy="omit"))
        residual_stats.append({"model": model_name, "horizon_min": h, "KS": float(ks), "KS_p": float(p), "skew": skew, "excess_kurt": kurt})

        # plots
        fig = plt.figure(figsize=(6, 5))
        stats.probplot(z, dist="norm", plot=plt)
        plt.title(f"Q-Q plot z residuals h={h}m")
        fig.savefig(os.path.join(out_dir, f"qq_h{h}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

        fig = plt.figure(figsize=(6, 4))
        plt.hist(stats.norm.cdf(z), bins=20, range=(0, 1), alpha=0.75)
        plt.title(f"PIT histogram h={h}m")
        fig.savefig(os.path.join(out_dir, f"pit_h{h}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    return pd.DataFrame(results), pd.DataFrame(residual_stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_path", type=str, default="data/processed/train_15min.parquet")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--model", type=str, default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--lookback", type=int, default=96)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--out_dir", type=str, default="reports")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    model = load_model(args.checkpoint, args.model, args.horizon, args.device)
    df = pd.read_parquet(args.processed_path)
    metrics, resid = evaluate(df, model, args.device, args.lookback, args.horizon, args.out_dir, args.model)
    metrics.to_csv(os.path.join(args.out_dir, "metrics.csv"), index=False)
    resid.to_csv(os.path.join(args.out_dir, "residual_stats.csv"), index=False)
    print(metrics.tail())


if __name__ == "__main__":
    main()


