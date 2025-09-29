import argparse
import os
import pandas as pd
import numpy as np


def load_metrics(path: str):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def weight_from_metrics(metrics: pd.DataFrame, model_name: str, horizon: int):
    if metrics is None:
        return None
    m = metrics[(metrics["model"] == model_name) & (metrics["horizon_min"] == horizon)]
    if len(m) == 0:
        return None
    mae = m.iloc[0]["MAE"]
    try:
        mae = float(mae)
        if np.isnan(mae) or mae <= 0:
            return None
        return 1.0 / mae
    except Exception:
        return None


def precision_weighted(mu1, s1, mu2, s2):
    v1 = s1 ** 2
    v2 = s2 ** 2
    w1 = 1.0 / np.maximum(v1, 1e-6)
    w2 = 1.0 / np.maximum(v2, 1e-6)
    v = 1.0 / (w1 + w2)
    mu = v * (w1 * mu1 + w2 * mu2)
    s = np.sqrt(v)
    return mu, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lstm_long", type=str, default="predictions/day8_predictions_long.csv")
    ap.add_argument("--trans_long", type=str, default="predictions/day8_predictions_long_transformer.csv")
    ap.add_argument("--metrics", type=str, default="reports/metrics.csv")
    ap.add_argument("--out_long", type=str, default="predictions/day8_predictions_long_ensemble.csv")
    ap.add_argument("--out_flat", type=str, default="predictions/day8_predictions_flat_ensemble.csv")
    args = ap.parse_args()

    lstm = pd.read_csv(args.lstm_long)
    trans = pd.read_csv(args.trans_long)
    metrics = load_metrics(args.metrics)

    # merge
    on_cols = ["satellite_id", "timestamp", "horizon_minutes"]
    df = lstm.merge(trans, on=on_cols, suffixes=("_lstm", "_trans"))

    rows = []
    for _, r in df.iterrows():
        h = int(r["horizon_minutes"])
        # heuristic: combine by precision if std present; otherwise inverse-MAE weights per horizon if available; else equal
        mu1, s1 = r["pred_mean_lstm"], r.get("pred_std_lstm", np.nan)
        mu2, s2 = r["pred_mean_trans"], r.get("pred_std_trans", np.nan)
        if not np.isnan(s1) and not np.isnan(s2) and s1 > 0 and s2 > 0:
            mu, s = precision_weighted(mu1, s1, mu2, s2)
        else:
            w1 = weight_from_metrics(metrics, "lstm", h) or 1.0
            w2 = weight_from_metrics(metrics, "transformer", h) or 1.0
            total = w1 + w2
            mu = (w1 * mu1 + w2 * mu2) / total
            s = np.nanmean([s1, s2]) if (not np.isnan(s1) or not np.isnan(s2)) else np.nan
        rows.append({
            "satellite_id": r["satellite_id"],
            "timestamp": r["timestamp"],
            "horizon_minutes": h,
            "pred_mean": float(mu),
            "pred_std": float(s) if not np.isnan(s) else np.nan,
        })
    long_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_long), exist_ok=True)
    long_df.to_csv(args.out_long, index=False)

    # flat
    flat_rows = []
    for (sid, ts), g in long_df.groupby(["satellite_id", "timestamp"]):
        g = g.sort_values("horizon_minutes")
        flat = {"satellite_id": sid, "timestamp": ts}
        mus = g["pred_mean"].to_numpy()
        stds = g["pred_std"].to_numpy()
        for i, v in enumerate(mus, start=1):
            flat[f"pred_mean_h{i}"] = float(v)
        for i, v in enumerate(stds, start=1):
            flat[f"pred_std_h{i}"] = float(v) if not np.isnan(v) else np.nan
        flat_rows.append(flat)
    flat_df = pd.DataFrame(flat_rows)
    flat_df.to_csv(args.out_flat, index=False)
    print(args.out_long)
    print(args.out_flat)


if __name__ == "__main__":
    main()


