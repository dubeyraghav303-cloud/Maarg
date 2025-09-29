import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .models import LSTMDirect, TransformerDirect, gaussian_nll


HORIZON = 96


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class SequenceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, lookback: int = 96, horizon: int = 96):
        self.lookback = lookback
        self.horizon = horizon
        # pivot per satellite then stack; features: target only for now
        self.series = []
        for _, g in df.groupby("satellite_id"):
            vals = g.sort_values("timestamp")["target"].to_numpy(dtype=np.float32)
            self.series.append(vals)
        self.index = []
        for sidx, arr in enumerate(self.series):
            n = len(arr)
            for t in range(lookback, n - horizon):
                xwin = arr[t - lookback : t]
                ywin = arr[t : t + horizon]
                if np.isnan(xwin).any() or np.isnan(ywin).any():
                    continue
                self.index.append((sidx, t))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i: int):
        sidx, t = self.index[i]
        arr = self.series[sidx]
        x = arr[t - self.lookback : t]
        y = arr[t : t + self.horizon]
        x = x[:, None]  # [T, F=1]
        return torch.from_numpy(x), torch.from_numpy(y)


def make_splits(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["date"] = df["timestamp"].dt.floor("D")
    # train: up to day-2; val: day-1 (rolling-origin simple split)
    last = df["date"].max()
    val_date = last
    train = df[df["date"] < val_date].drop(columns=["date"]) 
    val = df[df["date"] == val_date].drop(columns=["date"]) 
    return train, val


def build_model(name: str, input_size: int, hidden: int, layers: int, dropout: float, horizon: int):
    if name.lower() == "lstm":
        return LSTMDirect(input_size=input_size, hidden_size=hidden, num_layers=layers, dropout=dropout, horizon=horizon)
    elif name.lower() == "transformer":
        return TransformerDirect(input_size=input_size, d_model=hidden, nhead=8, num_layers=layers, dim_feedforward=hidden * 2, dropout=dropout, horizon=horizon)
    else:
        raise ValueError("Unknown model: " + name)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        mu, logvar = model(xb)
        loss = gaussian_nll(yb, mu, logvar).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * xb.size(0)
    return total / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total = 0.0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        mu, logvar = model(xb)
        loss = gaussian_nll(yb, mu, logvar).mean()
        total += loss.item() * xb.size(0)
    return total / len(loader.dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_path", type=str, default="data/processed/train_15min.parquet")
    ap.add_argument("--model", type=str, default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--lookback", type=int, default=96)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--checkpoint", type=str, default="models/checkpoints/best.pt")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    df = pd.read_parquet(args.processed_path)
    train_df, val_df = make_splits(df)

    train_ds = SequenceDataset(train_df, lookback=args.lookback, horizon=args.horizon)
    val_ds = SequenceDataset(val_df, lookback=args.lookback, horizon=args.horizon)

    if len(train_ds) == 0:
        print(json.dumps({"error": "dataset_too_small", "tip": "Reduce lookback/horizon or ensure more data."}))
        return

    if len(val_ds) == 0:
        # Fallback: validate on train to keep smoke test running
        val_ds = train_ds

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = build_model(args.model, input_size=1, hidden=args.hidden, layers=args.layers, dropout=args.dropout, horizon=args.horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")
    os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
    for epoch in range(args.epochs):
        tr = train_epoch(model, train_loader, opt, device)
        va = eval_epoch(model, val_loader, device)
        print(json.dumps({"epoch": epoch + 1, "train_loss": tr, "val_loss": va}))
        if va < best_val:
            best_val = va
            torch.save({"model": model.state_dict(), "config": vars(args)}, args.checkpoint)
        if args.dry_run:
            break


if __name__ == "__main__":
    main()


