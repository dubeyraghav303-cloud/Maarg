import argparse
import json
import itertools
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.train import SequenceDataset, build_model, set_seed, make_splits, gaussian_nll


def run_cfg(df, model_name, cfg, device):
    train_df, val_df = make_splits(df)
    train_ds = SequenceDataset(train_df, lookback=cfg['lookback'], horizon=cfg['horizon'])
    val_ds = SequenceDataset(val_df, lookback=cfg['lookback'], horizon=cfg['horizon'])
    if len(train_ds) == 0 or len(val_ds) == 0:
        return np.inf
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False)
    model = build_model(model_name, input_size=1, hidden=cfg['hidden'], layers=cfg['layers'], dropout=cfg['dropout'], horizon=cfg['horizon']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    # one short epoch
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        mu, logvar = model(xb)
        loss = gaussian_nll(yb, mu, logvar).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        break
    # val
    model.eval()
    total = 0.0; count = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            mu, logvar = model(xb)
            loss = gaussian_nll(yb, mu, logvar).mean()
            total += loss.item() * xb.size(0)
            count += xb.size(0)
    return total / max(count, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--processed_path', type=str, default='data/processed/train_15min.parquet')
    ap.add_argument('--model', type=str, default='lstm', choices=['lstm','transformer'])
    ap.add_argument('--device', type=str, default='cpu')
    ap.add_argument('--out', type=str, default='experiments/tuning_results.json')
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = pd.read_parquet(args.processed_path)
    set_seed(42)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')

    grid = {
        'hidden': [64, 128],
        'layers': [1, 2],
        'dropout': [0.0, 0.1],
        'lr': [1e-3, 5e-4],
        'batch_size': [64],
        'lookback': [64, 96],
        'horizon': [32, 64, 96],
    }

    keys = list(grid.keys())
    best = {'val_loss': np.inf, 'config': None}
    results = []
    for values in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(zip(keys, values))
        val = run_cfg(df, args.model, cfg, device)
        results.append({'config': cfg, 'val_loss': float(val)})
        if np.isfinite(val) and val < best['val_loss']:
            best = {'val_loss': float(val), 'config': cfg}
    if not np.isfinite(best['val_loss']):
        # fallback to a known working config
        best = {'val_loss': float('inf'), 'config': {'hidden':128,'layers':2,'dropout':0.1,'lr':1e-3,'batch_size':64,'lookback':96,'horizon':96}}
    with open(args.out, 'w') as f:
        json.dump({'best': best, 'results': results, 'model': args.model}, f, indent=2)
    print(json.dumps(best))


if __name__ == '__main__':
    main()
