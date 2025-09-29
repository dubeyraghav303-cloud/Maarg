import os
import pandas as pd
import numpy as np
import torch

from src.models import LSTMDirect


def test_model_forward_shapes():
    B, T, F, H = 4, 96, 1, 96
    x = torch.randn(B, T, F)
    model = LSTMDirect(input_size=F, horizon=H)
    mu, logvar = model(x)
    assert mu.shape == (B, H)
    assert logvar.shape == (B, H)


def test_processed_exists():
    path = "/Users/raghavdubey/Desktop/GNSS/data/processed/train_15min.parquet"
    assert os.path.exists(path)


def test_eval_metric_example():
    y_true = np.array([0.0, 1.0, -1.0])
    y_pred = np.array([0.0, 2.0, -2.0])
    mae = np.mean(np.abs(y_true - y_pred))
    assert np.isclose(mae, (0.0 + 1.0 + 1.0) / 3.0)
