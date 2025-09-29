GNSS Satellite Error Forecasting Pipeline

Overview
This repository provides a complete, reproducible pipeline to forecast GNSS satellite errors at 15-minute resolution using the three provided CSV datasets at /mnt/data: DATA_GEO_Train.csv, DATA_MEO_Train.csv, and DATA_MEO_Train2.csv.

Key features
- Data inspection and harmonization across CSVs
- Resampling to a strict 15-minute UTC grid and missing-data handling
- Per-satellite normalization and scaler persistence
- Baselines: persistence (last value) and (placeholder) ARIMA/ETS
- Neural models: LSTM multi-step and Transformer (placeholders to be completed)
- Evaluation with MAE/RMSE/NLL per horizon and residual diagnostics
- Inference for an unseen 8th day producing long and flat CSVs

Assumptions
- Timezone: UTC unless a file indicates otherwise
- Target: By default, uses the column named satclockerror (m) as scalar target. If unavailable, uses x_error (m) as fallback. Columns are harmonized to: timestamp, satellite_id, target.
- If a CSV lacks satellite_id, a synthetic ID is derived from the file stem (e.g., GEO, MEO, MEO2).

Quick start
1) Install dependencies
```bash
pip install -r requirements.txt
```

2) Inspect datasets and generate diagnostics
```bash
python -m src.data --inspect --paths /mnt/data/DATA_GEO_Train.csv /mnt/data/DATA_MEO_Train.csv /mnt/data/DATA_MEO_Train2.csv --out logs/inspection.json
```

3) Build processed 15-minute datasets and save scalers
```bash
python -m src.data --process --paths /mnt/data/DATA_GEO_Train.csv /mnt/data/DATA_MEO_Train.csv /mnt/data/DATA_MEO_Train2.csv --processed_dir data/processed --save_scalers models/scalers
```

4) Run persistence baseline on last available day
```bash
python -m src.persistence --processed_dir data/processed --report reports/metrics.csv
```

Paths
- Raw: /mnt/data/*.csv (external mount)
- Processed: data/processed/*.parquet
- Checkpoints: models/checkpoints/
- Scalers: models/scalers/
- Logs: logs/

Reproducibility
- Set seeds via CLI flags where applicable.
- All outputs are timestamped and written under logs/ and reports/.

Notes
- If timestamps are ambiguous, UTC is assumed and documented here.
- If orbit metadata is missing, minimal features are used (satellite_id embedding and time features) for neural models.

Run examples
```bash
# 0) Install
pip install -r requirements.txt

# 1) Inspect raw CSVs
python -m src.data --inspect --paths /Users/raghavdubey/Desktop/GNSS/DATA_GEO_Train.csv /Users/raghavdubey/Desktop/GNSS/DATA_MEO_Train.csv /Users/raghavdubey/Desktop/GNSS/DATA_MEO_Train2.csv --out logs/inspection.json

# 2) Process to 15-min grid and save scalers
python -m src.data --process --paths /Users/raghavdubey/Desktop/GNSS/DATA_GEO_Train.csv /Users/raghavdubey/Desktop/GNSS/DATA_MEO_Train.csv /Users/raghavdubey/Desktop/GNSS/DATA_MEO_Train2.csv --processed_dir data/processed --save_scalers models/scalers

# 3) Persistence baseline
python -m src.persistence --processed_path data/processed/train_15min.parquet --report reports/metrics.csv

# 4) Train LSTM
python -m src.train --processed_path data/processed/train_15min.parquet --model lstm --epochs 5 --device cpu --checkpoint models/checkpoints/lstm_best.pt

# 5) Evaluate + diagnostics
python -m src.eval --processed_path data/processed/train_15min.parquet --checkpoint models/checkpoints/lstm_best.pt --model lstm --out_dir reports
python -m src.make_report --images_dir reports --out_pdf reports/residual_diagnostics.pdf

# 6) Inference (day 8)
python -m src.inference --processed_path data/processed/train_15min.parquet --checkpoint models/checkpoints/lstm_best.pt --model lstm --out_long predictions/day8_predictions_long.csv --out_flat predictions/day8_predictions_flat.csv

# 7) ARIMA baseline
python -m src.arima_baselines --processed_path data/processed/train_15min.parquet --method arima --report reports/metrics_arima.csv
```

Outputs
- predictions/day8_predictions_long.csv and predictions/day8_predictions_flat.csv
- reports/metrics.csv, reports/residual_stats.csv, and reports/residual_diagnostics.pdf
- models/checkpoints/lstm_best.pt
- notebooks/00_data_eda.ipynb

Notes
- Timestamps treated as UTC; target defaults to `satclockerror (m)`.
- If satellite_id is missing, a file-based ID is used.

Current headline metrics (last-day holdout)
- Persistence: MAE 15m≈0.0305, 1h≈0.0316 (24h insufficient coverage)
- ARIMA(1,0,0): MAE 15m≈0.0174, 1h≈0.0173, 2h≈0.0187
- LSTM (Gaussian head): MAE 15m≈1.80, 1h≈1.84, 2h≈1.86, 24h≈1.91
- Transformer (Gaussian head): MAE 15m≈1.51, 1h≈1.79, 2h≈1.83, 24h≈1.78

Ensembling
- We provide a horizon-wise ensemble that combines LSTM and Transformer using precision (predicted variance) or inverse-MAE weights:
```bash
python -m src.ensemble \
  --lstm_long predictions/day8_predictions_long.csv \
  --trans_long predictions/day8_predictions_long_transformer.csv \
  --metrics reports/metrics.csv \
  --out_long predictions/day8_predictions_long_ensemble.csv \
  --out_flat predictions/day8_predictions_flat_ensemble.csv
```

Tuning (quick sweep)
```bash
python -m src.tune --processed_path data/processed/train_15min.parquet --model lstm --device cpu --out experiments/tuning_results_lstm.json
python -m src.tune --processed_path data/processed/train_15min.parquet --model transformer --device cpu --out experiments/tuning_results_transformer.json
```


