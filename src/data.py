import argparse
import json
import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import Timestamp

logger = logging.getLogger(__name__)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


TARGET_CANDIDATES = ["satclockerror (m)", "satclockerror", "x_error (m)", "error", "target"]
TIME_CANDIDATES = ["utc_time", "timestamp", "time", "datetime"]
SAT_ID_CANDIDATES = ["satellite_id", "sat_id", "prn", "sv"]


def detect_encoding(path: str) -> str:
    # Simple heuristic: try utf-8, then latin-1
    for enc in ["utf-8", "utf-8-sig", "latin-1"]:
        try:
            with open(path, "r", encoding=enc) as f:
                f.readline()
            return enc
        except Exception:
            continue
    return "utf-8"


def read_csv_with_diagnostics(path: str) -> Tuple[pd.DataFrame, Dict]:
    enc = detect_encoding(path)
    df = pd.read_csv(path, encoding=enc)
    info = {
        "path": path,
        "encoding": enc,
        "n_rows": len(df),
        "columns": list(df.columns),
        "head": df.head(3).to_dict(orient="records"),
    }
    return df, info


def harmonize_columns(df: pd.DataFrame, fallback_satellite_id: str) -> pd.DataFrame:
    cols = {c: c.strip() for c in df.columns}
    df = df.rename(columns=cols)

    # unify time column
    time_col = next((c for c in TIME_CANDIDATES if c in df.columns), None)
    if time_col is None:
        raise ValueError("No timestamp column found. Expected one of: " + ", ".join(TIME_CANDIDATES))
    df = df.rename(columns={time_col: "timestamp"})

    # unify target
    target_col = next((c for c in TARGET_CANDIDATES if c in df.columns), None)
    if target_col is None:
        raise ValueError("No target column found. Expected one of: " + ", ".join(TARGET_CANDIDATES))
    df = df.rename(columns={target_col: "target"})

    # satellite id
    sat_col = next((c for c in SAT_ID_CANDIDATES if c in df.columns), None)
    if sat_col is None:
        df["satellite_id"] = fallback_satellite_id
    else:
        df = df.rename(columns={sat_col: "satellite_id"})

    # parse timestamp (assume UTC)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce", infer_datetime_format=True)
    df = df.dropna(subset=["timestamp"])  # drop unparsable
    df = df.sort_values("timestamp")

    # ensure numeric target
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    return df[["timestamp", "satellite_id", "target"]]


def resample_15min(df: pd.DataFrame) -> pd.DataFrame:
    # Expect per-satellite resampling
    out = []
    for sat_id, g in df.groupby("satellite_id", sort=False):
        g = g.set_index("timestamp").sort_index()
        # resample only numeric target
        full = g[["target"]].resample("15min").mean()
        # interpolate small gaps linearly, keep big gaps as NaN
        full["target"] = full["target"].interpolate(method="time", limit=8, limit_direction="both")
        full["satellite_id"] = sat_id
        full = full.reset_index()
        out.append(full)
    return pd.concat(out, ignore_index=True)


def save_parquet(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path, index=False)


def inspect(paths: List[str], out_path: Optional[str] = None) -> Dict:
    diagnostics = {"files": []}
    for p in paths:
        df, info = read_csv_with_diagnostics(p)
        info["timestamp_range"] = None
        try:
            tcol = next((c for c in TIME_CANDIDATES if c in df.columns), None)
            if tcol is not None:
                ts = pd.to_datetime(df[tcol], utc=True, errors="coerce")
                ts = ts.dropna()
                if len(ts) > 0:
                    info["timestamp_range"] = {
                        "min": ts.min().isoformat(),
                        "max": ts.max().isoformat(),
                    }
        except Exception as e:
            info["timestamp_parse_error"] = str(e)
        diagnostics["files"].append(info)

    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(diagnostics, f, indent=2)
    return diagnostics


def process(paths: List[str], processed_dir: str, scalers_dir: Optional[str] = None) -> str:
    frames = []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        df, _ = read_csv_with_diagnostics(p)
        df = harmonize_columns(df, fallback_satellite_id=name)
        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    df_all = resample_15min(df_all)

    # Save per-satellite standardization parameters over training period (all provided rows)
    stats = {}
    for sat_id, g in df_all.groupby("satellite_id"):
        mean = float(np.nanmean(g["target"]))
        std = float(np.nanstd(g["target"]))
        if std <= 1e-8:
            std = 1.0
        stats[sat_id] = {"mean": mean, "std": std}

    if scalers_dir:
        os.makedirs(scalers_dir, exist_ok=True)
        with open(os.path.join(scalers_dir, "scalers.json"), "w") as f:
            json.dump(stats, f, indent=2)

    out_path = os.path.join(processed_dir, "train_15min.parquet")
    save_parquet(df_all, out_path)
    return out_path


def cli():
    setup_logging()
    parser = argparse.ArgumentParser(description="GNSS data utilities")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--process", action="store_true")
    parser.add_argument("--paths", nargs="*", default=[])
    parser.add_argument("--out", type=str, default="logs/inspection.json")
    parser.add_argument("--processed_dir", type=str, default="data/processed")
    parser.add_argument("--save_scalers", type=str, default="models/scalers")
    args = parser.parse_args()

    if args.inspect:
        diags = inspect(args.paths, args.out)
        print(json.dumps(diags, indent=2))

    if args.process:
        path = process(args.paths, args.processed_dir, args.save_scalers)
        print(path)


if __name__ == "__main__":
    cli()


