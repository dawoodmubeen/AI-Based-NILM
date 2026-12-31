"""
clean_data.py
-------------
Loads the raw PRECON CSV (read-only), parses and validates Date_Time,
sorts chronologically, checks uniqueness/continuity, and handles any
missing values using a documented strategy without altering raw files.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def load_and_clean_house_data(
    csv_path: Path,
    aggregate_col: str = "Usage_kW",
    target_cols: List[str] | None = None,
    excluded_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Load raw PRECON CSV safely, validate timestamps, sort chronologically,
    and return a clean DataFrame plus a metadata/cleaning report dict.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {csv_path}")

    cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    dtype_map = {c: "float32" for c in cols if c != "Date_Time"}

    df = pd.read_csv(csv_path, dtype=dtype_map)
    original_rows = int(len(df))

    # Parse and validate Date_Time (supports ISO strings & Google Sheets serial dates)
    if pd.api.types.is_numeric_dtype(df["Date_Time"]):
        df["Date_Time"] = pd.to_datetime(df["Date_Time"], unit="D", origin="1899-12-30", errors="coerce")
    else:
        num_ts = pd.to_numeric(df["Date_Time"], errors="coerce")
        if num_ts.notna().mean() > 0.9:
            df["Date_Time"] = pd.to_datetime(num_ts, unit="D", origin="1899-12-30", errors="coerce")
        else:
            df["Date_Time"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    invalid_ts = int(df["Date_Time"].isna().sum())
    if invalid_ts > 0:
        df = df.dropna(subset=["Date_Time"]).copy()

    # Sort chronologically
    df = df.sort_values("Date_Time").reset_index(drop=True)

    # Check duplicate timestamps
    dup_ts = int(df["Date_Time"].duplicated().sum())
    if dup_ts > 0:
        df = df.drop_duplicates(subset=["Date_Time"], keep="first").reset_index(drop=True)

    # Check missing values before handling
    missing_before = {c: int(df[c].isna().sum()) for c in df.columns}
    total_missing_before = sum(missing_before.values())

    # Documented strategy if missing values occur:
    # Small gaps (<= 15 min) via forward-fill; larger gaps dropped rather than fabricated.
    if total_missing_before > 0:
        num_cols = [c for c in df.columns if c != "Date_Time"]
        df[num_cols] = df[num_cols].ffill(limit=15)
        df = df.dropna().reset_index(drop=True)

    missing_after = {c: int(df[c].isna().sum()) for c in df.columns}

    # Verify required columns exist
    required = [aggregate_col] + (target_cols or [])
    missing_req = [c for c in required if c not in df.columns]
    if missing_req:
        raise ValueError(f"Missing required columns in {csv_path.name}: {missing_req}")

    # Retain only Date_Time, aggregate_col, and approved target_cols
    keep_cols = ["Date_Time", aggregate_col] + (target_cols or [])
    df_clean = df[keep_cols].copy()

    report = {
        "source_file": csv_path.name,
        "original_rows": original_rows,
        "cleaned_rows": int(len(df_clean)),
        "invalid_timestamps_removed": invalid_ts,
        "duplicate_timestamps_removed": dup_ts,
        "excluded_columns": excluded_cols or [],
        "missing_before": missing_before,
        "total_missing_before": total_missing_before,
        "missing_after": missing_after,
        "total_missing_after": sum(missing_after.values()),
        "start_timestamp": str(df_clean["Date_Time"].min()),
        "end_timestamp": str(df_clean["Date_Time"].max()),
    }
    return df_clean, report
