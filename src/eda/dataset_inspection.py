"""
dataset_inspection.py
---------------------
Loads PRECON household CSV files efficiently and verifies structure,
timestamps, column roles (aggregate vs. individual appliances vs. grouped loads),
and secondary household compatibility.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np


# Known PRECON column descriptions based on LUMS PRECON documentation
KNOWN_COLUMN_ROLES: Dict[str, Dict[str, str]] = {
    "Date_Time": {
        "role": "Timestamp",
        "type": "Index / Time",
        "description": "Timestamp of 1-minute smart meter reading (YYYY-MM-DD HH:MM:SS)",
        "include_in_ml": "Derived time features only (never raw string)",
    },
    "Usage_kW": {
        "role": "Aggregate Input (X)",
        "type": "Whole-House Power (kW)",
        "description": "Total whole-house electricity consumption in kilowatts",
        "include_in_ml": "Yes (Primary input + engineered lags/rolling stats)",
    },
    "AC_LR_kW": {
        "role": "Target (Y1)",
        "type": "Individual Appliance (kW)",
        "description": "Air Conditioner in Lounge Room",
        "include_in_ml": "Target only (NEVER in X)",
    },
    "AC_DR_kW": {
        "role": "Target (Y2)",
        "type": "Individual Appliance (kW)",
        "description": "Air Conditioner in Drawing Room",
        "include_in_ml": "Target only (NEVER in X)",
    },
    "AC_BR_kW": {
        "role": "Target (Y3)",
        "type": "Individual Appliance (kW)",
        "description": "Air Conditioner in Bedroom",
        "include_in_ml": "Target only (NEVER in X)",
    },
    "AC_MBR_kW": {
        "role": "Target (House4)",
        "type": "Individual Appliance (kW)",
        "description": "Air Conditioner in Master Bedroom",
        "include_in_ml": "Target only (NEVER in X)",
    },
    "UPS_kW": {
        "role": "Target (Y4)",
        "type": "System / Grouped Backup Load (kW)",
        "description": "Uninterruptible Power Supply (inverter/battery + connected backup circuits)",
        "include_in_ml": "Target only (NEVER in X)",
    },
    "WD_kW": {
        "role": "Target (Y5)",
        "type": "Individual Appliance (kW)",
        "description": "Water Dispenser",
        "include_in_ml": "Target only (NEVER in X)",
    },
    "Refrigerator_kW": {
        "role": "Target (Y6)",
        "type": "Individual Appliance (kW)",
        "description": "Refrigerator",
        "include_in_ml": "Target only (NEVER in X)",
    },
    "Kitchen_kW": {
        "role": "Target (House4/42)",
        "type": "Room / Grouped Load (kW)",
        "description": "Combined Kitchen circuit (multiple appliances; NOT a single appliance)",
        "include_in_ml": "Target only (labeled as Grouped Load)",
    },
}


def load_house_csv(csv_path: Path, float_dtype: str = "float32") -> pd.DataFrame:
    """
    Load a PRECON house CSV efficiently using float32 for numeric power columns
    to minimize memory footprint while preserving kW precision.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    # Peek header to build explicit dtype map
    cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    dtype_map = {col: float_dtype for col in cols if col != "Date_Time"}

    df = pd.read_csv(
        csv_path,
        dtype=dtype_map,
    )
    # Handle both ISO strings and Google Sheets numeric serial dates
    if pd.api.types.is_numeric_dtype(df["Date_Time"]):
        df["Date_Time"] = pd.to_datetime(df["Date_Time"], unit="D", origin="1899-12-30", errors="coerce")
    else:
        num_ts = pd.to_numeric(df["Date_Time"], errors="coerce")
        if num_ts.notna().mean() > 0.9:
            df["Date_Time"] = pd.to_datetime(num_ts, unit="D", origin="1899-12-30", errors="coerce")
        else:
            df["Date_Time"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    df = df.dropna(subset=["Date_Time"]).sort_values("Date_Time").reset_index(drop=True)
    return df


def inspect_dataset_structure(
    df: pd.DataFrame,
    csv_path: Path,
    expected_targets: Optional[List[str]] = None,
) -> Dict:
    """
    Verify row/column counts, data types, file size, timestamp continuity,
    sampling interval, and column roles.
    """
    csv_path = Path(csv_path)
    file_size_mb = round(csv_path.stat().st_size / (1024 * 1024), 2)

    ts = df["Date_Time"]
    diffs = ts.diff().dropna()
    mode_interval = diffs.mode().iloc[0] if not diffs.empty else None
    non_1min_gaps = int((diffs != pd.Timedelta(minutes=1)).sum())

    expected_range = pd.date_range(start=ts.min(), end=ts.max(), freq="1min")
    missing_timestamps = int(len(expected_range) - ts.nunique())

    targets_present = []
    targets_missing = []
    if expected_targets:
        for t in expected_targets:
            if t in df.columns:
                targets_present.append(t)
            else:
                targets_missing.append(t)

    column_table = []
    for col in df.columns:
        info = KNOWN_COLUMN_ROLES.get(
            col,
            {
                "role": "Unknown",
                "type": "Unknown",
                "description": "Unmapped column",
                "include_in_ml": "Review required",
            },
        )
        column_table.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "role": info["role"],
                "measurement_type": info["type"],
                "description": info["description"],
                "ml_usage": info["include_in_ml"],
            }
        )

    return {
        "file_name": csv_path.name,
        "file_size_mb": file_size_mb,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "memory_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
        "first_timestamp": str(ts.min()),
        "last_timestamp": str(ts.max()),
        "duration_days": round((ts.max() - ts.min()).total_seconds() / 86400.0, 2),
        "sampling_interval_mode": str(mode_interval),
        "non_1min_intervals": non_1min_gaps,
        "missing_timestamps_vs_continuous": missing_timestamps,
        "is_continuous_1min": non_1min_gaps == 0 and missing_timestamps == 0,
        "targets_present": targets_present,
        "targets_missing": targets_missing,
        "column_table": pd.DataFrame(column_table),
    }


def inspect_secondary_households(
    base_dir: Path,
    house_files: List[str],
    primary_targets: List[str],
) -> pd.DataFrame:
    """
    Inspect secondary houses (e.g., House4.csv, House42.csv) for cross-household
    NILM compatibility without combining them with House31.
    """
    rows = []
    for fname in house_files:
        fpath = Path(base_dir) / fname
        df = load_house_csv(fpath)
        struct = inspect_dataset_structure(df, fpath)
        sub_cols = [c for c in df.columns if c not in ("Date_Time", "Usage_kW")]
        shared = [c for c in sub_cols if c in primary_targets]
        na_total = int(df.isna().sum().sum())
        zero_usage = int((df["Usage_kW"] == 0).sum())

        rows.append(
            {
                "house_file": fname,
                "rows": struct["rows"],
                "start_date": struct["first_timestamp"],
                "end_date": struct["last_timestamp"],
                "is_continuous_1min": struct["is_continuous_1min"],
                "total_missing_values": na_total,
                "zero_usage_count": zero_usage,
                "submeter_columns": ", ".join(sub_cols),
                "shared_with_house31": ", ".join(shared) if shared else "None",
                "num_shared_with_house31": len(shared),
            }
        )
    return pd.DataFrame(rows)
