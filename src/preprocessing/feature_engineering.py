"""
feature_engineering.py
----------------------
Builds causal, leakage-free input features (X) strictly from `Usage_kW`
and `Date_Time`. Designed to be 100% reusable between offline training
and real-time Streamlit inference on user-uploaded aggregate CSVs.
"""

from typing import List, Tuple
import numpy as np
import pandas as pd


# Lag intervals at 5-minute resolution:
# 1 -> 5 min, 2 -> 10 min, 3 -> 15 min, 6 -> 30 min, 12 -> 60 min
DEFAULT_LAGS_5MIN: List[int] = [1, 2, 3, 6, 12]

# Trailing rolling windows at 5-minute resolution (center=False -> causal):
# 3 -> 15 min, 6 -> 30 min, 12 -> 60 min (1 hour)
DEFAULT_ROLL_MEAN_WINDOWS: List[int] = [3, 6, 12]
DEFAULT_ROLL_STATS_WINDOW: int = 12  # 1 hour


def get_feature_names() -> List[str]:
    """Return the exact ordered list of engineered feature column names."""
    return [
        "Usage_kW",
        "lag_1_5m",
        "lag_2_10m",
        "lag_3_15m",
        "lag_6_30m",
        "lag_12_60m",
        "diff_1_5m",
        "diff_2_10m",
        "diff_3_15m",
        "roll_mean_15m",
        "roll_mean_30m",
        "roll_mean_1h",
        "roll_std_1h",
        "roll_min_1h",
        "roll_max_1h",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ]


def build_features(
    df: pd.DataFrame,
    aggregate_col: str = "Usage_kW",
    drop_warmup: bool = True,
) -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    """
    Generate causal time-series and calendar features from Date_Time and Usage_kW.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Date_Time' and `aggregate_col` sorted chronologically.
        Target columns (if present) are NEVER accessed here.
    drop_warmup : bool
        If True, drops the initial 12 rows (60-minute warm-up) where lag_12 is NaN.
        If False (e.g., short inference upload), uses bfill/0 fallback after causal compute.

    Returns
    -------
    X : pd.DataFrame
        Engineered feature matrix (float32) with Date_Time index aligned.
    timestamps : pd.DatetimeIndex
        Corresponding timestamps for the returned rows.
    """
    if "Date_Time" not in df.columns or aggregate_col not in df.columns:
        raise ValueError(f"Input DataFrame must contain 'Date_Time' and '{aggregate_col}'.")

    work = df[["Date_Time", aggregate_col]].copy()
    work["Date_Time"] = pd.to_datetime(work["Date_Time"])
    work = work.sort_values("Date_Time").reset_index(drop=True)

    p = work[aggregate_col].astype("float32")
    dt = work["Date_Time"]

    feat = pd.DataFrame(index=work.index)
    feat["Usage_kW"] = p

    # 1. Causal lag features (5, 10, 15, 30, 60 minutes ago)
    feat["lag_1_5m"] = p.shift(1)
    feat["lag_2_10m"] = p.shift(2)
    feat["lag_3_15m"] = p.shift(3)
    feat["lag_6_30m"] = p.shift(6)
    feat["lag_12_60m"] = p.shift(12)

    # 2. Causal power differences (edge/step-change detection)
    feat["diff_1_5m"] = p - p.shift(1)
    feat["diff_2_10m"] = p - p.shift(2)
    feat["diff_3_15m"] = p - p.shift(3)

    # 3. Causal trailing rolling statistics (center=False guarantees NO future leakage)
    feat["roll_mean_15m"] = p.rolling(window=3, center=False).mean().astype("float32")
    feat["roll_mean_30m"] = p.rolling(window=6, center=False).mean().astype("float32")
    feat["roll_mean_1h"] = p.rolling(window=12, center=False).mean().astype("float32")
    feat["roll_std_1h"] = p.rolling(window=12, center=False).std(ddof=0).astype("float32")
    feat["roll_min_1h"] = p.rolling(window=12, center=False).min().astype("float32")
    feat["roll_max_1h"] = p.rolling(window=12, center=False).max().astype("float32")

    # 4. Calendar & cyclical time features
    hour = dt.dt.hour.astype("float32")
    dow = dt.dt.dayofweek.astype("float32")
    month = dt.dt.month.astype("float32")

    feat["hour"] = hour
    feat["day_of_week"] = dow
    feat["month"] = month
    feat["is_weekend"] = (dow >= 5).astype("float32")

    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype("float32")
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype("float32")
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0).astype("float32")
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0).astype("float32")
    feat["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0).astype("float32")
    feat["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0).astype("float32")

    # Ensure exact column ordering
    feat = feat[get_feature_names()]

    if drop_warmup:
        valid_mask = feat.notna().all(axis=1)
        feat = feat.loc[valid_mask].copy()
        timestamps = pd.DatetimeIndex(dt.loc[valid_mask])
    else:
        feat = feat.bfill().fillna(0.0)
        timestamps = pd.DatetimeIndex(dt)

    feat.index = timestamps
    feat.index.name = "Date_Time"
    return feat, timestamps
