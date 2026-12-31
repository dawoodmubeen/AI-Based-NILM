"""
statistical_analysis.py
-----------------------
Computes descriptive statistics, power vs. energy (kWh) metrics,
active-state behavior, and 1-min vs. 5-min vs. 15-min resampling comparisons.
"""

from typing import Dict, List
import numpy as np
import pandas as pd


def compute_descriptive_statistics(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Calculate comprehensive descriptive statistics (mean, median, std, min, max,
    and quantiles p25, p50, p75, p90, p95, p99) in kW.
    """
    rows = []
    for col in cols:
        s = df[col].astype("float64")
        rows.append(
            {
                "column": col,
                "mean_kW": round(float(s.mean()), 4),
                "median_kW": round(float(s.median()), 4),
                "std_kW": round(float(s.std()), 4),
                "min_kW": round(float(s.min()), 4),
                "p25_kW": round(float(s.quantile(0.25)), 4),
                "p50_kW": round(float(s.quantile(0.50)), 4),
                "p75_kW": round(float(s.quantile(0.75)), 4),
                "p90_kW": round(float(s.quantile(0.90)), 4),
                "p95_kW": round(float(s.quantile(0.95)), 4),
                "p99_kW": round(float(s.quantile(0.99)), 4),
                "max_kW": round(float(s.max()), 4),
            }
        )
    return pd.DataFrame(rows)


def compute_energy_and_activity_metrics(
    df: pd.DataFrame,
    aggregate_col: str,
    target_cols: List[str],
    interval_minutes: int = 1,
    active_threshold_kw: float = 0.01,
) -> pd.DataFrame:
    """
    Distinguish Power (kW) from Energy (kWh) using:
        Energy_kWh = Sum(Power_kW * (interval_minutes / 60))
    Computes total kWh, average daily kWh, active percentage, active mean/max,
    and share of total monitored energy.
    """
    dt_hours = interval_minutes / 60.0
    n_days = max((df["Date_Time"].max() - df["Date_Time"].min()).total_seconds() / 86400.0, 1.0)

    total_monitored_kwh = sum(float((df[c] * dt_hours).sum()) for c in target_cols)
    total_agg_kwh = float((df[aggregate_col] * dt_hours).sum())

    rows = []
    for col in [aggregate_col] + target_cols:
        s = df[col].astype("float64")
        total_kwh = float((s * dt_hours).sum())
        avg_daily_kwh = total_kwh / n_days
        avg_hourly_kwh = total_kwh / (n_days * 24.0)

        active_mask = s > active_threshold_kw
        active_pct = float(active_mask.mean() * 100.0)
        active_mean_kw = float(s[active_mask].mean()) if active_mask.any() else 0.0
        active_max_kw = float(s[active_mask].max()) if active_mask.any() else 0.0

        share_monitored_pct = (
            (total_kwh / total_monitored_kwh * 100.0)
            if col in target_cols and total_monitored_kwh > 0
            else np.nan
        )
        share_aggregate_pct = (total_kwh / total_agg_kwh * 100.0) if total_agg_kwh > 0 else 0.0

        rows.append(
            {
                "load": col,
                "total_energy_kWh": round(total_kwh, 2),
                "avg_daily_kWh": round(avg_daily_kwh, 3),
                "avg_hourly_kWh": round(avg_hourly_kwh, 4),
                "active_pct": round(active_pct, 2),
                "mean_while_active_kW": round(active_mean_kw, 4),
                "max_while_active_kW": round(active_max_kw, 4),
                "share_of_monitored_energy_pct": (
                    round(share_monitored_pct, 2) if not np.isnan(share_monitored_pct) else np.nan
                ),
                "share_of_aggregate_energy_pct": round(share_aggregate_pct, 2),
            }
        )
    return pd.DataFrame(rows)


def compare_resampling_resolutions(
    df: pd.DataFrame,
    aggregate_col: str,
    target_cols: List[str],
    active_threshold_kw: float = 0.01,
) -> pd.DataFrame:
    """
    Compare 1-min (raw), 5-min mean, and 15-min mean resampling on:
    record count, appliance activity %, mean power, peak power, and daily energy.
    """
    df_idx = df.set_index("Date_Time")
    resolutions = [
        ("1min", 1, df_idx),
        ("5min", 5, df_idx.resample("5min").mean()),
        ("15min", 15, df_idx.resample("15min").mean()),
    ]

    records = []
    for label, mins, rdf in resolutions:
        dt_hours = mins / 60.0
        n_days = max((rdf.index.max() - rdf.index.min()).total_seconds() / 86400.0, 1.0)
        for col in [aggregate_col] + target_cols:
            s = rdf[col].astype("float64")
            total_kwh = float((s * dt_hours).sum())
            records.append(
                {
                    "resolution": label,
                    "num_records": int(len(rdf)),
                    "load": col,
                    "active_pct": round(float((s > active_threshold_kw).mean() * 100.0), 2),
                    "mean_kW": round(float(s.mean()), 4),
                    "peak_kW": round(float(s.max()), 4),
                    "avg_daily_kWh": round(total_kwh / n_days, 3),
                }
            )
    return pd.DataFrame(records)
