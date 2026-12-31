"""
time_analysis.py
----------------
Analyzes hourly, daily, weekday-vs-weekend, and monthly/seasonal patterns
and feature-target correlations in PRECON household data.
"""

from typing import Dict, List
import pandas as pd


def compute_time_patterns(
    df: pd.DataFrame,
    aggregate_col: str,
    target_cols: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Compute hourly, day-of-week, weekday-vs-weekend, monthly, and hour x weekday
    average power (kW) and daily energy (kWh) tables.
    """
    all_cols = [aggregate_col] + target_cols
    dt = df["Date_Time"]

    work = df[all_cols].copy()
    work["hour"] = dt.dt.hour
    work["dow"] = dt.dt.dayofweek  # 0=Mon .. 6=Sun
    work["day_name"] = dt.dt.day_name()
    work["is_weekend"] = work["dow"] >= 5
    work["month"] = dt.dt.to_period("M").astype(str)
    work["date"] = dt.dt.date

    hourly_profile = work.groupby("hour")[all_cols].mean().round(4)
    weekend_comparison = work.groupby("is_weekend")[all_cols].mean().round(4)
    weekend_comparison.index = ["Weekday (Mon-Fri)", "Weekend (Sat-Sun)"]

    monthly_profile = work.groupby("month")[all_cols].mean().round(4)

    # Daily energy (kWh) = sum(kW * 1/60) per date
    daily_energy = (work.groupby("date")[all_cols].sum() * (1.0 / 60.0)).round(3)

    # Hour x Day-of-Week pivot for aggregate consumption
    hour_dow_pivot = (
        work.pivot_table(index="hour", columns="dow", values=aggregate_col, aggfunc="mean")
        .round(4)
    )
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    hour_dow_pivot.columns = [day_labels[i] for i in hour_dow_pivot.columns]

    return {
        "hourly_profile": hourly_profile,
        "weekend_comparison": weekend_comparison,
        "monthly_profile": monthly_profile,
        "daily_energy": daily_energy,
        "hour_dow_pivot": hour_dow_pivot,
    }


def compute_correlation_matrix(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Compute Pearson correlation matrix across aggregate and target columns.
    """
    return df[cols].astype("float64").corr().round(4)
