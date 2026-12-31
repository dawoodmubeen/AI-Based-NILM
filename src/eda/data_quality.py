"""
data_quality.py
---------------
Performs comprehensive data quality checks on PRECON household data:
missing values, duplicate rows/timestamps, invalid readings (negative/inf/zero),
and aggregate vs. sum-of-monitored-loads consistency.
"""

from typing import Dict, List
import numpy as np
import pandas as pd


def analyze_data_quality(df: pd.DataFrame) -> Dict:
    """
    Check missing values, duplicates, negative/infinite readings, and zeros.
    """
    n_rows = len(df)
    numeric_cols = [c for c in df.columns if c != "Date_Time"]

    # 1. Missing values per column
    missing_rows = []
    for col in df.columns:
        miss_cnt = int(df[col].isna().sum())
        missing_rows.append(
            {
                "column": col,
                "missing_count": miss_cnt,
                "missing_pct": round(100.0 * miss_cnt / n_rows, 4),
            }
        )

    # 2. Duplicates
    dup_rows = int(df.duplicated().sum())
    dup_ts = int(df["Date_Time"].duplicated().sum())
    dup_ts_diff_vals = 0
    if dup_ts > 0:
        dup_ts_diff_vals = int(dup_ts - dup_rows)

    # 3. Invalid / extreme / zero readings
    validity_rows = []
    for col in numeric_cols:
        s = df[col]
        neg_cnt = int((s < 0).sum())
        inf_cnt = int(np.isinf(s).sum())
        zero_cnt = int((s == 0).sum())
        p999 = float(s.quantile(0.999))
        max_val = float(s.max())
        validity_rows.append(
            {
                "column": col,
                "negative_count": neg_cnt,
                "infinite_count": inf_cnt,
                "zero_count": zero_cnt,
                "zero_pct": round(100.0 * zero_cnt / n_rows, 2),
                "p99_9_kW": round(p999, 4),
                "max_kW": round(max_val, 4),
            }
        )

    return {
        "total_rows": n_rows,
        "missing_summary": pd.DataFrame(missing_rows),
        "duplicate_rows": dup_rows,
        "duplicate_timestamps": dup_ts,
        "duplicate_timestamps_different_readings": dup_ts_diff_vals,
        "invalid_timestamps": int(df["Date_Time"].isna().sum()),
        "validity_summary": pd.DataFrame(validity_rows),
    }


def analyze_aggregate_consistency(
    df: pd.DataFrame,
    aggregate_col: str,
    target_cols: List[str],
    tolerance_kw: float = 1e-3,
) -> Dict:
    """
    Compare whole-house aggregate power (Usage_kW) against the sum of
    monitored sub-meter loads. Computes explained vs. unmonitored energy
    and flags rows where sum(targets) > Usage_kW + tolerance.
    """
    sub_sum = df[target_cols].sum(axis=1)
    agg = df[aggregate_col]
    diff = agg - sub_sum  # Unmonitored / residual load (lighting, fans, etc.)

    # Energy in kWh for 1-minute intervals: Power_kW * (1/60)
    dt_hours = 1.0 / 60.0
    total_agg_kwh = float((agg * dt_hours).sum())
    total_sub_kwh = float((sub_sum * dt_hours).sum())
    unmonitored_kwh = float((diff * dt_hours).sum())

    explained_pct = (total_sub_kwh / total_agg_kwh * 100.0) if total_agg_kwh > 0 else 0.0
    unmonitored_pct = 100.0 - explained_pct

    exceed_mask = sub_sum > (agg + tolerance_kw)
    exceed_count = int(exceed_mask.sum())
    exceed_pct = round(100.0 * exceed_count / len(df), 4)
    max_excess_kw = float((sub_sum - agg).max()) if exceed_count > 0 else 0.0

    # Check if exceedance happens at specific hours
    exceed_hours = (
        df.loc[exceed_mask, "Date_Time"].dt.hour.value_counts().head(5).to_dict()
        if exceed_count > 0
        else {}
    )

    return {
        "total_aggregate_kwh": round(total_agg_kwh, 2),
        "total_monitored_kwh": round(total_sub_kwh, 2),
        "unmonitored_residual_kwh": round(unmonitored_kwh, 2),
        "explained_pct": round(explained_pct, 2),
        "unmonitored_pct": round(unmonitored_pct, 2),
        "rows_subsum_gt_aggregate": exceed_count,
        "pct_subsum_gt_aggregate": exceed_pct,
        "max_excess_kw": round(max_excess_kw, 4),
        "top_exceedance_hours": exceed_hours,
        "mean_residual_kw": round(float(diff.mean()), 4),
        "median_residual_kw": round(float(diff.median()), 4),
    }
