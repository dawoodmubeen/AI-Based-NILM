"""
resampling.py
-------------
Resamples 1-minute power readings (kW) to 5-minute mean intervals
and verifies energy preservation (kWh) before and after resampling.
"""

from typing import Dict, List
import pandas as pd


def resample_power_data(
    df: pd.DataFrame,
    freq: str = "5min",
) -> pd.DataFrame:
    """
    Resample power readings (kW) using mean aggregation over fixed intervals.
    Mean aggregation is physically exact for average power over a window,
    preserving total energy when multiplied by the new interval duration.
    """
    df_resampled = (
        df.set_index("Date_Time")
        .resample(freq, label="left", closed="left")
        .mean()
        .dropna()
        .reset_index()
    )
    return df_resampled


def verify_energy_preservation(
    df_1min: pd.DataFrame,
    df_resampled: pd.DataFrame,
    cols: List[str],
    resampled_minutes: int = 5,
) -> pd.DataFrame:
    """
    Compare total Energy (kWh) before and after resampling:
        E_1min = Sum(P_1min * 1/60)
        E_res  = Sum(P_res  * resampled_minutes/60)
    """
    dt_1min = 1.0 / 60.0
    dt_res = resampled_minutes / 60.0

    rows = []
    for col in cols:
        e_before = float((df_1min[col].astype("float64") * dt_1min).sum())
        e_after = float((df_resampled[col].astype("float64") * dt_res).sum())
        diff_kwh = e_after - e_before
        pct_diff = (diff_kwh / e_before * 100.0) if e_before > 0 else 0.0
        rows.append(
            {
                "column": col,
                "energy_1min_kWh": round(e_before, 4),
                f"energy_{resampled_minutes}min_kWh": round(e_after, 4),
                "abs_diff_kWh": round(diff_kwh, 4),
                "pct_diff": round(pct_diff, 6),
            }
        )
    return pd.DataFrame(rows)
