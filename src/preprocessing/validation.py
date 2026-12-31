"""
validation.py
-------------
Verifies modeling datasets: row/timestamp alignment, zero NaNs/Infs,
zero target leakage in X, and strict causality of engineered features.
"""

from typing import Dict, List
import numpy as np
import pandas as pd

from .feature_engineering import build_features


def validate_modeling_datasets(
    splits: Dict[str, pd.DataFrame],
    expected_targets: List[str],
) -> Dict:
    """
    Run integrity assertions on Train/Val/Test X and Y DataFrames.
    """
    results = {}
    for split_name in ["train", "val", "test"]:
        X = splits[f"X_{split_name}"]
        Y = splits[f"Y_{split_name}"]

        # 1. Row & timestamp alignment
        assert len(X) == len(Y), f"{split_name}: X and Y row counts differ!"
        assert X.index.equals(Y.index), f"{split_name}: X and Y timestamps differ!"
        assert X.index.is_monotonic_increasing, f"{split_name}: timestamps not sorted!"

        # 2. No missing or infinite values
        x_na = int(X.isna().sum().sum())
        y_na = int(Y.isna().sum().sum())
        x_inf = int(np.isinf(X.to_numpy()).sum())
        y_inf = int(np.isinf(Y.to_numpy()).sum())
        assert x_na == 0 and y_na == 0, f"{split_name}: NaNs detected!"
        assert x_inf == 0 and y_inf == 0, f"{split_name}: Infs detected!"

        # 3. Target correctness & zero target leakage in X
        assert list(Y.columns) == expected_targets, f"{split_name}: Target columns mismatch!"
        overlap = set(X.columns).intersection(set(expected_targets))
        assert len(overlap) == 0, f"{split_name}: Target leakage in X: {overlap}"

        # 4. Non-negative targets
        neg_y = int((Y.to_numpy() < 0).sum())
        assert neg_y == 0, f"{split_name}: Negative values in Y!"

        results[split_name] = {
            "rows": int(len(X)),
            "x_cols": int(X.shape[1]),
            "y_cols": int(Y.shape[1]),
            "start": str(X.index.min()),
            "end": str(X.index.max()),
            "x_na": x_na,
            "y_na": y_na,
            "x_inf": x_inf,
            "y_inf": y_inf,
            "target_overlap_in_x": list(overlap),
        }

    return results


def check_feature_causality(
    df_resampled: pd.DataFrame,
    aggregate_col: str = "Usage_kW",
    probe_idx: int = 500,
) -> bool:
    """
    Prove that feature engineering has ZERO future-data leakage:
    perturbing all Usage_kW values strictly after `probe_idx` must leave
    every engineered feature at or before `probe_idx` bit-for-bit identical.
    """
    probe_idx = min(probe_idx, max(len(df_resampled) - 2, 15))
    X_orig, _ = build_features(df_resampled.iloc[: probe_idx + 100].copy(), aggregate_col=aggregate_col, drop_warmup=True)

    df_perturbed = df_resampled.iloc[: probe_idx + 100].copy()
    df_perturbed.iloc[probe_idx + 1 :, df_perturbed.columns.get_loc(aggregate_col)] = 999.0
    X_pert, _ = build_features(df_perturbed, aggregate_col=aggregate_col, drop_warmup=True)

    probe_ts = df_resampled["Date_Time"].iloc[probe_idx]
    before_orig = X_orig.loc[X_orig.index <= probe_ts]
    before_pert = X_pert.loc[X_pert.index <= probe_ts]

    is_causal = before_orig.equals(before_pert)
    if not is_causal:
        raise AssertionError("CAUSALITY VIOLATION: Future observations altered past features!")
    return True
