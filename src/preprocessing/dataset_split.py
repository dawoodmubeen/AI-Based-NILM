"""
dataset_split.py
----------------
Performs strict chronological train/validation/test splitting (8m / 2m / 2m)
and fits StandardScaler & MinMaxScaler exclusively on training data.
"""

from pathlib import Path
from typing import Dict, Tuple
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def chronological_split(
    X: pd.DataFrame,
    Y: pd.DataFrame,
    val_start: str = "2019-02-01 00:00:00",
    test_start: str = "2019-04-01 00:00:00",
) -> Dict[str, pd.DataFrame]:
    """
    Split X and Y chronologically without shuffling:
      - Train: < val_start  (8 months: Jun 2018 - Jan 2019)
      - Val:   [val_start, test_start) (2 months: Feb 2019 - Mar 2019)
      - Test:  >= test_start (2 months: Apr 2019 - May 2019)
    """
    if not X.index.equals(Y.index):
        raise ValueError("X and Y indices must match exactly before splitting.")

    val_ts = pd.Timestamp(val_start)
    test_ts = pd.Timestamp(test_start)

    train_mask = X.index < val_ts
    val_mask = (X.index >= val_ts) & (X.index < test_ts)
    test_mask = X.index >= test_ts

    splits = {
        "X_train": X.loc[train_mask].copy(),
        "Y_train": Y.loc[train_mask].copy(),
        "X_val": X.loc[val_mask].copy(),
        "Y_val": Y.loc[val_mask].copy(),
        "X_test": X.loc[test_mask].copy(),
        "Y_test": Y.loc[test_mask].copy(),
    }

    # Verify strictly non-overlapping chronological order
    assert splits["X_train"].index.max() < splits["X_val"].index.min()
    assert splits["X_val"].index.max() < splits["X_test"].index.min()

    return splits


def fit_and_save_scalers(
    X_train: pd.DataFrame,
    output_dir: Path,
) -> Dict[str, Path]:
    """
    Fit StandardScaler and MinMaxScaler ONLY on X_train to prevent
    validation/test distribution leakage, and persist them with joblib.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    std_scaler = StandardScaler()
    std_scaler.fit(X_train)
    std_path = output_dir / "standard_scaler.joblib"
    joblib.dump(std_scaler, std_path, compress=3)

    mm_scaler = MinMaxScaler()
    mm_scaler.fit(X_train)
    mm_path = output_dir / "minmax_scaler.joblib"
    joblib.dump(mm_scaler, mm_path, compress=3)

    return {
        "standard_scaler": std_path,
        "minmax_scaler": mm_path,
    }
