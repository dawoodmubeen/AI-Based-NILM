"""
baselines.py
------------
Implements leakage-free baseline models for NILM comparison:
1. MeanBaseline: predicts each target's training-set mean.
2. ProportionalAggregateBaseline: allocates Usage_kW using training-set
   energy proportions (sum(Y_train_j) / sum(Usage_kW_train)).

Note: A ground-truth persistence baseline (Y_{t-1}) is intentionally NOT
used as a deployment baseline because past ground-truth appliance readings
are unavailable at real-world inference time.
"""

import numpy as np
import pandas as pd


class MeanBaseline:
    """Predicts the constant training-set mean for each target appliance."""

    def __init__(self) -> None:
        self.means_: np.ndarray | None = None

    def fit(self, X_train: pd.DataFrame, Y_train: pd.DataFrame) -> "MeanBaseline":
        self.means_ = Y_train.to_numpy(dtype=np.float32).mean(axis=0)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.means_ is None:
            raise RuntimeError("MeanBaseline must be fitted before predict().")
        return np.tile(self.means_, (len(X), 1))


class ProportionalAggregateBaseline:
    """Allocates current aggregate Usage_kW by training-set energy shares."""

    def __init__(self, aggregate_col: str = "Usage_kW") -> None:
        self.aggregate_col = aggregate_col
        self.shares_: np.ndarray | None = None

    def fit(self, X_train: pd.DataFrame, Y_train: pd.DataFrame) -> "ProportionalAggregateBaseline":
        total_agg = float(X_train[self.aggregate_col].sum())
        if total_agg <= 0:
            raise ValueError("Total training Usage_kW must be positive.")
        self.shares_ = (Y_train.to_numpy(dtype=np.float64).sum(axis=0) / total_agg).astype(np.float32)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.shares_ is None:
            raise RuntimeError("ProportionalAggregateBaseline must be fitted before predict().")
        agg = X[self.aggregate_col].to_numpy(dtype=np.float32)[:, None]
        return agg * self.shares_[None, :]
