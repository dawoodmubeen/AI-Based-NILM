"""
postprocessing.py
-----------------
Audits raw NILM predictions for physical consistency (negatives, individual
exceedances, combined sum > Usage_kW) and applies physically sound
non-negativity + proportional sum-capping.
"""

from typing import Dict
import numpy as np


def audit_physical_consistency(
    y_pred: np.ndarray,
    usage_kw: np.ndarray,
    tolerance: float = 1e-4,
) -> Dict:
    """
    Inspect raw predictions for physical violations before post-processing.
    """
    n_rows, n_targets = y_pred.shape
    neg_count = int((y_pred < -tolerance).sum())
    indiv_exceed_count = int((y_pred > (usage_kw[:, None] + tolerance)).sum())
    row_sum = y_pred.sum(axis=1)
    sum_exceed_mask = row_sum > (usage_kw + tolerance)
    sum_exceed_rows = int(sum_exceed_mask.sum())
    max_sum_excess = float((row_sum - usage_kw).max()) if sum_exceed_rows > 0 else 0.0

    return {
        "total_cells": int(n_rows * n_targets),
        "negative_cells": neg_count,
        "negative_pct": round(100.0 * neg_count / (n_rows * n_targets), 4),
        "indiv_exceed_cells": indiv_exceed_count,
        "indiv_exceed_pct": round(100.0 * indiv_exceed_count / (n_rows * n_targets), 4),
        "sum_exceed_rows": sum_exceed_rows,
        "sum_exceed_pct": round(100.0 * sum_exceed_rows / n_rows, 4),
        "max_sum_excess_kW": round(max_sum_excess, 4),
    }


def apply_physical_constraints(
    y_pred: np.ndarray,
    usage_kw: np.ndarray,
) -> np.ndarray:
    """
    Enforce physical consistency on NILM power estimates:
      1. Clip negative estimates to 0.0 kW.
      2. If sum(predictions) > Usage_kW at timestamp t, proportionally scale
         all predicted loads so their sum equals Usage_kW.
         If sum(predictions) <= Usage_kW, leave untouched (unmonitored loads exist).
    """
    y_out = np.maximum(y_pred.astype(np.float32, copy=True), 0.0)
    usage = np.maximum(usage_kw.astype(np.float32), 0.0)

    row_sum = y_out.sum(axis=1)
    exceed_mask = (row_sum > usage) & (row_sum > 0.0)
    if np.any(exceed_mask):
        scale = (usage[exceed_mask] / row_sum[exceed_mask])[:, None]
        y_out[exceed_mask] = y_out[exceed_mask] * scale

    return y_out
