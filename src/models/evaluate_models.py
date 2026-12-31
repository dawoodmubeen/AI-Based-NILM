"""
evaluate_models.py
------------------
Computes per-target and macro-average NILM regression metrics:
MAE, RMSE, R2, Explained Variance, and Energy Estimation Error (%)
using exact 5-minute interval integration (dt = 5/60 hours).
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    explained_variance_score,
)


def evaluate_predictions(
    y_true: np.ndarray | pd.DataFrame,
    y_pred: np.ndarray,
    target_names: List[str],
    model_name: str,
    interval_minutes: int = 5,
    energy_eps_kwh: float = 1e-3,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Evaluate multi-output predictions per appliance and as macro-averages.
    """
    yt = y_true.to_numpy(dtype=np.float64) if isinstance(y_true, pd.DataFrame) else y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    dt_hours = interval_minutes / 60.0

    per_target_rows = []
    for idx, name in enumerate(target_names):
        t_col = yt[:, idx]
        p_col = yp[:, idx]

        mae = float(mean_absolute_error(t_col, p_col))
        rmse = float(root_mean_squared_error(t_col, p_col))
        r2 = float(r2_score(t_col, p_col))
        ev = float(explained_variance_score(t_col, p_col))

        actual_kwh = float((t_col * dt_hours).sum())
        pred_kwh = float((p_col * dt_hours).sum())
        abs_energy_err_kwh = abs(pred_kwh - actual_kwh)
        # Guard against near-zero actual energy in percentage calculation
        denom = max(abs(actual_kwh), energy_eps_kwh)
        energy_err_pct = float(abs_energy_err_kwh / denom * 100.0)

        per_target_rows.append(
            {
                "model": model_name,
                "target": name,
                "MAE_kW": round(mae, 5),
                "RMSE_kW": round(rmse, 5),
                "R2": round(r2, 4),
                "Explained_Variance": round(ev, 4),
                "Actual_Energy_kWh": round(actual_kwh, 2),
                "Predicted_Energy_kWh": round(pred_kwh, 2),
                "Abs_Energy_Error_kWh": round(abs_energy_err_kwh, 2),
                "Energy_Error_Pct": round(energy_err_pct, 2),
            }
        )

    per_target_df = pd.DataFrame(per_target_rows)
    macro_summary = {
        "model": model_name,
        "Macro_MAE_kW": round(float(per_target_df["MAE_kW"].mean()), 5),
        "Macro_RMSE_kW": round(float(per_target_df["RMSE_kW"].mean()), 5),
        "Macro_R2": round(float(per_target_df["R2"].mean()), 4),
        "Macro_Explained_Variance": round(float(per_target_df["Explained_Variance"].mean()), 4),
        "Macro_Energy_Error_Pct": round(float(per_target_df["Energy_Error_Pct"].mean()), 2),
    }
    return per_target_df, macro_summary
