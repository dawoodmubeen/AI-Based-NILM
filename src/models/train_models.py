"""
train_models.py
---------------
Builds and trains the selected best configuration for each of the 4 ML models:
RandomForestRegressor, KNeighborsRegressor (Pipeline with Scaler),
MultiOutputRegressor(GradientBoostingRegressor), and ExtraTreesRegressor,
and saves compressed .joblib artifacts to models/trained/.
"""

import time
from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler


RANDOM_SEED = 42


def build_model(model_key: str, params: Dict[str, Any]):
    """Instantiate an unfitted sklearn estimator/pipeline from model_key & params."""
    if model_key == "random_forest":
        return RandomForestRegressor(**params, random_state=RANDOM_SEED, n_jobs=-1)
    if model_key == "extra_trees":
        return ExtraTreesRegressor(**params, random_state=RANDOM_SEED, n_jobs=-1)
    if model_key == "gradient_boosting":
        base = GradientBoostingRegressor(**params, random_state=RANDOM_SEED)
        return MultiOutputRegressor(base, n_jobs=-1)
    if model_key == "knn":
        scaler = StandardScaler() if params["scaler"] == "standard" else MinMaxScaler()
        return Pipeline([
            ("scaler", scaler),
            (
                "knn",
                KNeighborsRegressor(
                    n_neighbors=params["n_neighbors"],
                    weights=params["weights"],
                    p=params["p"],
                    n_jobs=-1,
                ),
            ),
        ])
    raise ValueError(f"Unknown model_key: {model_key}")


def train_and_save_model(
    model_key: str,
    params: Dict[str, Any],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    output_dir: Path,
) -> Tuple[Any, Dict[str, Any]]:
    """Train the model on X_train, Y_train, save compressed .joblib, and return runtime/size stats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(model_key, params)
    y_tr = Y_train.to_numpy(dtype=np.float32)

    t0 = time.perf_counter()
    model.fit(X_train, y_tr)
    train_time_s = round(time.perf_counter() - t0, 3)

    artifact_path = output_dir / f"{model_key}.joblib"
    joblib.dump(model, artifact_path, compress=3)
    size_mb = round(artifact_path.stat().st_size / (1024 * 1024), 3)

    meta = {
        "model_key": model_key,
        "params": params,
        "train_time_s": train_time_s,
        "artifact_path": str(artifact_path.name),
        "artifact_size_mb": size_mb,
    }
    return model, meta
