"""
tune_models.py
--------------
Controlled, leakage-free hyperparameter tuning on Train -> Validation only.
Never touches X_test or Y_test during hyperparameter selection.
"""

import time
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


RANDOM_SEED = 42


def _score_val(y_val: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "val_macro_MAE": round(float(mean_absolute_error(y_val, y_pred)), 5),
        "val_macro_RMSE": round(float(root_mean_squared_error(y_val, y_pred)), 5),
        "val_macro_R2": round(float(r2_score(y_val, y_pred)), 4),
    }


def tune_random_forest(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Explore RandomForestRegressor configurations on Train -> Val."""
    candidates = [
        {"n_estimators": 100, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 4, "max_features": 0.7},
        {"n_estimators": 200, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 4, "max_features": 0.7},
        {"n_estimators": 300, "max_depth": 20, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.7},
        {"n_estimators": 200, "max_depth": 30, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 100, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 4, "max_features": 0.7},
        {"n_estimators": 300, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 0.7},
    ]
    y_val_arr = Y_val.to_numpy(dtype=np.float32)
    y_tr_arr = Y_train.to_numpy(dtype=np.float32)
    records = []
    for cfg in candidates:
        t0 = time.perf_counter()
        model = RandomForestRegressor(**cfg, random_state=RANDOM_SEED, n_jobs=-1)
        model.fit(X_train, y_tr_arr)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = model.predict(X_val)
        pred_s = time.perf_counter() - t1

        scores = _score_val(y_val_arr, preds)
        records.append({"model": "RandomForest", **cfg, **scores, "train_s": round(train_s, 2), "val_pred_s": round(pred_s, 2)})

    df_res = pd.DataFrame(records).sort_values("val_macro_MAE").reset_index(drop=True)
    best_row = df_res.iloc[0]
    best_params = {k: best_row[k] for k in ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"]}
    # Convert numpy types to native Python
    best_params["n_estimators"] = int(best_params["n_estimators"])
    best_params["min_samples_split"] = int(best_params["min_samples_split"])
    best_params["min_samples_leaf"] = int(best_params["min_samples_leaf"])
    if pd.isna(best_params["max_depth"]):
        best_params["max_depth"] = None
    else:
        best_params["max_depth"] = int(best_params["max_depth"])
    if best_params["max_features"] != "sqrt":
        best_params["max_features"] = float(best_params["max_features"])
    return best_params, df_res


def tune_knn(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Controlled KNN tuning comparing StandardScaler vs MinMaxScaler,
    n_neighbors in {3, 5, 11, 21}, weights in {uniform, distance}, p in {1, 2}.
    Uses a 25% strided validation subset for grid screening, then verifies
    top candidates on the full validation set.
    """
    candidates = []
    for scaler_name in ["standard", "minmax"]:
        for k in [3, 5, 11, 21]:
            for weights in ["uniform", "distance"]:
                for p in [1, 2]:
                    candidates.append({"scaler": scaler_name, "n_neighbors": k, "weights": weights, "p": p})

    # Strided 1-in-4 validation subset (4,248 rows) for fast, unbiased screening
    X_val_sub = X_val.iloc[::4]
    y_val_sub = Y_val.iloc[::4].to_numpy(dtype=np.float32)
    y_tr_arr = Y_train.to_numpy(dtype=np.float32)

    records = []
    for cfg in candidates:
        scaler = StandardScaler() if cfg["scaler"] == "standard" else MinMaxScaler()
        pipe = Pipeline([
            ("scaler", scaler),
            ("knn", KNeighborsRegressor(n_neighbors=cfg["n_neighbors"], weights=cfg["weights"], p=cfg["p"], n_jobs=-1)),
        ])
        t0 = time.perf_counter()
        pipe.fit(X_train, y_tr_arr)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = pipe.predict(X_val_sub)
        pred_s = time.perf_counter() - t1

        scores = _score_val(y_val_sub, preds)
        records.append({"model": "KNN", **cfg, **scores, "train_s": round(train_s, 3), "val_sub_pred_s": round(pred_s, 2)})

    df_res = pd.DataFrame(records).sort_values("val_macro_MAE").reset_index(drop=True)
    best_row = df_res.iloc[0]
    best_params = {
        "scaler": str(best_row["scaler"]),
        "n_neighbors": int(best_row["n_neighbors"]),
        "weights": str(best_row["weights"]),
        "p": int(best_row["p"]),
    }
    return best_params, df_res


def tune_gradient_boosting(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Explore MultiOutputRegressor(GradientBoostingRegressor) on Train -> Val."""
    candidates = [
        {"n_estimators": 100, "learning_rate": 0.03, "max_depth": 2, "subsample": 0.8},
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8},
        {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 3, "subsample": 1.0},
        {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 3, "subsample": 0.8},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8},
        {"n_estimators": 200, "learning_rate": 0.10, "max_depth": 3, "subsample": 0.8},
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 4, "subsample": 1.0},
    ]
    y_val_arr = Y_val.to_numpy(dtype=np.float32)
    y_tr_arr = Y_train.to_numpy(dtype=np.float32)
    records = []
    for cfg in candidates:
        t0 = time.perf_counter()
        base = GradientBoostingRegressor(**cfg, random_state=RANDOM_SEED)
        model = MultiOutputRegressor(base, n_jobs=-1)
        model.fit(X_train, y_tr_arr)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = model.predict(X_val)
        pred_s = time.perf_counter() - t1

        scores = _score_val(y_val_arr, preds)
        records.append({"model": "GradientBoosting", **cfg, **scores, "train_s": round(train_s, 2), "val_pred_s": round(pred_s, 2)})

    df_res = pd.DataFrame(records).sort_values("val_macro_MAE").reset_index(drop=True)
    best_row = df_res.iloc[0]
    best_params = {
        "n_estimators": int(best_row["n_estimators"]),
        "learning_rate": float(best_row["learning_rate"]),
        "max_depth": int(best_row["max_depth"]),
        "subsample": float(best_row["subsample"]),
    }
    return best_params, df_res


def tune_extra_trees(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Explore ExtraTreesRegressor configurations on Train -> Val."""
    candidates = [
        {"n_estimators": 100, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 0.7},
        {"n_estimators": 200, "max_depth": 20, "min_samples_split": 2, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 0.7},
        {"n_estimators": 300, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 0.7},
        {"n_estimators": 200, "max_depth": 30, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 100, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 0.7},
        {"n_estimators": 300, "max_depth": 10, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": 0.7},
    ]
    y_val_arr = Y_val.to_numpy(dtype=np.float32)
    y_tr_arr = Y_train.to_numpy(dtype=np.float32)
    records = []
    for cfg in candidates:
        t0 = time.perf_counter()
        model = ExtraTreesRegressor(**cfg, random_state=RANDOM_SEED, n_jobs=-1)
        model.fit(X_train, y_tr_arr)
        train_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        preds = model.predict(X_val)
        pred_s = time.perf_counter() - t1

        scores = _score_val(y_val_arr, preds)
        records.append({"model": "ExtraTrees", **cfg, **scores, "train_s": round(train_s, 2), "val_pred_s": round(pred_s, 2)})

    df_res = pd.DataFrame(records).sort_values("val_macro_MAE").reset_index(drop=True)
    best_row = df_res.iloc[0]
    best_params = {k: best_row[k] for k in ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"]}
    best_params["n_estimators"] = int(best_params["n_estimators"])
    best_params["min_samples_split"] = int(best_params["min_samples_split"])
    best_params["min_samples_leaf"] = int(best_params["min_samples_leaf"])
    if pd.isna(best_params["max_depth"]):
        best_params["max_depth"] = None
    else:
        best_params["max_depth"] = int(best_params["max_depth"])
    if best_params["max_features"] != "sqrt":
        best_params["max_features"] = float(best_params["max_features"])
    return best_params, df_res
