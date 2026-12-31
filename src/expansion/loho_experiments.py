"""
loho_experiments.py
-------------------
Runs Leave-One-House-Out (LOHO) cross-household NILM experiments for:
  1. total_ac (Total_AC_kW)
  2. ups (UPS_kW)
  3. refrigerator (Refrigerator_kW)
  4. water_pump (WP_kW)
  5. kitchen (Kitchen_kW — explicitly labeled Grouped Load)

Reuses Phase 3 resampling & causal feature engineering without modifying
any Phase 1-4 files or raw CSVs. Saves final models & metadata to
models/expansion/{target}/ and evaluation tables/charts to
reports/expansion/model_comparison/.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

from src.config import get_house_csv, get_checkpoints_dir, parse_precon_datetime
from src.preprocessing.resampling import resample_power_data
from src.preprocessing.feature_engineering import build_features, get_feature_names
from src.expansion.eligibility import build_eligibility_report
from src.expansion.checkpoint import FoldCheckpointStore, compute_config_hash


RANDOM_SEED = 42
DT_HOURS_5MIN = 5.0 / 60.0


def _prepare_house_xy(
    csv_path: Path,
    target_cols: List[str],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load house CSV, resample to 5-min means, build 25 causal features & target sum."""
    use_cols = ["Date_Time", "Usage_kW"] + target_cols
    dtype_map = {c: "float32" for c in use_cols if c != "Date_Time"}
    df = pd.read_csv(csv_path, usecols=use_cols, dtype=dtype_map)
    df["Date_Time"] = parse_precon_datetime(df["Date_Time"])
    df = df.dropna(subset=["Date_Time"]).sort_values("Date_Time").drop_duplicates(subset=["Date_Time"]).reset_index(drop=True)

    df_5m = resample_power_data(df, freq="5min")
    X, valid_ts = build_features(df_5m, aggregate_col="Usage_kW", drop_warmup=True)

    y_df = df_5m.set_index("Date_Time").loc[valid_ts, target_cols]
    y = y_df.sum(axis=1).to_numpy(dtype=np.float32)
    return X, y


def _build_candidate_models() -> Dict[str, object]:
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "GradientBoosting": HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.05,
            max_depth=5,
            random_state=RANDOM_SEED,
        ),
    }


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yp = np.maximum(y_pred.astype(np.float64), 0.0)
    yt = y_true.astype(np.float64)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    bias = float(np.mean(yp - yt))
    act_kwh = float((yt * DT_HOURS_5MIN).sum())
    pred_kwh = float((yp * DT_HOURS_5MIN).sum())
    err_pct = float(abs(pred_kwh - act_kwh) / max(act_kwh, 1e-3) * 100.0)
    return {
        "MAE_kW": round(mae, 5),
        "RMSE_kW": round(rmse, 5),
        "R2": round(r2, 4),
        "Bias_kW": round(bias, 5),
        "Actual_Energy_kWh": round(act_kwh, 2),
        "Predicted_Energy_kWh": round(pred_kwh, 2),
        "Energy_Error_Pct": round(err_pct, 2),
    }


def run_target_loho(
    target_key: str,
    target_label: str,
    eligible_houses: List[str],
    house_columns: Dict[str, List[str]],
    base_dir: Path,
    max_train_rows_per_house: int | None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Run full LOHO evaluation for one standardized target."""
    print(f"\n--- Running LOHO for {target_label} ({len(eligible_houses)} houses) ---")
    cfg_hash = compute_config_hash({
        "target_key": target_key,
        "eligible_houses": eligible_houses,
        "house_columns": house_columns,
        "max_train_rows_per_house": max_train_rows_per_house,
        "feature_names": get_feature_names(),
        "random_seed": RANDOM_SEED,
    })
    ckpt_store = FoldCheckpointStore(get_checkpoints_dir(), target_key, cfg_hash)

    cache: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
    for h in eligible_houses:
        cache[h] = _prepare_house_xy(get_house_csv(h), house_columns[h])

    fold_rows = []
    for held_out in eligible_houses:
        X_test, y_test = cache[held_out]
        all_models_here = ["Baseline_Mean", "Baseline_Proportional", "RandomForest", "ExtraTrees", "GradientBoosting"]
        if all(ckpt_store.has_record(held_out, m) for m in all_models_here):
            for m in all_models_here:
                rec = ckpt_store.get_record(held_out, m)
                if rec is not None:
                    fold_rows.append(rec)
            continue

        # Build training set from all other eligible houses
        X_tr_list, y_tr_list = [], []
        for h in eligible_houses:
            if h == held_out:
                continue
            Xh, yh = cache[h]
            if max_train_rows_per_house and len(Xh) > max_train_rows_per_house:
                step = max(len(Xh) // max_train_rows_per_house, 1)
                Xh = Xh.iloc[::step].iloc[:max_train_rows_per_house]
                yh = yh[::step][:max_train_rows_per_house]
            X_tr_list.append(Xh)
            y_tr_list.append(yh)

        X_train = pd.concat(X_tr_list, axis=0)
        y_train = np.concatenate(y_tr_list, axis=0)

        # Baselines
        if ckpt_store.has_record(held_out, "Baseline_Mean"):
            fold_rows.append(ckpt_store.get_record(held_out, "Baseline_Mean"))
        else:
            mean_val = float(y_train.mean())
            y_pred_mean = np.full(len(y_test), mean_val, dtype=np.float32)
            rec = {
                "target": target_label,
                "held_out_house": held_out,
                "model": "Baseline_Mean",
                **_compute_metrics(y_test, y_pred_mean),
                "train_s": 0.0,
                "pred_s": 0.0,
            }
            ckpt_store.save_record(rec)
            fold_rows.append(rec)

        if ckpt_store.has_record(held_out, "Baseline_Proportional"):
            fold_rows.append(ckpt_store.get_record(held_out, "Baseline_Proportional"))
        else:
            prop_share = float(y_train.sum() / max(float(X_train["Usage_kW"].sum()), 1e-6))
            y_pred_prop = X_test["Usage_kW"].to_numpy(dtype=np.float32) * prop_share
            rec = {
                "target": target_label,
                "held_out_house": held_out,
                "model": "Baseline_Proportional",
                **_compute_metrics(y_test, y_pred_prop),
                "train_s": 0.0,
                "pred_s": 0.0,
            }
            ckpt_store.save_record(rec)
            fold_rows.append(rec)

        # ML Models
        for m_name, model in _build_candidate_models().items():
            if ckpt_store.has_record(held_out, m_name):
                fold_rows.append(ckpt_store.get_record(held_out, m_name))
                continue
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            tr_s = round(time.perf_counter() - t0, 2)

            t1 = time.perf_counter()
            y_pred = model.predict(X_test)
            pr_s = round(time.perf_counter() - t1, 3)

            rec = {
                "target": target_label,
                "held_out_house": held_out,
                "model": m_name,
                **_compute_metrics(y_test, y_pred),
                "train_s": tr_s,
                "pred_s": pr_s,
            }
            ckpt_store.save_record(rec)
            fold_rows.append(rec)

    folds_df = pd.DataFrame(fold_rows)
    summary_df = (
        folds_df.groupby(["target", "model"], as_index=False)[
            ["MAE_kW", "RMSE_kW", "R2", "Bias_kW", "Energy_Error_Pct", "train_s", "pred_s"]
        ]
        .mean()
        .round({"MAE_kW": 5, "RMSE_kW": 5, "R2": 4, "Bias_kW": 5, "Energy_Error_Pct": 2, "train_s": 2, "pred_s": 3})
        .sort_values("MAE_kW")
    )

    ml_only = summary_df[~summary_df["model"].str.contains("Baseline")]
    best_model_name = str(ml_only.iloc[0]["model"])

    # Fit final production model on ALL eligible houses & save
    X_all_list, y_all_list = [], []
    for h in eligible_houses:
        Xh, yh = cache[h]
        if max_train_rows_per_house and len(Xh) > max_train_rows_per_house:
            step = max(len(Xh) // max_train_rows_per_house, 1)
            Xh = Xh.iloc[::step].iloc[:max_train_rows_per_house]
            yh = yh[::step][:max_train_rows_per_house]
        X_all_list.append(Xh)
        y_all_list.append(yh)

    X_all = pd.concat(X_all_list, axis=0)
    y_all = np.concatenate(y_all_list, axis=0)

    final_model = _build_candidate_models()[best_model_name]
    t0 = time.perf_counter()
    final_model.fit(X_all, y_all)
    full_train_s = round(time.perf_counter() - t0, 2)

    save_dir = base_dir / "models" / "expansion" / target_key
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / "model.joblib"
    joblib.dump(final_model, model_path, compress=3)
    size_mb = round(model_path.stat().st_size / (1024 * 1024), 3)

    # Verify reload & predict
    reloaded = joblib.load(model_path)
    probe_p = np.maximum(reloaded.predict(X_all.iloc[:25]), 0.0)
    assert np.allclose(probe_p, np.maximum(final_model.predict(X_all.iloc[:25]), 0.0), atol=1e-5)

    meta = {
        "target_key": target_key,
        "target_label": target_label,
        "is_grouped_load": target_key == "kitchen",
        "best_model": best_model_name,
        "eligible_houses": eligible_houses,
        "num_eligible_houses": len(eligible_houses),
        "house_columns": house_columns,
        "feature_names": get_feature_names(),
        "full_train_rows": int(len(X_all)),
        "full_train_time_s": full_train_s,
        "artifact_size_mb": size_mb,
        "loho_mean_metrics": ml_only.iloc[0].to_dict(),
        "reload_verified": True,
    }
    with open(save_dir / "metadata.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    print(f"   Best for {target_label}: {best_model_name} (MAE={ml_only.iloc[0]['MAE_kW']}, R2={ml_only.iloc[0]['R2']}, size={size_mb} MB)")
    return folds_df, summary_df, best_model_name


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    tables_dir = base_dir / "reports" / "expansion" / "model_comparison" / "tables"
    figs_dir = base_dir / "reports" / "expansion" / "model_comparison" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    elig_df, target_configs = build_eligibility_report(base_dir)
    elig_df.to_csv(tables_dir / "household_eligibility_audit.csv", index=False)

    specs = [
        ("total_ac", "Total_AC_kW", 8000),
        ("ups", "UPS_kW", 15000),
        ("refrigerator", "Refrigerator_kW", 25000),
        ("water_pump", "WP_kW", 25000),
        ("kitchen", "Kitchen_kW (Grouped)", 8000),
    ]

    all_folds, all_summaries = [], []
    for t_key, t_label, row_cap in specs:
        cfg = target_configs[t_key]
        fdf, sdf, _ = run_target_loho(
            target_key=t_key,
            target_label=t_label,
            eligible_houses=cfg["eligible_houses"],
            house_columns=cfg["house_columns"],
            base_dir=base_dir,
            max_train_rows_per_house=row_cap,
        )
        all_folds.append(fdf)
        all_summaries.append(sdf)

    folds_combined = pd.concat(all_folds, ignore_index=True)
    summaries_combined = pd.concat(all_summaries, ignore_index=True)
    folds_combined.to_csv(tables_dir / "loho_per_household_results.csv", index=False)
    summaries_combined.to_csv(tables_dir / "loho_model_summary.csv", index=False)

    # Generate comparison figures
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=summaries_combined, x="target", y="MAE_kW", hue="model", ax=axes[0])
    axes[0].set_title("LOHO Mean MAE (kW) Across Expansion Targets")
    axes[0].tick_params(axis="x", rotation=20)
    sns.barplot(data=summaries_combined, x="target", y="R2", hue="model", ax=axes[1])
    axes[1].set_title("LOHO Mean R² Across Expansion Targets")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    fig.savefig(figs_dir / "01_loho_model_comparison.png", dpi=140)
    plt.close(fig)

    # Per-house MAE boxplot for Total_AC_kW
    ac_ml = folds_combined[(folds_combined["target"] == "Total_AC_kW") & (~folds_combined["model"].str.contains("Baseline"))]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.boxplot(data=ac_ml, x="model", y="MAE_kW", ax=ax)
    ax.set_title("Total_AC_kW: Cross-Household MAE Distribution (24 Held-Out Houses)")
    plt.tight_layout()
    fig.savefig(figs_dir / "02_total_ac_loho_distribution.png", dpi=140)
    plt.close(fig)

    print("\n=== PHASE 5A LOHO EXPERIMENTS COMPLETE ===")


if __name__ == "__main__":
    main()
