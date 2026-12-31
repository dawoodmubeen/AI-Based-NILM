"""
run_phase4_experiments.py
-------------------------
End-to-end Phase 4 experiment runner:
1. Load verified Phase 3 splits & configs.
2. Evaluate Baselines (Mean, Proportional Aggregate).
3. Tune RF, KNN, GBR, Extra Trees strictly on Train -> Validation.
4. Train best config per model, save compressed .joblib to models/trained/.
5. Evaluate Raw vs. Physically Post-Processed metrics on Validation & Test.
6. Analyze Feature Importances, Runtime, File Size, and Per-Appliance Best Model.
7. Generate all 10 diagnostic visualizations & save all CSV/JSON tables.
8. Verify saved .joblib models reload and predict cleanly.
"""

import json
import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
import pandas as pd

from src.models.baselines import MeanBaseline, ProportionalAggregateBaseline
from src.models.postprocessing import audit_physical_consistency, apply_physical_constraints
from src.models.evaluate_models import evaluate_predictions
from src.models.tune_models import (
    tune_random_forest,
    tune_knn,
    tune_gradient_boosting,
    tune_extra_trees,
)
from src.models.train_models import train_and_save_model


def _load_split(processed_dir: Path, split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = pd.read_csv(processed_dir / f"X_{split}.csv.gz", index_col="Date_Time", parse_dates=True)
    Y = pd.read_csv(processed_dir / f"Y_{split}.csv.gz", index_col="Date_Time", parse_dates=True)
    return X, Y


def _generate_figures(
    Y_test: pd.DataFrame,
    X_test: pd.DataFrame,
    test_preds_pp: dict[str, np.ndarray],
    best_key: str,
    per_target_test_df: pd.DataFrame,
    macro_test_df: pd.DataFrame,
    feat_imp_df: pd.DataFrame,
    target_cols: list[str],
    figures_dir: Path,
) -> list[str]:
    sns.set_theme(style="whitegrid", context="notebook")
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    best_pred = test_preds_pp[best_key]
    yt = Y_test.to_numpy(dtype=np.float32)

    # 1. Macro Model Comparison (MAE, RMSE, R2)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    plot_m = macro_test_df.sort_values("Macro_MAE_kW")
    sns.barplot(data=plot_m, x="Macro_MAE_kW", y="model", ax=axes[0], color="#2B7BBA")
    axes[0].set_title("Macro MAE (kW) — Lower is Better")
    sns.barplot(data=plot_m, x="Macro_RMSE_kW", y="model", ax=axes[1], color="#E07A5F")
    axes[1].set_title("Macro RMSE (kW) — Lower is Better")
    sns.barplot(data=plot_m, x="Macro_R2", y="model", ax=axes[2], color="#2A9D8F")
    axes[2].set_title("Macro R² — Higher is Better")
    fig.suptitle("1. Model Comparison on Holdout Test Set (Post-Processed)", fontsize=13, y=1.03)
    p = figures_dir / "01_model_comparison_macro.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    # 2, 3, 4. Per-Appliance MAE, RMSE, R2
    ml_only = per_target_test_df[~per_target_test_df["model"].str.contains("Baseline")]
    for idx, (metric, title, fname) in enumerate([
        ("MAE_kW", "Per-Appliance MAE Comparison (kW)", "02_per_appliance_mae.png"),
        ("RMSE_kW", "Per-Appliance RMSE Comparison (kW)", "03_per_appliance_rmse.png"),
        ("R2", "Per-Appliance R² Comparison", "04_per_appliance_r2.png"),
    ]):
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.barplot(data=ml_only, x="target", y=metric, hue="model", ax=ax)
        ax.set_title(f"{idx+2}. {title} (Test Set)")
        ax.set_xlabel("Appliance Target")
        ax.set_ylabel(metric)
        ax.legend(title="Model")
        p = figures_dir / fname
        fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    # 5. Actual vs Predicted Time-Series (3-day sample in May 2019)
    mask_3d = (Y_test.index >= "2019-05-15") & (Y_test.index < "2019-05-18")
    idx_3d = Y_test.index[mask_3d]
    fig, axes = plt.subplots(len(target_cols), 1, figsize=(13, 12), sharex=True)
    for i, (ax, col) in enumerate(zip(axes, target_cols)):
        ax.plot(idx_3d, Y_test.loc[mask_3d, col], label="Actual", lw=1.4, color="#1F4E79")
        ax.plot(idx_3d, best_pred[mask_3d, i], label=f"Predicted ({best_key})", lw=1.2, alpha=0.85, color="#E07A5F")
        ax.set_ylabel("kW")
        ax.set_title(f"{col} — Actual vs. Predicted (May 15–17, 2019)", loc="left", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
    fig.suptitle(f"5. Actual vs. Predicted Time-Series ({best_key})", fontsize=13, y=1.01)
    p = figures_dir / "05_actual_vs_pred_timeseries.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    # 6. Actual vs Predicted Scatter
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for i, (ax, col) in enumerate(zip(axes.flat, target_cols)):
        ax.scatter(yt[:, i], best_pred[:, i], s=4, alpha=0.2, color="#2B7BBA")
        lim = max(yt[:, i].max(), best_pred[:, i].max(), 0.1)
        ax.plot([0, lim], [0, lim], "r--", lw=1.2, label="y = x")
        ax.set_title(col)
        ax.set_xlabel("Actual (kW)")
        ax.set_ylabel("Predicted (kW)")
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle(f"6. Actual vs. Predicted Scatter ({best_key}, Test Set)", fontsize=13, y=1.02)
    p = figures_dir / "06_actual_vs_pred_scatter.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    # 7. Residual Distribution
    residuals = yt - best_pred
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for i, (ax, col) in enumerate(zip(axes.flat, target_cols)):
        ax.hist(residuals[:, i], bins=50, color="#3B8EA5", alpha=0.85, edgecolor="white")
        ax.axvline(0, color="red", linestyle="--", lw=1)
        ax.set_title(f"{col} Residuals (Actual - Pred)")
        ax.set_xlabel("Residual (kW)")
        ax.set_ylabel("Count")
    axes.flat[-1].axis("off")
    fig.suptitle(f"7. Residual Distributions ({best_key}, Test Set)", fontsize=13, y=1.02)
    p = figures_dir / "07_residual_distributions.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    # 8. Residual vs Actual
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for i, (ax, col) in enumerate(zip(axes.flat, target_cols)):
        ax.scatter(yt[:, i], residuals[:, i], s=4, alpha=0.2, color="#E07A5F")
        ax.axhline(0, color="black", linestyle="--", lw=1)
        ax.set_title(f"{col} Residual vs. Actual")
        ax.set_xlabel("Actual (kW)")
        ax.set_ylabel("Residual (kW)")
    axes.flat[-1].axis("off")
    fig.suptitle(f"8. Residuals vs. Actual Power ({best_key}, Test Set)", fontsize=13, y=1.02)
    p = figures_dir / "08_residual_vs_actual.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    # 9. Feature Importance (Top 15 across tree models)
    top_feats = feat_imp_df.sort_values("mean_importance", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    top_melt = top_feats.melt(id_vars="feature", value_vars=["random_forest", "extra_trees", "gradient_boosting"], var_name="model", value_name="importance")
    sns.barplot(data=top_melt, y="feature", x="importance", hue="model", ax=ax)
    ax.set_title("9. Top 15 Feature Importances Across Tree-Based Models")
    ax.set_xlabel("Mean Gini / Impurity Importance")
    ax.set_ylabel("Feature")
    p = figures_dir / "09_feature_importance_comparison.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    # 10. Representative 24-Hour Disaggregation Visualization
    mask_24h = (Y_test.index >= "2019-05-16 00:00:00") & (Y_test.index < "2019-05-17 00:00:00")
    ts_24 = Y_test.index[mask_24h]
    pred_24 = best_pred[mask_24h]
    agg_24 = X_test.loc[mask_24h, "Usage_kW"]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.stackplot(ts_24, pred_24.T, labels=target_cols, alpha=0.8)
    ax.plot(ts_24, agg_24, color="black", lw=1.8, linestyle="--", label="Aggregate Usage_kW")
    ax.set_title(f"10. Representative 24-Hour Appliance Disaggregation ({best_key}, May 16, 2019)")
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Power (kW)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    p = figures_dir / "10_24h_disaggregation_demo.png"
    fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig); saved.append(p.name)

    return saved


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    processed_dir = base_dir / "dataset" / "processed"
    trained_dir = base_dir / "models" / "trained"
    tables_dir = base_dir / "reports" / "model_comparison" / "tables"
    figures_dir = base_dir / "reports" / "model_comparison" / "figures"

    for d in [trained_dir, tables_dir, figures_dir]:
        d.mkdir(parents=True, exist_ok=True)

    with open(base_dir / "models" / "preprocessing" / "target_config.json") as f:
        target_cols = json.load(f)["target_cols"]

    print("1. Loading verified Phase 3 splits...")
    X_train, Y_train = _load_split(processed_dir, "train")
    X_val, Y_val = _load_split(processed_dir, "val")
    X_test, Y_test = _load_split(processed_dir, "test")

    val_usage = X_val["Usage_kW"].to_numpy(dtype=np.float32)
    test_usage = X_test["Usage_kW"].to_numpy(dtype=np.float32)

    # 2. Baselines
    print("2. Fitting & evaluating baselines...")
    mean_bl = MeanBaseline().fit(X_train, Y_train)
    prop_bl = ProportionalAggregateBaseline().fit(X_train, Y_train)

    val_per_target_rows, val_macro_rows = [], []
    test_per_target_rows, test_macro_rows = [], []

    for b_name, b_model in [("Baseline_Mean", mean_bl), ("Baseline_Proportional", prop_bl)]:
        vp = apply_physical_constraints(b_model.predict(X_val), val_usage)
        pt_v, mc_v = evaluate_predictions(Y_val, vp, target_cols, b_name)
        val_per_target_rows.append(pt_v); val_macro_rows.append(mc_v)

        tp = apply_physical_constraints(b_model.predict(X_test), test_usage)
        pt_t, mc_t = evaluate_predictions(Y_test, tp, target_cols, b_name)
        test_per_target_rows.append(pt_t); test_macro_rows.append(mc_t)

    # 3. Hyperparameter tuning strictly on Train -> Val
    print("3. Tuning models on Train -> Validation...")
    best_params = {}
    for name, fn in [
        ("random_forest", tune_random_forest),
        ("knn", tune_knn),
        ("gradient_boosting", tune_gradient_boosting),
        ("extra_trees", tune_extra_trees),
    ]:
        print(f"   Tuning {name}...")
        bp, tune_df = fn(X_train, Y_train, X_val, Y_val)
        best_params[name] = bp
        tune_df.to_csv(tables_dir / f"tuning_{name}.csv", index=False)

    # 4. Train final best config for each model & save compressed .joblib
    print("4. Training & saving best configuration for all 4 models...")
    models_map = {}
    resource_rows = []
    phys_audit_rows = []
    val_raw_vs_pp_rows = []
    test_preds_pp = {}

    for m_key in ["random_forest", "knn", "gradient_boosting", "extra_trees"]:
        model, meta = train_and_save_model(m_key, best_params[m_key], X_train, Y_train, trained_dir)
        models_map[m_key] = model

        # Validation prediction (timed)
        t0 = time.perf_counter()
        v_raw = model.predict(X_val)
        val_pred_s = round(time.perf_counter() - t0, 3)

        audit_v = audit_physical_consistency(v_raw, val_usage)
        phys_audit_rows.append({"model": m_key, "split": "val", **audit_v})

        v_pp = apply_physical_constraints(v_raw, val_usage)

        _, mc_raw = evaluate_predictions(Y_val, v_raw, target_cols, f"{m_key}_raw")
        pt_pp, mc_pp = evaluate_predictions(Y_val, v_pp, target_cols, m_key)
        val_per_target_rows.append(pt_pp)
        val_macro_rows.append(mc_pp)
        val_raw_vs_pp_rows.append({"stage": "raw", **mc_raw})
        val_raw_vs_pp_rows.append({"stage": "postprocessed", **mc_pp})

        # Test prediction (timed)
        t1 = time.perf_counter()
        t_raw = model.predict(X_test)
        test_pred_s = round(time.perf_counter() - t1, 3)

        audit_t = audit_physical_consistency(t_raw, test_usage)
        phys_audit_rows.append({"model": m_key, "split": "test", **audit_t})

        t_pp = apply_physical_constraints(t_raw, test_usage)
        test_preds_pp[m_key] = t_pp

        pt_t_pp, mc_t_pp = evaluate_predictions(Y_test, t_pp, target_cols, m_key)
        test_per_target_rows.append(pt_t_pp)
        test_macro_rows.append(mc_t_pp)

        resource_rows.append({
            **meta,
            "val_pred_time_s": val_pred_s,
            "test_pred_time_s": test_pred_s,
        })

    # Combine & save evaluation tables
    val_per_target_df = pd.concat(val_per_target_rows, ignore_index=True)
    val_macro_df = pd.DataFrame(val_macro_rows).sort_values("Macro_MAE_kW")
    test_per_target_df = pd.concat(test_per_target_rows, ignore_index=True)
    test_macro_df = pd.DataFrame(test_macro_rows).sort_values("Macro_MAE_kW")

    val_per_target_df.to_csv(tables_dir / "val_per_target_metrics.csv", index=False)
    val_macro_df.to_csv(tables_dir / "val_macro_comparison.csv", index=False)
    test_per_target_df.to_csv(tables_dir / "test_per_target_metrics.csv", index=False)
    test_macro_df.to_csv(tables_dir / "test_macro_comparison.csv", index=False)
    pd.DataFrame(resource_rows).to_csv(tables_dir / "model_resources.csv", index=False)
    pd.DataFrame(phys_audit_rows).to_csv(tables_dir / "physical_consistency_audit.csv", index=False)
    pd.DataFrame(val_raw_vs_pp_rows).to_csv(tables_dir / "val_raw_vs_postprocessed.csv", index=False)

    # Select best model strictly from Validation Macro MAE (excluding baselines)
    ml_val_macro = val_macro_df[~val_macro_df["model"].str.contains("Baseline")]
    best_model_key = str(ml_val_macro.iloc[0]["model"])

    # Per-appliance best model analysis on Validation
    ml_val_pt = val_per_target_df[~val_per_target_df["model"].str.contains("Baseline")]
    best_per_app = ml_val_pt.loc[ml_val_pt.groupby("target")["MAE_kW"].idxmin()][["target", "model", "MAE_kW", "RMSE_kW", "R2"]]
    best_per_app.to_csv(tables_dir / "val_best_model_per_appliance.csv", index=False)

    # Feature importances for tree-based models
    feat_names = list(X_train.columns)
    rf_imp = models_map["random_forest"].feature_importances_
    et_imp = models_map["extra_trees"].feature_importances_
    gbr_imp = np.mean([est.feature_importances_ for est in models_map["gradient_boosting"].estimators_], axis=0)
    feat_imp_df = pd.DataFrame({
        "feature": feat_names,
        "random_forest": rf_imp,
        "extra_trees": et_imp,
        "gradient_boosting": gbr_imp,
        "mean_importance": (rf_imp + et_imp + gbr_imp) / 3.0,
    }).sort_values("mean_importance", ascending=False)
    feat_imp_df.to_csv(tables_dir / "feature_importances.csv", index=False)

    print(f"5. Generating 10 diagnostic figures (best val model: {best_model_key})...")
    figs = _generate_figures(
        Y_test=Y_test,
        X_test=X_test,
        test_preds_pp=test_preds_pp,
        best_key=best_model_key,
        per_target_test_df=test_per_target_df,
        macro_test_df=test_macro_df,
        feat_imp_df=feat_imp_df,
        target_cols=target_cols,
        figures_dir=figures_dir,
    )

    # 6. Verify saved .joblib artifacts reload and predict identically
    print("6. Verifying saved .joblib artifacts reload & predict cleanly...")
    probe_X = X_test.iloc[:50]
    for m_key in ["random_forest", "knn", "gradient_boosting", "extra_trees"]:
        reloaded = joblib.load(trained_dir / f"{m_key}.joblib")
        p_reload = apply_physical_constraints(reloaded.predict(probe_X), probe_X["Usage_kW"].to_numpy())
        assert np.allclose(p_reload, test_preds_pp[m_key][:50], atol=1e-5), f"Reload mismatch for {m_key}"

    summary = {
        "best_validation_model": best_model_key,
        "best_params": best_params,
        "figures_saved": figs,
        "reload_verification_passed": True,
    }
    with open(tables_dir / "phase4_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    print("\n=== PHASE 4 EXPERIMENTS COMPLETE ===")
    print("Best model (by Validation Macro MAE):", best_model_key)


if __name__ == "__main__":
    main()
