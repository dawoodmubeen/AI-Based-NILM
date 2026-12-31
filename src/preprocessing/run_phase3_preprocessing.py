"""
run_phase3_preprocessing.py
---------------------------
Executes the complete Phase 3 preprocessing & feature engineering pipeline:
1. Clean & validate House31.csv (read-only).
2. Resample to 5-minute means & verify energy preservation.
3. Build 25 causal features (X) and align 5 active targets (Y).
4. Split chronologically (8m Train / 2m Val / 2m Test).
5. Fit & save StandardScaler + MinMaxScaler on Train only.
6. Validate zero leakage, causality, and reproducibility.
7. Save processed splits (.csv.gz), configs (.json), tables, and diagnostic plots.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.preprocessing.clean_data import load_and_clean_house_data
from src.preprocessing.resampling import resample_power_data, verify_energy_preservation
from src.preprocessing.feature_engineering import build_features, get_feature_names
from src.preprocessing.dataset_split import chronological_split, fit_and_save_scalers
from src.preprocessing.validation import validate_modeling_datasets, check_feature_causality


def _generate_preprocessing_figures(
    splits: dict,
    energy_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    sns.set_theme(style="whitegrid", context="notebook")
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # 1. Chronological Split Visualization
    fig, ax = plt.subplots(figsize=(13, 4.2))
    for name, color in [("train", "#1F4E79"), ("val", "#E07A5F"), ("test", "#2A9D8F")]:
        x_s = splits[f"X_{name}"]["Usage_kW"].resample("1D").mean()
        ax.plot(x_s.index, x_s.values, lw=1.6, label=f"{name.capitalize()} ({len(splits[f'X_{name}']):,} rows)", color=color)
    ax.set_title("1. Chronological Train / Validation / Test Split (5-Min Daily Mean Usage_kW)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Mean Power (kW)")
    ax.legend()
    p1 = figures_dir / "01_chronological_split.png"
    fig.savefig(p1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.name)

    # 2. Energy Preservation Bar Chart (1-min vs 5-min)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    plot_df = energy_df.set_index("column")[["energy_1min_kWh", "energy_5min_kWh"]]
    plot_df.plot(kind="bar", ax=ax, color=["#4C72B0", "#55A868"])
    ax.set_title("2. Energy Preservation Check: 1-Min Raw vs. 5-Min Resampled (kWh)")
    ax.set_ylabel("Total Annual Energy (kWh)")
    ax.set_xlabel("Column")
    plt.xticks(rotation=25)
    p2 = figures_dir / "02_energy_preservation.png"
    fig.savefig(p2, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2.name)

    # 3. Target Mean Power Across Splits (Checking Seasonal Shift)
    split_means = pd.DataFrame(
        {
            "Train (Jun-Jan)": splits["Y_train"].mean(),
            "Val (Feb-Mar)": splits["Y_val"].mean(),
            "Test (Apr-May)": splits["Y_test"].mean(),
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    split_means.plot(kind="bar", ax=ax, color=["#1F4E79", "#E07A5F", "#2A9D8F"])
    ax.set_title("3. Mean Target Power Across Chronological Splits (kW)")
    ax.set_ylabel("Mean Power (kW)")
    ax.set_xlabel("Appliance Target")
    plt.xticks(rotation=20)
    p3 = figures_dir / "03_split_target_distributions.png"
    fig.savefig(p3, dpi=140, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3.name)

    return saved


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    raw_csv = base_dir / "House31.csv"
    processed_dir = base_dir / "dataset" / "processed"
    models_prep_dir = base_dir / "models" / "preprocessing"
    tables_dir = base_dir / "reports" / "preprocessing" / "tables"
    figures_dir = base_dir / "reports" / "preprocessing" / "figures"

    for d in [processed_dir, models_prep_dir, tables_dir, figures_dir]:
        d.mkdir(parents=True, exist_ok=True)

    aggregate_col = "Usage_kW"
    target_cols = ["AC_DR_kW", "AC_BR_kW", "UPS_kW", "WD_kW", "Refrigerator_kW"]
    excluded_cols = ["AC_LR_kW"]

    print("1. Loading & cleaning House31.csv...")
    df_1min, clean_report = load_and_clean_house_data(
        raw_csv,
        aggregate_col=aggregate_col,
        target_cols=target_cols,
        excluded_cols=excluded_cols,
    )

    print("2. Resampling to 5-minute means & checking energy preservation...")
    df_5min = resample_power_data(df_1min, freq="5min")
    energy_df = verify_energy_preservation(df_1min, df_5min, [aggregate_col] + target_cols, resampled_minutes=5)
    energy_df.to_csv(tables_dir / "energy_preservation.csv", index=False)

    print("3. Engineering 25 causal features (X) & aligning targets (Y)...")
    X_features, valid_ts = build_features(df_5min, aggregate_col=aggregate_col, drop_warmup=True)
    Y_targets = df_5min.set_index("Date_Time").loc[valid_ts, target_cols].astype("float32").copy()

    print("4. Verifying feature causality (zero future leakage)...")
    assert check_feature_causality(df_5min, aggregate_col=aggregate_col)

    print("5. Performing chronological split (8m Train / 2m Val / 2m Test)...")
    splits = chronological_split(
        X_features,
        Y_targets,
        val_start="2019-02-01 00:00:00",
        test_start="2019-04-01 00:00:00",
    )

    print("6. Validating modeling datasets...")
    val_summary = validate_modeling_datasets(splits, expected_targets=target_cols)

    print("7. Fitting StandardScaler & MinMaxScaler strictly on X_train...")
    scaler_paths = fit_and_save_scalers(splits["X_train"], models_prep_dir)

    print("8. Saving processed datasets (.csv.gz) & configs...")
    for key, frame in splits.items():
        frame.to_csv(processed_dir / f"{key}.csv.gz", compression="gzip")

    # Save configurations for Phase 4+ and Streamlit inference
    feature_config = {
        "aggregate_col": aggregate_col,
        "resample_freq": "5min",
        "resample_minutes": 5,
        "feature_names": get_feature_names(),
        "num_features": len(get_feature_names()),
        "drop_warmup_rows": 12,
    }
    target_config = {
        "target_cols": target_cols,
        "num_targets": len(target_cols),
        "excluded_cols": excluded_cols,
        "exclusion_reason": "AC_LR_kW had 0.0% active time (>0.01 kW) and max 0.0055 kW in Phase 2 EDA.",
    }
    split_config = {
        "strategy": "chronological",
        "val_start": "2019-02-01 00:00:00",
        "test_start": "2019-04-01 00:00:00",
        "splits": val_summary,
    }

    with open(models_prep_dir / "feature_config.json", "w", encoding="utf-8") as fp:
        json.dump(feature_config, fp, indent=2)
    with open(models_prep_dir / "target_config.json", "w", encoding="utf-8") as fp:
        json.dump(target_config, fp, indent=2)
    with open(models_prep_dir / "split_config.json", "w", encoding="utf-8") as fp:
        json.dump(split_config, fp, indent=2)

    print("9. Generating Phase 3 figures & summary tables...")
    saved_figs = _generate_preprocessing_figures(splits, energy_df, figures_dir)
    pd.DataFrame.from_dict(val_summary, orient="index").to_csv(tables_dir / "split_summary.csv")

    phase3_summary = {
        "cleaning": clean_report,
        "resampled_rows_before_warmup_drop": int(len(df_5min)),
        "modeling_rows_after_warmup_drop": int(len(X_features)),
        "num_features": len(get_feature_names()),
        "num_targets": len(target_cols),
        "causality_check_passed": True,
        "splits": val_summary,
        "scalers_saved": {k: str(v.name) for k, v in scaler_paths.items()},
        "figures_saved": saved_figs,
    }
    with open(tables_dir / "phase3_summary.json", "w", encoding="utf-8") as fp:
        json.dump(phase3_summary, fp, indent=2)

    print("\n=== PHASE 3 PREPROCESSING COMPLETE ===")
    print(f"Processed splits saved to: {processed_dir}")
    print(f"Configs & scalers saved to: {models_prep_dir}")
    print(f"Reports & figures saved to: {base_dir / 'reports' / 'preprocessing'}")


if __name__ == "__main__":
    main()
