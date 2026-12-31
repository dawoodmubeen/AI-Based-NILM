"""
run_phase2_eda.py
-----------------
Orchestrates the complete Phase 2 EDA pipeline on House31.csv (primary)
and inspects House4.csv & House42.csv (secondary compatibility),
saving all tables to reports/eda/tables/ and all 12 figures to reports/eda/figures/.
"""

import json
from pathlib import Path
import pandas as pd

from src.eda.dataset_inspection import (
    load_house_csv,
    inspect_dataset_structure,
    inspect_secondary_households,
)
from src.eda.data_quality import (
    analyze_data_quality,
    analyze_aggregate_consistency,
)
from src.eda.statistical_analysis import (
    compute_descriptive_statistics,
    compute_energy_and_activity_metrics,
    compare_resampling_resolutions,
)
from src.eda.time_analysis import (
    compute_time_patterns,
    compute_correlation_matrix,
)
from src.eda.visualization import generate_all_eda_figures


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    tables_dir = base_dir / "reports" / "eda" / "tables"
    figures_dir = base_dir / "reports" / "eda" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "dataset" / "processed").mkdir(parents=True, exist_ok=True)

    primary_file = base_dir / "House31.csv"
    aggregate_col = "Usage_kW"
    target_cols = [
        "AC_LR_kW",
        "AC_DR_kW",
        "AC_BR_kW",
        "UPS_kW",
        "WD_kW",
        "Refrigerator_kW",
    ]
    all_cols = [aggregate_col] + target_cols

    print("1. Loading House31.csv...")
    df = load_house_csv(primary_file, float_dtype="float32")

    print("2. Verifying structure...")
    struct = inspect_dataset_structure(df, primary_file, expected_targets=target_cols)
    struct["column_table"].to_csv(tables_dir / "house31_column_descriptions.csv", index=False)
    df.head(10).to_csv(tables_dir / "house31_first_10.csv", index=False)
    df.tail(10).to_csv(tables_dir / "house31_last_10.csv", index=False)

    print("3. Running data quality & aggregate consistency checks...")
    quality = analyze_data_quality(df)
    quality["missing_summary"].to_csv(tables_dir / "house31_missing_summary.csv", index=False)
    quality["validity_summary"].to_csv(tables_dir / "house31_validity_summary.csv", index=False)
    consistency = analyze_aggregate_consistency(df, aggregate_col, target_cols)

    print("4. Computing descriptive statistics & energy/activity metrics...")
    desc_stats = compute_descriptive_statistics(df, all_cols)
    desc_stats.to_csv(tables_dir / "house31_descriptive_stats.csv", index=False)

    activity_df = compute_energy_and_activity_metrics(df, aggregate_col, target_cols, interval_minutes=1)
    activity_df.to_csv(tables_dir / "house31_energy_and_activity.csv", index=False)

    print("5. Comparing 1-min, 5-min, and 15-min resampling...")
    resampling_df = compare_resampling_resolutions(df, aggregate_col, target_cols)
    resampling_df.to_csv(tables_dir / "house31_resampling_comparison.csv", index=False)

    print("6. Running time-based & correlation analysis...")
    time_tables = compute_time_patterns(df, aggregate_col, target_cols)
    time_tables["hourly_profile"].to_csv(tables_dir / "house31_hourly_profile.csv")
    time_tables["weekend_comparison"].to_csv(tables_dir / "house31_weekend_comparison.csv")
    time_tables["monthly_profile"].to_csv(tables_dir / "house31_monthly_profile.csv")
    time_tables["daily_energy"].to_csv(tables_dir / "house31_daily_energy.csv")

    corr_df = compute_correlation_matrix(df, all_cols)
    corr_df.to_csv(tables_dir / "house31_correlation_matrix.csv")

    print("7. Generating 12 EDA figures...")
    saved_figs = generate_all_eda_figures(
        df=df,
        aggregate_col=aggregate_col,
        target_cols=target_cols,
        time_tables=time_tables,
        activity_df=activity_df,
        corr_df=corr_df,
        output_dir=figures_dir,
    )

    print("8. Inspecting secondary households (House4.csv, House42.csv)...")
    secondary_df = inspect_secondary_households(base_dir, ["House4.csv", "House42.csv"], target_cols)
    secondary_df.to_csv(tables_dir / "secondary_households_compatibility.csv", index=False)

    # Save structured summary JSON for exact reporting
    summary_json = {
        "structure": {k: v for k, v in struct.items() if k != "column_table"},
        "quality_scalars": {
            "total_rows": quality["total_rows"],
            "duplicate_rows": quality["duplicate_rows"],
            "duplicate_timestamps": quality["duplicate_timestamps"],
            "duplicate_timestamps_different_readings": quality["duplicate_timestamps_different_readings"],
            "invalid_timestamps": quality["invalid_timestamps"],
        },
        "consistency": consistency,
        "figures_generated": [str(p.name) for p in saved_figs],
    }
    with open(tables_dir / "phase2_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary_json, fp, indent=2)

    print("\n=== PHASE 2 EDA PIPELINE COMPLETE ===")
    print(f"Tables saved to: {tables_dir}")
    print(f"Figures saved ({len(saved_figs)}): {figures_dir}")


if __name__ == "__main__":
    main()
