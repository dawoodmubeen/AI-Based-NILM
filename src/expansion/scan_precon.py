"""
scan_precon.py
--------------
Scans all available PRECON household CSVs (read-only) to inventory every
column against the official LUMS PRECON abbreviation dictionary, classify
targets (Individual Appliance / Combined Appliance / Room-Level Circuit),
perform full per-household data quality & aggregate-vs-submeter consistency
checks, build the appliance availability matrix, and generate a heatmap.

Does NOT modify any Phase 1-4 files or raw CSVs.
"""

import re
from pathlib import Path
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from src.config import get_data_dir, parse_precon_datetime


OFFICIAL_DICT: Dict[str, Tuple[str, str]] = {
    "Usage_kW": ("Whole-House Aggregate Load", "Aggregate"),
    # Combined Appliances
    "Ref_WM_kW": ("Refrigerator and Washing Machine", "Combined Appliance"),
    "AC_UPS_kW": ("AC and UPS", "Combined Appliance"),
    "AC_Ref_kW": ("AC and Refrigerator", "Combined Appliance"),
    "Freezer_WD_kW": ("Freezer and Water Dispenser", "Combined Appliance"),
    # Individual AC Units
    "AC_GR_kW": ("AC in Guest Room", "Individual Appliance"),
    "AC_SR_kW": ("AC in Study Room", "Individual Appliance"),
    "AC_MBR_kW": ("AC in Master Bedroom", "Individual Appliance"),
    "AC_MB_kW": ("AC in Master Bedroom (variant)", "Individual Appliance"),
    "AC_BR_kW": ("AC in Bedroom", "Individual Appliance"),
    "AC_BR1_kW": ("AC in Bedroom 1", "Individual Appliance"),
    "AC_BR2_kW": ("AC in Bedroom 2", "Individual Appliance"),
    "AC_BR3_kW": ("AC in Bedroom 3", "Individual Appliance"),
    "AC_DR_kW": ("AC in Drawing Room", "Individual Appliance"),
    "AC_Dr_kW": ("AC in Dining Room", "Individual Appliance"),
    "AC_DNR_kW": ("AC in Dining Room (variant)", "Individual Appliance"),
    "AC_LR_kW": ("AC in Lounge Room", "Individual Appliance"),
    "AC_kW": ("AC", "Individual Appliance"),
    "Ac_kW": ("AC (case variant)", "Individual Appliance"),
    "W_AC_kW": ("Window AC", "Individual Appliance"),
    "AC_Reg_kW": ("AC (Regular/variant)", "Individual Appliance"),
    # Individual Appliances & Backup System
    "UPS_kW": ("UPS", "Individual Appliance"),
    "WD_kW": ("Water Dispenser", "Individual Appliance"),
    "WP_kW": ("Water Pump", "Individual Appliance"),
    "Refrigerator_kW": ("Refrigerator", "Individual Appliance"),
    "Regrigerator_kW": ("Refrigerator (CSV typo)", "Individual Appliance"),
    "Freezer_kW": ("Freezer", "Individual Appliance"),
    "MV_kW": ("Microwave Oven", "Individual Appliance"),
    "Iron_kW": ("Iron", "Individual Appliance"),
    # Room-level / Grouped Circuits
    "SR_kW": ("Study Room", "Room/Grouped Circuit"),
    "Kitchen_kW": ("Kitchen", "Room/Grouped Circuit"),
    "Kitchen1_kW": ("Kitchen Circuit 1", "Room/Grouped Circuit"),
    "Kitchen2_kW": ("Kitchen Circuit 2", "Room/Grouped Circuit"),
    "BR_kW": ("Bedroom", "Room/Grouped Circuit"),
    "LR_kW": ("Lounge Room", "Room/Grouped Circuit"),
    "Laundary_kW": ("Laundry", "Room/Grouped Circuit"),
    "Servant_kW": ("Servant Room", "Room/Grouped Circuit"),
    "Non_UPS_load": ("Load without UPS", "Room/Grouped Circuit"),
    "Non_UPS_kW": ("Load without UPS (variant)", "Room/Grouped Circuit"),
}


def classify_column(col_name: str) -> Tuple[str, str]:
    """Map exact column name (including .1/.2 duplicate suffixes) to (meaning, category)."""
    base = re.sub(r"\.\d+$", "", col_name)
    if base in OFFICIAL_DICT:
        meaning, cat = OFFICIAL_DICT[base]
        if base != col_name:
            meaning = f"{meaning} (additional unit {col_name})"
        return meaning, cat
    return "Unmapped / Other", "Unmapped"


def main() -> None:
    base_dir = Path(__file__).resolve().parents[2]
    out_dir = base_dir / "reports" / "expansion"
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = get_data_dir()
    house_files = sorted(
        data_dir.glob("House*.csv"),
        key=lambda p: int(p.stem.replace("House", "")),
    )
    print(f"Found {len(house_files)} PRECON CSV files.")

    detailed_rows = []
    matrix_rows = []
    quality_rows = []

    for fpath in house_files:
        house_id = fpath.stem
        cols = pd.read_csv(fpath, nrows=0).columns.tolist()
        dtype_map = {c: "float32" for c in cols if c != "Date_Time"}
        df = pd.read_csv(fpath, dtype=dtype_map)
        df["Date_Time"] = parse_precon_datetime(df["Date_Time"])
        df = df.dropna(subset=["Date_Time"]).sort_values("Date_Time")

        n_rows = int(len(df))
        n_cols = int(len(cols))
        ts_min = str(df["Date_Time"].min())
        ts_max = str(df["Date_Time"].max())
        diffs = df["Date_Time"].diff().dropna()
        mode_interval = str(diffs.mode().iloc[0]) if not diffs.empty else "Unknown"
        dup_ts = int(df["Date_Time"].duplicated().sum())
        dt_hours = 1.0 / 60.0

        num_cols = [c for c in cols if c != "Date_Time"]
        sub_cols = [c for c in num_cols if c != "Usage_kW"]

        total_missing = int(df[num_cols].isna().sum().sum())
        neg_count = int((df[num_cols].to_numpy() < 0).sum())
        inf_count = int(np.isinf(df[num_cols].to_numpy()).sum())
        zero_usage = int((df["Usage_kW"] == 0).sum()) if "Usage_kW" in cols else 0

        if sub_cols and "Usage_kW" in cols:
            sub_sum = df[sub_cols].sum(axis=1)
            agg = df["Usage_kW"]
            exceed_cnt = int((sub_sum > (agg + 0.001)).sum())
            agg_kwh = float((agg.astype("float64") * dt_hours).sum())
            sub_kwh = float((sub_sum.astype("float64") * dt_hours).sum())
            explained_pct = round((sub_kwh / agg_kwh * 100.0), 2) if agg_kwh > 0 else 0.0
        else:
            exceed_cnt = 0
            explained_pct = 0.0

        quality_rows.append({
            "Household_ID": house_id,
            "Rows": n_rows,
            "Columns": n_cols,
            "Sampling_Interval": mode_interval,
            "Start": ts_min,
            "End": ts_max,
            "Total_Missing": total_missing,
            "Duplicate_TS": dup_ts,
            "Negative_Values": neg_count,
            "Infinite_Values": inf_count,
            "Zero_Usage_Rows": zero_usage,
            "Zero_Usage_Pct": round(100.0 * zero_usage / n_rows, 2),
            "SubSum_GT_Usage_Rows": exceed_cnt,
            "Explained_Energy_Pct": explained_pct,
        })

        for col in num_cols:
            meaning, cat = classify_column(col)
            s = df[col]
            miss = int(s.isna().sum())
            zero_pct = round(float((s == 0).mean() * 100.0), 2)
            active_pct = round(float((s > 0.01).mean() * 100.0), 2)
            min_kw = round(float(s.min()), 4)
            max_kw = round(float(s.max()), 4)
            mean_kw = round(float(s.mean()), 4)
            energy_kwh = round(float((s.astype("float64") * dt_hours).sum()), 2)

            detailed_rows.append({
                "household_id": house_id,
                "column_name": col,
                "standardized_meaning": meaning,
                "category": cat,
                "rows": n_rows,
                "missing_values": miss,
                "zero_pct": zero_pct,
                "active_gt_10W_pct": active_pct,
                "min_kW": min_kw,
                "max_kW": max_kw,
                "mean_kW": mean_kw,
                "annual_energy_kWh": energy_kwh,
                "sampling_interval": mode_interval,
                "timestamp_start": ts_min,
                "timestamp_end": ts_max,
            })

        base_set = {re.sub(r"\.\d+$", "", c) for c in sub_cols}
        ac_cols = [c for c in sub_cols if "ac" in c.lower()]
        room_cols = [c for c in sub_cols if classify_column(c)[1] == "Room/Grouped Circuit"]
        comb_cols = [c for c in sub_cols if classify_column(c)[1] == "Combined Appliance"]

        matrix_rows.append({
            "Household_ID": house_id,
            "Rows": n_rows,
            "Aggregate_Usage_kW": 1 if "Usage_kW" in cols else 0,
            "AC_Targets_Count": len(ac_cols),
            "AC_Columns": ", ".join(ac_cols) if ac_cols else "None",
            "Refrigerator": 1 if ("Refrigerator_kW" in base_set or "Regrigerator_kW" in base_set) else 0,
            "Freezer": 1 if "Freezer_kW" in base_set else 0,
            "UPS": 1 if "UPS_kW" in base_set else 0,
            "Water_Dispenser": 1 if "WD_kW" in base_set else 0,
            "Water_Pump": 1 if "WP_kW" in base_set else 0,
            "Washing_Machine": 1 if "Ref_WM_kW" in base_set else 0,
            "Microwave": 1 if "MV_kW" in base_set else 0,
            "Iron": 1 if "Iron_kW" in base_set else 0,
            "Combined_Appliances": ", ".join(comb_cols) if comb_cols else "None",
            "Room_Level_Circuits": ", ".join(room_cols) if room_cols else "None",
            "Has_Room_Circuits": 1 if room_cols else 0,
        })

    pd.DataFrame(detailed_rows).to_csv(out_dir / "all_columns_detailed_inventory.csv", index=False)
    matrix_df = pd.DataFrame(matrix_rows)
    matrix_df.to_csv(out_dir / "appliance_availability_matrix.csv", index=False)
    pd.DataFrame(quality_rows).to_csv(out_dir / "household_quality_summary.csv", index=False)

    heatmap_cols = [
        "Aggregate_Usage_kW",
        "AC_Targets_Count",
        "Refrigerator",
        "Freezer",
        "UPS",
        "Water_Dispenser",
        "Water_Pump",
        "Washing_Machine",
        "Microwave",
        "Iron",
        "Has_Room_Circuits",
    ]
    hm_data = matrix_df.set_index("Household_ID")[heatmap_cols].copy()
    hm_binary = (hm_data > 0).astype(int)

    plt.figure(figsize=(12, 13.5))
    sns.heatmap(
        hm_binary,
        annot=hm_data.values,
        fmt="d",
        cmap="YlGnBu",
        cbar=False,
        linewidths=0.5,
        linecolor="#dddddd",
    )
    plt.title(f"PRECON Household Target Availability Matrix ({len(house_files)} Houses)\n(Numbers indicate count of sub-meters; 0 = Not Monitored)", fontsize=12)
    plt.xlabel("Target Category")
    plt.ylabel("Household ID")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "household_target_heatmap.png", dpi=150)
    plt.close()

    print("Updated inventory, matrix, quality summary, and heatmap in:", out_dir)


if __name__ == "__main__":
    main()
