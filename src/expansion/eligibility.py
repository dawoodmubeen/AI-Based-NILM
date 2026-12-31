"""
eligibility.py
--------------
Audits all 42 PRECON households for Phase 5A multi-household NILM eligibility
using `household_quality_summary.csv` and `all_columns_detailed_inventory.csv`.
Documents every inclusion and exclusion decision transparently.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd


# Documented quality thresholds for clean cross-household training
MAX_MISSING_VALUES = 0          # Exclude House35 (110,880 NAs) unless imputed separately
MAX_ZERO_USAGE_PCT = 5.0        # Exclude heavy outage houses (House24: 27.38%, House3: 21.69%, House30: 12.13%, House10: 11.38%, House14: 9.96%)
MAX_EXCEED_PCT_OF_ROWS = 0.5    # Exclude meter-calibration anomalies (House8: 41.85%, House20: 8.36%, House11: 0.90%)
MIN_ACTIVE_PCT = 1.0            # Require >= 1% active time (>10W) so target has real operating events
MIN_ANNUAL_KWH = 50.0           # Exclude negligible/disconnected channels (e.g., House31 AC_LR_kW, House8/38 UPS_kW)


def build_eligibility_report(base_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Evaluate every household's eligibility for:
      - Total_AC_kW (sum of individual AC columns, excluding AC_UPS_kW / AC_Ref_kW)
      - UPS_kW
      - Refrigerator_kW (including Regrigerator_kW typo)
      - WP_kW
      - Kitchen_kW (grouped room circuit)
    """
    exp_dir = base_dir / "reports" / "expansion"
    qual_df = pd.read_csv(exp_dir / "household_quality_summary.csv")
    inv_df = pd.read_csv(exp_dir / "all_columns_detailed_inventory.csv")

    qual_map = qual_df.set_index("Household_ID").to_dict(orient="index")
    eligibility_rows = []
    target_configs: Dict[str, Dict] = {
        "total_ac": {"eligible_houses": [], "house_columns": {}},
        "ups": {"eligible_houses": [], "house_columns": {}},
        "refrigerator": {"eligible_houses": [], "house_columns": {}},
        "water_pump": {"eligible_houses": [], "house_columns": {}},
        "kitchen": {"eligible_houses": [], "house_columns": {}},
    }

    for house_id, q in qual_map.items():
        h_inv = inv_df[inv_df["household_id"] == house_id]
        exceed_pct = 100.0 * q["SubSum_GT_Usage_Rows"] / max(q["Rows"], 1)

        base_reasons = []
        if q["Total_Missing"] > MAX_MISSING_VALUES:
            base_reasons.append(f"Missing values ({q['Total_Missing']} NAs)")
        if q["Zero_Usage_Pct"] > MAX_ZERO_USAGE_PCT:
            base_reasons.append(f"High zero-usage outages ({q['Zero_Usage_Pct']}%)")
        if exceed_pct > MAX_EXCEED_PCT_OF_ROWS:
            base_reasons.append(f"SubSum>Usage anomaly ({exceed_pct:.2f}% rows)")
        if q["Rows"] < 400000:
            base_reasons.append(f"Short coverage ({q['Rows']} rows < 400k)")

        # 1. Total_AC_kW: Individual AC columns only (exclude Combined Appliance like AC_UPS_kW)
        ac_rows = h_inv[(h_inv["category"] == "Individual Appliance") & (h_inv["column_name"].str.contains("ac", case=False))]
        if not ac_rows.empty:
            active_ac_cols = ac_rows[ac_rows["annual_energy_kWh"] >= MIN_ANNUAL_KWH]["column_name"].tolist()
            total_ac_kwh = float(ac_rows["annual_energy_kWh"].sum())
            reasons = list(base_reasons)
            if not active_ac_cols or total_ac_kwh < MIN_ANNUAL_KWH:
                reasons.append(f"Negligible AC energy ({total_ac_kwh:.1f} kWh)")
            eligible = len(reasons) == 0
            if eligible:
                target_configs["total_ac"]["eligible_houses"].append(house_id)
                target_configs["total_ac"]["house_columns"][house_id] = ac_rows["column_name"].tolist()
            eligibility_rows.append({
                "target": "Total_AC_kW",
                "household_id": house_id,
                "source_columns": ", ".join(ac_rows["column_name"].tolist()),
                "annual_kWh": round(total_ac_kwh, 2),
                "eligible": eligible,
                "reason": "Eligible" if eligible else "; ".join(reasons),
            })

        # 2. Single-column targets: UPS_kW, Refrigerator_kW, WP_kW, Kitchen_kW
        single_checks = [
            ("ups", "UPS_kW", ["UPS_kW"]),
            ("refrigerator", "Refrigerator_kW", ["Refrigerator_kW", "Regrigerator_kW"]),
            ("water_pump", "WP_kW", ["WP_kW"]),
            ("kitchen", "Kitchen_kW", ["Kitchen_kW"]),
        ]
        for t_key, t_label, col_candidates in single_checks:
            sub = h_inv[h_inv["column_name"].isin(col_candidates)]
            if sub.empty:
                continue
            row = sub.iloc[0]
            reasons = list(base_reasons)
            if row["annual_energy_kWh"] < MIN_ANNUAL_KWH or row["active_gt_10W_pct"] < MIN_ACTIVE_PCT:
                reasons.append(f"Low activity ({row['active_gt_10W_pct']}% active, {row['annual_energy_kWh']} kWh)")
            eligible = len(reasons) == 0
            if eligible:
                target_configs[t_key]["eligible_houses"].append(house_id)
                target_configs[t_key]["house_columns"][house_id] = [row["column_name"]]
            eligibility_rows.append({
                "target": t_label,
                "household_id": house_id,
                "source_columns": row["column_name"],
                "annual_kWh": round(float(row["annual_energy_kWh"]), 2),
                "eligible": eligible,
                "reason": "Eligible" if eligible else "; ".join(reasons),
            })

    elig_df = pd.DataFrame(eligibility_rows)
    return elig_df, target_configs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    df_elig, cfgs = build_eligibility_report(root)
    df_elig.to_csv(root / "reports" / "expansion" / "household_eligibility_audit.csv", index=False)
    for k, v in cfgs.items():
        print(f"{k}: {len(v['eligible_houses'])} eligible houses -> {v['eligible_houses']}")
    print("\nExcluded houses:")
    print(df_elig[~df_elig["eligible"]][["target", "household_id", "source_columns", "reason"]].to_string(index=False))
