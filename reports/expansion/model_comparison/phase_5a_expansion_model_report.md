# Phase 5A Report — Multi-Household NILM Model Development (LOHO Evaluation)

**Dataset:** All 42 LUMS PRECON households (`House1.csv`–`House42.csv`), 5-minute mean resampling, 25 causal features (`Usage_kW` + `Date_Time`).  
**Preservation:** All Phase 1–4 outputs and `models/trained/gradient_boosting.joblib` (`House31`) remain completely untouched.  
**Validation Method:** Strict **Leave-One-House-Out (LOHO)** cross-household evaluation (zero row/house overlap between train and test).

---

## 1. Household Eligibility & Data Quality Exclusions

From the 42-house quality audit ([household_eligibility_audit.csv](file:///c:/Users/daudx/Downloads/PRECON/reports/expansion/model_comparison/tables/household_eligibility_audit.csv)):
- **Excluded across targets (documented):**
  - `House35`: `110,880` missing values (`15,840` NAs/column).
  - `House8` (`41.85%` rows), `House20` (`8.36%` rows), `House11` (`0.90%` rows): `SubSum > Usage_kW` meter-calibration anomalies.
  - `House24` (`27.38%`), `House3` (`21.69%`), `House30` (`12.13%`), `House10` (`11.38%`), `House14` (`9.96%`): high zero-usage outages.
  - `House6` (`286,560` rows), `House38` (`364,320` rows): short coverage (`< 400k` rows).
  - `House31` `AC_LR_kW` (`8.92 kWh`), `House8`/`House38` `UPS_kW` (`36.37`/`5.73 kWh`): negligible activity.
  - `House35` `AC_UPS_kW` excluded from `Total_AC_kW` (combined AC+UPS load).
- **Eligible Houses:** `Total_AC_kW` (`24` houses), `UPS_kW` (`7` houses), `Refrigerator_kW` (`4` houses), `WP_kW` (`5` houses), `Kitchen_kW` (`15` houses; `House16`'s `Kitchen1_kW`/`Kitchen2_kW` kept separate).

---

## 2. LOHO Cross-Household Model Comparison (Mean Across Held-Out Houses)

| Target | Best ML Model | Best MAE (kW) | Best RMSE (kW) | Best $R^2$ | Bias (kW) | Energy Err (%) | Baseline MAE (Mean / Prop) | Artifact Size |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`UPS_kW`** *(7 houses)* | **GradientBoosting** | **0.07473** | **0.10403** | **+0.1667** | +0.00173 | **32.46%** | 0.10800 / 0.10877 | **0.140 MB** |
| **`Total_AC_kW`** *(24 houses)* | **ExtraTrees** | **0.17929** | 0.33572 | -0.2336 | +0.00655 | 80.17% | 0.28059 / 0.20782 | 39.621 MB |
| **`Kitchen_kW` (Grouped)** *(15 houses)* | **ExtraTrees** | **0.12355** | 0.18794 | -0.4918 | -0.00631 | 85.66% | 0.14557 / 0.13772 | 32.718 MB |
| **`WP_kW`** *(5 houses)* | **GradientBoosting** | 0.07009 | 0.15590 | -1.2256 | -0.00050 | **74.58%** | 0.07085 / **0.07005** | **0.127 MB** |
| **`Refrigerator_kW`** *(4 houses)* | **ExtraTrees** | 0.09918 | 0.14077 | -2.7273 | +0.02705 | 119.40% | **0.08207** / 0.13386 | 32.944 MB |

*(Full per-household and per-model results in [loho_model_summary.csv](file:///c:/Users/daudx/Downloads/PRECON/reports/expansion/model_comparison/tables/loho_model_summary.csv) and [loho_per_household_results.csv](file:///c:/Users/daudx/Downloads/PRECON/reports/expansion/model_comparison/tables/loho_per_household_results.csv).)*

---

## 3. Generalization Analysis & App Integration Recommendations

1. **`UPS_kW` — RECOMMENDED for App Integration:** Only cross-household target with **positive mean LOHO $R^2$ (`+0.1667`)**, **30.8% MAE reduction** over baselines, tiny **`0.140 MB`** artifact, and `0.35 s` inference.
2. **`Total_AC_kW` — CONDITIONALLY SUITABLE (Approximate Indicator Only):** Beats baselines on MAE (`0.17929` vs `0.20782 kW`), but unseen homes vary from 1 to 5 AC units, causing negative mean $R^2$ (`-0.2336`). Useful as an approximate *"Estimated Total AC"* mode if paired with a clear uncertainty note.
3. **`Kitchen_kW` — OPTIONAL / EXPERIMENTAL GROUPED LOAD:** Beats baselines on MAE (`0.12355 kW`), but must be explicitly labeled *"Kitchen Circuit (Grouped Load)"*.
4. **`Refrigerator_kW` & `WP_kW` — NOT SUITABLE for Cross-Household Generalization:** With only 4–5 clean houses and large inter-house wattage differences (`426–1,382 kWh/yr` for fridges; `139–868 kWh/yr` for pumps + 5-min smoothing of short pump bursts), cross-household ML does not beat simple baselines. Use the **Phase 4 `House31` `gradient_boosting.joblib`** (`0.42%` test energy error for `Refrigerator_kW`) for the primary app!

---

## 4. Saved Artifacts & Verification

All 5 expansion models (`model.joblib` + `metadata.json`) were saved under `models/expansion/{total_ac,ups,refrigerator,water_pump,kitchen}/` and **passed reload-and-predict verification (`atol=1e-5`)**. Comparison charts are saved in `reports/expansion/model_comparison/figures/`.
