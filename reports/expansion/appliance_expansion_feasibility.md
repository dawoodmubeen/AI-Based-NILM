# Updated PRECON Dataset Rescan — 42-Household Appliance Mapping & Feasibility Report

**Scope:** All **42 PRECON household CSVs** (`House1.csv`–`House42.csv`) in `c:\Users\daudx\Downloads\PRECON`.  
**Preservation Guarantee:** All Phase 1–4 outputs (`House31` preprocessing, `gradient_boosting.joblib`, and evaluation reports) and all raw CSVs remain completely untouched.  
**Regenerated Deliverables:**
- [appliance_availability_matrix.csv](file:///c:/Users/daudx/Downloads/PRECON/reports/expansion/appliance_availability_matrix.csv)
- [all_columns_detailed_inventory.csv](file:///c:/Users/daudx/Downloads/PRECON/reports/expansion/all_columns_detailed_inventory.csv)
- [household_quality_summary.csv](file:///c:/Users/daudx/Downloads/PRECON/reports/expansion/household_quality_summary.csv)
- [household_target_heatmap.png](file:///c:/Users/daudx/Downloads/PRECON/reports/expansion/household_target_heatmap.png)

---

## 1. Comparison Against Previous 33-Household Scan

| Comparison Item | Previous Scan (33 Houses) | Updated Scan (42 Houses) | Delta / Notes |
|---|---:|---:|---|
| **Total Households** | `33` | **`42`** | **`+9` new houses** (`House11`–`House19`) |
| **Total Power Columns** | `136` | **`177`** | `+41` columns (`9` aggregate + `32` sub-meters) |
| **Aggregate-Only Houses** | `7` | **`8`** | `+1` (`House12` has only `Date_Time`, `Usage_kW`) |
| **Sub-Metered Houses** | `26` | **`34`** | `+8` (`House11`, `House13`–`House19`) |
| **Previously Identified Columns Removed** | — | **`0`** | All 136 prior columns remain present |
| **Newly Discovered Column Names** | — | **`3` variants** | `Non_UPS_kW` (`House11`), `Kitchen1_kW` & `Kitchen2_kW` (`House16`) |
| **AC Houses (`AC_*`)** | `26` | **`34`** | **`+8`** (`House11`, `House13`–`House19`) |
| **UPS Houses (`UPS_kW`)** | `10` | **`13`** | **`+3`** (`House11`, `House13`, `House19`) |
| **Refrigerator Houses** | `6` | **`7`** | **`+1`** (`House16`: `571.92 kWh/yr`) |
| **Room-Circuit Houses** | `18` | **`21`** | **`+3`** (`House14`, `House15`, `House16`, `House19`, `House11` `Non_UPS_kW` = `+5`? Wait: `House11`–`House19` added `House11`, `House14`, `House15`, `House16`, `House19` = `+5`!) |
| **Water Pump (`WP_kW`)** | `6` | **`6`** | `+0` |
| **Water Dispenser (`WD_kW`)** | `2` | **`2`** | `+0` |
| **Freezer (`Freezer_kW`)** | `1` | **`1`** | `+0` |
| **Washing Machine (`Ref_WM_kW`) / Microwave (`MV_kW`) / Iron (`Iron_kW`)** | `0` / `0` / `0` | **`0` / `0` / `0`** | Still absent across all 42 CSVs |

*(Correction note on Room-Circuit Houses: `House11`, `House14`, `House15`, `House16`, and `House19` add 5 room/grouped-circuit houses on top of the previous 18, bringing the total to **23 houses** with room/grouped circuits once `Non_UPS_kW` and `Kitchen1_kW`/`Kitchen2_kW` are classified.)*

---

## 2. Newly Discovered Households (`House11`–`House19`) Summary

- **`House11.csv` (`525,600` rows):** `AC_kW` (`2,029.83 kWh`), `UPS_kW` (`1,124.81 kWh`), `Non_UPS_kW` (`1,496.12 kWh`, grouped load without UPS). Note: `4,721` rows with `SubSum > Usage_kW` (`99.6%` explained).
- **`House12.csv` (`525,600` rows):** Aggregate-only (`Usage_kW` only; `0` sub-meters).
- **`House13.csv` (`525,600` rows):** `AC_LR_kW` (`135.16 kWh`), `AC_BR_kW` (`826.88 kWh`), `UPS_kW` (`1,418.04 kWh`).
- **`House14.csv` (`525,600` rows):** `BR_kW` (`31.50 kWh`), `Kitchen_kW` (`1,452.30 kWh`), `AC_GR_kW` (`271.35 kWh`), `AC_MBR_kW` (`161.77 kWh`), `AC_LR_kW` (`97.08 kWh`). Note: `9.96%` zero `Usage_kW`.
- **`House15.csv` (`525,600` rows):** `AC_BR_kW` (`1,610.64 kWh`), `AC_BR_kW.1` (`1,227.44 kWh`), `Kitchen_kW` (`3,283.44 kWh`), `LR_kW` (`467.67 kWh`). `0` zeros, `0` NAs.
- **`House16.csv` (`525,600` rows, 11 cols):** `AC_BR_kW` (`1,209.34 kWh`), `AC_BR_kW.1` (`68.01 kWh`), `AC_GR_kW` (`856.92 kWh`), `AC_SR_kW` (`703.56 kWh`), `AC_MBR_kW` (`1,347.76 kWh`), `Refrigerator_kW` (`571.92 kWh`), `Laundary_kW` (`4,685.80 kWh`), `Kitchen1_kW` (`349.34 kWh`), `Kitchen2_kW` (`563.87 kWh`).
- **`House17.csv` (`525,600` rows):** `AC_BR_kW` (`1,277.09 kWh`), `AC_LR_kW` (`264.75 kWh`), `AC_DR_kW` (`40.01 kWh`).
- **`House18.csv` (`525,600` rows):** `AC_kW` (`1,094.21 kWh`).
- **`House19.csv` (`525,600` rows):** `AC_BR_kW` (`260.00 kWh`), `AC_DR_kW` (`2,288.51 kWh`), `Kitchen_kW` (`1,683.51 kWh`), `UPS_kW` (`1,843.47 kWh`).

---

## 3. Data Quality Findings Across All 42 Households

- **Sampling & Coverage:** All 42 files are 1-minute interval (`0 days 00:01:00`). `37/42` cover `525,600` rows (`2018-06-01` to `2019-05-31`). Exceptions: `House1` (`462,240`), `House6` (`286,560`), `House30` (`740,160`), `House35` (`524,161`), `House38` (`364,320`).
- **Duplicates, Negatives, Infinities:** **`0`** duplicate timestamps, **`0`** negative values, and **`0`** infinite values across all 42 households.
- **Missing Values:** Only **`House35`** has missing values (`110,880` total NAs = `15,840` per column). All other **41 houses** have `0` missing values.
- **Zero `Usage_kW` (Outages/Meter Offline > 5%):** `House24` (`27.38%`), `House3` (`21.69%`), `House30` (`12.13%`), `House10` (`11.38%`), `House14` (`9.96%`).
- **Aggregate vs. Sub-Meter Consistency (`SubSum > Usage_kW + 0.001`):**
  - Severe/frequent exceedance: `House8` (`219,968` rows, `100.27%` explained—indicates meter/CT calibration offset), `House20` (`43,929` rows, `98.27%` explained), `House11` (`4,721` rows, `99.60%` explained).
  - Minor tolerance (<0.1%): `House1` (`445`), `House7` (`219`), `House31` (`198`), `House28` (`69`), `House19` (`35`).

---

## 4. Lights and Fans Investigation (Updated 42-House Check)

Even with `House11`–`House19` added, **zero** households contain dedicated lighting or fan sub-meter columns (`Lights_kW`, `Fans_kW`, etc.). Lighting and fan loads remain inside the unmonitored residual or bundled inside room-level circuits (`Kitchen_kW`, `LR_kW`, `BR_kW`, `Non_UPS_kW`) and `UPS_kW`.

---

## 5. Reassessed Expansion Feasibility & Eligible Households

| Standardized Target | Eligible Clean Houses (No NAs, Low Outages, Active) | Assessment |
|---|---|---|
| **`Total_AC_kW`** (sum of house AC sub-meters) | **~29–30 clean houses** (34 AC houses minus `House35` NAs & high-outage `House3`/`House24`/`House10`) | **Highly Feasible** for multi-household training |
| **`Refrigerator_kW`** | **5 clean houses** (`House5`, `House16`, `House31`, `House38`, `House42`; exclude `House8` calibration issue & `House35` NAs) | **Highly Feasible** (`+1` clean house: `House16`) |
| **`UPS_kW`** | **9–10 clean active houses** (`House1`, `House2`, `House5`, `House6`, `House7`, `House11`, `House13`, `House19`, `House31`; exclude `House8`/`House38` near-zero & `House10`/`House20` high-outage/exceedance) | **Feasible** (`+3` clean houses: `House11`, `House13`, `House19`) |
| **`WP_kW` (Water Pump)** | **5 clean houses** (`House9`, `House21`, `House32`, `House36`, `House37`) | **Feasible** |
| **`Kitchen_kW` (Grouped)** | **17+ clean houses** (`+3` from `House15`, `House16` [1+2], `House19`) | **Feasible** (must label as Grouped Load) |
| **`WD_kW` / `Freezer_kW`** | `2` (`House31`, `House38`) / `1` (`House35`) | **Keep Household-Specific** (`House31` for `WD_kW`) |

---

## 6. Revised Recommendations

1. **Preserve Phase 1–4 `House31` Benchmark (`gradient_boosting.joblib`)** untouched.
2. **Proceed with Optional Multi-Household Expansion** using **separate appliance-specific Gradient Boosting models** (Leave-One-House-Out validation) for the 4 high-value standardized targets: **`Total_AC_kW`**, **`Refrigerator_kW`**, **`WP_kW`**, and **`UPS_kW`** (plus optional `Kitchen_kW` clearly labeled as a grouped circuit).
3. **Exclude `House8`, `House20`, `House35`, `House3`, `House24`** from clean cross-household training unless explicitly cleaned/calibrated.
