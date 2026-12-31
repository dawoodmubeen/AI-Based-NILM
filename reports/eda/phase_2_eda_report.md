# Phase 2 Exploratory Data Analysis (EDA) Report — LUMS PRECON (`House31.csv`)

**Project:** AI-Based NILM: Intelligent Household Energy Disaggregation and Appliance-Level Consumption Estimation  
**Primary Dataset:** [House31.csv](file:///c:/Users/daudx/Downloads/PRECON/House31.csv)  
**Secondary Compatibility Check:** [House4.csv](file:///c:/Users/daudx/Downloads/PRECON/House4.csv), [House42.csv](file:///c:/Users/daudx/Downloads/PRECON/House42.csv)  
**Status:** Phase 2 Complete (No ML models trained yet)

---

## 1. Executive Summary

Independent verification of `House31.csv` confirms it is an exceptionally clean, continuous **1-year, 1-minute smart-meter dataset (525,600 records, 0 missing values, 0 duplicate timestamps, 0 negative values, 0 zero-aggregate readings)**. Total annual whole-house energy consumption is **10,837.17 kWh** (**29.691 kWh/day** average), of which the 6 monitored sub-meters account for **5,523.79 kWh (50.97%)** and unmonitored household loads (lighting, ceiling fans, electronics, etc.) account for **5,313.38 kWh (49.03%)**.

**Two critical Phase 2 discoveries shape Phase 3:**
1. **`AC_LR_kW` is effectively inactive all year:** Its maximum recorded power is **0.0055 kW (5.5 W)**, its annual energy is **8.92 kWh (0.16% of monitored energy)**, and its active time (`> 0.01 kW`) is **0.0%**. Despite a spurious `0.6905` correlation with `Usage_kW` (caused by tiny milliwatt standby/noise scaling), `AC_LR_kW` has no real AC operating cycles to learn.
2. **5-minute mean resampling is optimal for Phase 3:** Resampling from 1-minute (525,600 rows) to 5-minute (105,120 rows) preserves **100% of daily energy** (`29.691 kWh/day`), keeps `WD_kW` activity nearly identical (`46.37%` → `47.93%`), and reduces dataset size by **5×** (making KNN distance search and tree-ensemble tuning practical).

---

## 2. Dataset Overview & Environment

- **Environment:** Python 3.12.14 (`.venv` via `uv`) with `pandas 3.1.2`, `numpy 2.6.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `plotly 7.3.0`, `scikit-learn 1.10.0`.
- **Dataset Location:** Local workspace `c:\Users\daudx\Downloads\PRECON` (33 PRECON house CSVs present; raw files untouched).
- **Primary File (`House31.csv`):**
  - **File size:** `34.5 MB` (`18.05 MB` in RAM using `float32`)
  - **Dimensions:** `525,600 rows × 8 columns`
  - **Time span:** `2018-06-01 00:00:00` to `2019-05-31 23:59:00` (`365.0 days`)
  - **Sampling interval:** Continuous `1 minute` (`0` non-1-min gaps, `0` missing timestamps)
  - **Unit:** Kilowatts (`kW`) per LUMS PRECON documentation.

---

## 3. Verified Column Descriptions

| Column | Dtype | Role | Measurement Type | Description | Phase 3 ML Usage |
|---|---|---|---|---|---|
| `Date_Time` | `datetime64` | Timestamp | Time Index | 1-min smart-meter timestamp | Cyclical time features only |
| `Usage_kW` | `float32` | **Input (X)** | Whole-House Power (kW) | Aggregate household demand | Primary input + lags/rolling stats |
| `AC_LR_kW` | `float32` | Target (`Y1`) | Individual Appliance (kW) | Lounge Room AC *(inactive: max 0.0055 kW)* | **Recommend excluding** (constant standby) |
| `AC_DR_kW` | `float32` | Target (`Y2`) | Individual Appliance (kW) | Drawing Room AC | **Active Target** |
| `AC_BR_kW` | `float32` | Target (`Y3`) | Individual Appliance (kW) | Bedroom AC | **Active Target** |
| `UPS_kW` | `float32` | Target (`Y4`) | Backup System Load (kW) | UPS inverter/battery + backup circuit | **Active Target** (labeled as UPS system) |
| `WD_kW` | `float32` | Target (`Y5`) | Individual Appliance (kW) | Water Dispenser | **Active Target** |
| `Refrigerator_kW` | `float32` | Target (`Y6`) | Individual Appliance (kW) | Refrigerator | **Active Target** |

*Note: Unlike `House4.csv` or `House42.csv`, `House31.csv` contains **no room-level columns** like `Kitchen_kW`.*

---

## 4. Data Quality Results

- **Missing Values:** `0` missing (`NaN`/`null`) values across all 8 columns (`0.0000%`).
- **Duplicates:** `0` duplicate rows, `0` duplicate timestamps, `0` conflicting timestamp readings.
- **Invalid Readings:** `0` negative values, `0` infinite values, `0` invalid timestamps, and `0` zero-value aggregate (`Usage_kW`) readings.
- **Exact Zero Readings (`0.0 kW`) per Sub-meter:** `AC_LR_kW` (`2.78%`), `AC_DR_kW` (`2.19%`), `AC_BR_kW` (`1.17%`), `UPS_kW` (`0.22%`), `WD_kW` (`13.05%`), `Refrigerator_kW` (`0.09%`). Note that `0.0 kW` on an appliance is normal OFF behavior, whereas sub-watt readings (`0.0002–0.008 kW`) reflect standby/meter floor draw.

---

## 5. Statistical Findings (Power vs. Energy)

All energy values use the exact 1-minute integration formula:
$$\text{Energy (kWh)} = \sum_{t=1}^{N} P_t \text{ (kW)} \times \frac{1}{60}\text{ h}$$

| Load | Mean (kW) | Median (kW) | Std (kW) | P75 (kW) | P95 (kW) | P99 (kW) | Max (kW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Usage_kW` | 1.2371 | 0.8258 | 1.1159 | 1.8473 | 3.4957 | 4.5899 | 8.2449 |
| `AC_LR_kW` | 0.0010 | 0.0008 | 0.0007 | 0.0014 | 0.0025 | 0.0033 | 0.0055 |
| `AC_DR_kW` | 0.1799 | 0.0009 | 0.3657 | 0.0408 | 1.0042 | 1.6251 | 2.3654 |
| `AC_BR_kW` | 0.0823 | 0.0077 | 0.2346 | 0.0083 | 0.7030 | 1.1287 | 1.4411 |
| `UPS_kW` | 0.1382 | 0.1195 | 0.1013 | 0.2075 | 0.3243 | 0.4133 | 0.6848 |
| `WD_kW` | 0.0713 | 0.0012 | 0.1382 | 0.1083 | 0.3786 | 0.7583 | 1.7761 |
| `Refrigerator_kW` | 0.1578 | 0.1344 | 0.1695 | 0.1866 | 0.2599 | 1.1552 | 3.2498 |

---

## 6. Appliance-Level Energy & Activity Findings

*(Active threshold: `Power > 0.01 kW`)*

| Load | Total Energy (kWh) | Avg Daily (kWh) | Active Time (%) | Mean Active (kW) | Max Active (kW) | Share of Monitored (%) | Share of Aggregate (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Usage_kW` | 10,837.17 | 29.691 | 98.74% | 1.2529 | 8.2449 | — | 100.00% |
| `AC_DR_kW` | 1,575.61 | 4.317 | 34.30% | 0.5229 | 2.3654 | 28.52% | 14.54% |
| `Refrigerator_kW` | 1,382.46 | 3.788 | 96.77% | 0.1629 | 3.2498 | 25.03% | 12.76% |
| `UPS_kW` | 1,210.92 | 3.318 | 97.92% | 0.1411 | 0.6848 | 21.92% | 11.17% |
| `AC_BR_kW` | 720.96 | 1.975 | 14.83% | 0.5123 | 1.4411 | 13.05% | 6.65% |
| `WD_kW` | 624.91 | 1.712 | 46.37% | 0.1533 | 1.7761 | 11.31% | 5.77% |
| `AC_LR_kW` | 8.92 | 0.024 | 0.00% | 0.0000 | 0.0000 | 0.16% | 0.08% |

---

## 7. Time-Based Patterns

1. **Peak Household Hours:** Whole-house `Usage_kW` peaks late at night (**00:00: 1.6657 kW**, **01:00: 1.6157 kW**, **23:00: 1.5198 kW**) and dips at midday (**12:00–13:00: 0.9978–1.0141 kW**).
2. **Daytime vs. Nighttime Appliances:**
   - **Night-peaking:** `AC_DR_kW` peaks at **00:00 (0.2770 kW)** and **23:00 (0.2362 kW)**; `AC_BR_kW` peaks **20:00–21:00 (0.1270 kW)** and **00:00 (0.1133 kW)**, with a secondary afternoon nap peak at **15:00 (0.1120 kW)**.
   - **Daytime/Evening-peaking:** `WD_kW` is highest **10:00–22:00 (0.070–0.117 kW)** and lowest **04:00–06:00 (0.036–0.040 kW)**; `UPS_kW` peaks **19:00–22:00 (0.170–0.185 kW)**.
   - **Consistent 24/7:** `Refrigerator_kW` cycles continuously (`96.77%` active, `0.110–0.206 kW` hourly mean).
3. **Weekday vs. Weekend:** Weekdays average slightly higher (`1.2614 kW`) than weekends (`1.1762 kW`), driven mainly by `AC_DR_kW` (`0.1853` vs. `0.1662 kW`) and `WD_kW` (`0.0741` vs. `0.0644 kW`).
4. **Seasonal Trends:** Strong summer cooling peak in **July 2018 (`2.0267 kW`)**, **August (`1.7169 kW`)**, **September (`1.7173 kW`)**, and **May 2019 (`1.8443 kW`)**; lowest demand in **November 2018 (`0.3462 kW`)** and **March 2019 (`0.5987 kW`)**; secondary winter heating rise in **Dec 2018–Jan 2019 (`1.15–1.39 kW`)** driven by `AC_DR_kW` and `WD_kW`.

---

## 8. Aggregate vs. Monitored Load Analysis

- **Total Aggregate Energy:** `10,837.17 kWh`
- **Total Monitored Energy (6 targets):** `5,523.79 kWh` (**50.97%** explained)
- **Unmonitored Residual Energy:** `5,313.38 kWh` (**49.03%** — normal unmonitored circuits such as lights, fans, kitchen appliances, iron, water pump, etc.)
- **Exceedance (`Sum(targets) > Usage_kW + 0.001 kW`):** Only **198 rows (0.0377%)**, with a maximum excess of just **`0.0069 kW` (6.9 W)**—consistent with minor sub-second meter synchronization/rounding tolerance rather than sensor failure.

---

## 9. Resampling Comparison (1-min vs. 5-min vs. 15-min)

| Resolution | Records | `Usage_kW` Daily kWh | `AC_DR_kW` Active % | `AC_BR_kW` Active % | `WD_kW` Active % | `WD_kW` Peak (kW) | `Refrigerator_kW` Peak (kW) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1-min (raw)** | 525,600 | 29.691 | 34.30% | 14.83% | 46.37% | 1.7761 | 3.2498 |
| **5-min (mean)** | 105,120 | 29.691 | 34.66% | 15.30% | 47.93% | 1.0926 | 2.4258 |
| **15-min (mean)** | 35,040 | 29.692 | 35.66% | 16.24% | 50.90% | 0.9061 | 2.1020 |

**Recommendation:** **5-minute mean resampling (`105,120` rows)** for Phase 3. It preserves **100% of daily energy** (`29.691 kWh/day` across all loads), keeps `WD_kW` active-state behavior nearly identical (`46.37%` vs `47.93%`), retains reasonable compressor/heater peaks (`1.09 kW` vs `0.91 kW` at 15-min), and cuts compute/memory by **5×** (essential for KNN). Original 1-minute data remains untouched.

---

## 10. Secondary Households (`House4.csv` & `House42.csv`) Compatibility

| House | Rows & Span | Missing / Zero `Usage_kW` | Sub-meter Columns | Shared Targets with `House31` |
|---|---|---|---|---|
| **House4.csv** | 525,600 (2018-06-01 to 2019-05-31) | `0` NAs / `0` zeros | `AC_DR_kW`, `Kitchen_kW`, `AC_BR_kW`, `AC_LR_kW`, `AC_MBR_kW` | `AC_DR_kW`, `AC_BR_kW`, `AC_LR_kW` (3) |
| **House42.csv** | 525,600 (2018-06-01 to 2019-05-31) | `0` NAs / `0` zeros | `Kitchen_kW`, `AC_BR_kW`, `Refrigerator_kW` | `AC_BR_kW`, `Refrigerator_kW` (2) |

**Compatibility Notes:** Both have identical 1-minute spans and 0 NAs, making them viable for **targeted cross-household generalization experiments** on shared columns (`AC_BR_kW` across all 3; `Refrigerator_kW` between `House31` and `House42`). However, they **cannot** be pooled directly for 6-target training because `House4` and `House42` lack `UPS_kW` and `WD_kW`, and include `Kitchen_kW` (a grouped room load).

---

## 11. Generated Visualizations

All 12 figures are saved in `reports/eda/figures/`:
1. [01_aggregate_consumption_over_time.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/01_aggregate_consumption_over_time.png) — Hourly & daily aggregate load showing clear summer/winter seasonality.
2. [02_appliance_consumption_over_time.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/02_appliance_consumption_over_time.png) — Daily profiles revealing `AC_LR_kW` flatline vs. active appliances.
3. [03_daily_aggregate_energy.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/03_daily_aggregate_energy.png) — Daily kWh totals ranging from ~8 kWh (Nov) to >55 kWh (Jul).
4. [04_hourly_average_profile.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/04_hourly_average_profile.png) — 24-hour curves showing late-night AC peaks and daytime WD/Refrigerator activity.
5. [05_appliance_activity_distribution.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/05_appliance_activity_distribution.png) — Active time % (`UPS_kW` 97.9%, `Refrigerator_kW` 96.8%, `WD_kW` 46.4%, `AC_DR_kW` 34.3%, `AC_BR_kW` 14.8%, `AC_LR_kW` 0.0%).
6. [06_appliance_consumption_distributions.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/06_appliance_consumption_distributions.png) — Multi-modal active power distributions (compressor ON vs. standby/fan states).
7. [07_power_boxplots.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/07_power_boxplots.png) — Skewness & outlier spikes (e.g., Refrigerator compressor startup).
8. [08_correlation_heatmap.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/08_correlation_heatmap.png) — Strongest `Usage_kW` correlations: `AC_DR_kW` (0.61), `AC_BR_kW` (0.42), `UPS_kW` (0.38).
9. [09_aggregate_vs_monitored_loads.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/09_aggregate_vs_monitored_loads.png) — 7-day summer overlay & scatter confirming `Sum(targets) <= Usage_kW`.
10. [10_monthly_energy_comparison.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/10_monthly_energy_comparison.png) — Monthly stacked kWh showing monitored vs. unmonitored residual.
11. [11_appliance_energy_contribution.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/11_appliance_energy_contribution.png) — Share of monitored energy led by `AC_DR_kW` (28.5%), `Refrigerator_kW` (25.0%), `UPS_kW` (21.9%).
12. [12_hour_dayofweek_heatmap.png](file:///c:/Users/daudx/Downloads/PRECON/reports/eda/figures/12_hour_dayofweek_heatmap.png) — Hour × Day-of-Week intensity confirming consistent late-night peaks across all 7 days.

---

## 12. Suitability of `House31.csv` & Challenges for Machine Learning

- **Suitability:** **High.** `House31.csv` remains the best primary household due to zero missingness, zero outages, and 5 genuinely active, distinct appliance/system targets (`AC_DR_kW`, `AC_BR_kW`, `UPS_kW`, `WD_kW`, `Refrigerator_kW`).
- **ML Challenges Identified:**
  1. **Zero-inflated/sparse targets:** `AC_BR_kW` is inactive `85.17%` of the time and `AC_DR_kW` is inactive `65.70%` of the time—lagged and rolling-volatility features will be essential to distinguish AC startup from baseline.
  2. **49.03% unmonitored residual:** Other unmonitored appliances create background noise in `Usage_kW`, so models must use temporal context (hour, month, rolling std) rather than `Usage_kW` alone.
  3. **KNN scaling & size:** 5-minute resampling (`105,120` rows) + `StandardScaler`/`MinMaxScaler` is required so KNN distance metrics remain tractable and unbiased.

---

## 13. Recommendations for Phase 3 (Preprocessing & Feature Engineering)

1. **Use 5-minute mean resampling** (`105,120` rows) as the primary modeling resolution.
2. **Exclude `AC_LR_kW` from active NILM targets** (or report it separately as an inactive/zero-operation channel) and train multi-output models on the **5 active targets**: `AC_DR_kW`, `AC_BR_kW`, `UPS_kW`, `WD_kW`, `Refrigerator_kW`.
3. **Engineer causal time-series features from `Usage_kW` and `Date_Time` only:** lags (`t-1` to `t-12`), trailing rolling mean/std/min/max, power differences (`ΔP`), and cyclical `sin/cos` encodings for hour, day-of-week, and month.
4. **Use strict chronological split:** e.g., Jun 2018–Jan 2019 (Train, 8 mo) / Feb–Mar 2019 (Val, 2 mo) / Apr–May 2019 (Test, 2 mo), or `TimeSeriesSplit` CV within Train+Val.
