# Phase 3 Report — Data Preprocessing and Feature Engineering

**Project:** AI-Based NILM: Intelligent Household Energy Disaggregation (LUMS PRECON)  
**Primary Dataset:** [House31.csv](file:///c:/Users/daudx/Downloads/PRECON/House31.csv) (untouched raw source)  
**Status:** Phase 3 Complete (No ML models trained yet)

---

## 1. Preprocessing Pipeline Summary

| Metric | Verified Result |
|---|---|
| Original 1-min row count | `525,600` (`2018-06-01 00:00:00` to `2019-05-31 23:59:00`) |
| Resampled 5-min row count | `105,120` |
| Warm-up rows dropped (`lag_12_60m`) | `12` (`2018-06-01 00:00:00` to `00:55:00`) |
| Final model-ready rows | `105,108` |
| Missing values (before & after) | `0` before / `0` after (`0` NaNs, `0` Infs) |
| Invalid / duplicate timestamps | `0` invalid / `0` duplicates |
| Engineered input features ($X$) | `25` (strictly from `Usage_kW` and `Date_Time`) |
| Prediction targets ($Y$) | `5` (`AC_DR_kW`, `AC_BR_kW`, `UPS_kW`, `WD_kW`, `Refrigerator_kW`) |
| Excluded column | `AC_LR_kW` (`0.0%` active time in Phase 2 EDA; preserved in raw CSV) |

---

## 2. Energy Preservation Verification (1-min vs. 5-min Mean)

Using exact interval integration ($E = \sum P_t \cdot \Delta t$ with $\Delta t = 1/60$ h for 1-min and $5/60$ h for 5-min):

| Column | 1-Min Energy (kWh) | 5-Min Energy (kWh) | Difference (kWh) | Difference (%) |
|---|---:|---:|---:|---:|
| `Usage_kW` | 10,837.1665 | 10,837.1665 | 0.0000 | 0.0000% |
| `AC_DR_kW` | 1,575.6122 | 1,575.6122 | 0.0000 | 0.0000% |
| `AC_BR_kW` | 720.9628 | 720.9628 | 0.0000 | 0.0000% |
| `UPS_kW` | 1,210.9231 | 1,210.9231 | 0.0000 | 0.0000% |
| `WD_kW` | 624.9060 | 624.9060 | 0.0000 | 0.0000% |
| `Refrigerator_kW` | 1,382.4583 | 1,382.4583 | 0.0000 | 0.0000% |

Energy is **100.0000% preserved** across all 6 columns.

---

## 3. Feature Engineering Design (25 Causal Features)

All features in [feature_engineering.py](file:///c:/Users/daudx/Downloads/PRECON/src/preprocessing/feature_engineering.py) use **only** `Usage_kW` and `Date_Time`:

1. **Instantaneous & Lagged Power (6 features):**
   - `Usage_kW` ($P_t$)
   - `lag_1_5m` ($P_{t-1}$, 5 min ago), `lag_2_10m` ($P_{t-2}$, 10 min ago), `lag_3_15m` ($P_{t-3}$, 15 min ago), `lag_6_30m` ($P_{t-6}$, 30 min ago), `lag_12_60m` ($P_{t-12}$, 60 min ago).
2. **Power Differences / Edge Detection (3 features):**
   - `diff_1_5m` ($P_t - P_{t-1}$), `diff_2_10m` ($P_t - P_{t-2}$), `diff_3_15m` ($P_t - P_{t-3}$) — captures sudden appliance turn-on/turn-off step changes.
3. **Causal Trailing Rolling Statistics (`center=False`, 6 features):**
   - `roll_mean_15m` (3-step), `roll_mean_30m` (6-step), `roll_mean_1h` (12-step), `roll_std_1h` (12-step), `roll_min_1h` (12-step), `roll_max_1h` (12-step).
   - Because `center=False`, each window uses strictly $[t-k+1, \dots, t]$ and never peeks into $t+1$.
4. **Calendar & Cyclical Time Features (10 features):**
   - `hour`, `day_of_week`, `month`, `is_weekend`
   - `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`
   - **Why Cyclical Encoding Matters:** Raw integers treat `23:00` and `00:00` (or `Dec` and `Jan`, `Sun` and `Mon`) as maximally far apart (`|23 - 0| = 23`). Mapping $x$ onto the unit circle via $(\sin(2\pi x / T), \cos(2\pi x / T))$ preserves true circular continuity—especially critical for **KNN distance calculations** across midnight (`23:55` → `00:00`).

---

## 4. Data Leakage Prevention & Causality Verification

- **Zero target columns in $X$:** Asserted programmatically in [validation.py](file:///c:/Users/daudx/Downloads/PRECON/src/preprocessing/validation.py) (`target_overlap_in_x == []`).
- **Causality Perturbation Test (`check_feature_causality`):** Perturbing all `Usage_kW` values after probe index `t` to `999.0` produced **bit-for-bit identical** features for all timestamps $\le t$ (**PASSED**).
- **Train-Only Scaling:** `StandardScaler` and `MinMaxScaler` were fitted **exclusively on `X_train`** (`models/preprocessing/standard_scaler.joblib`, `minmax_scaler.joblib`).

---

## 5. Chronological Split Summary

| Split | Date Range (Exact) | Rows | Share | NaNs / Infs |
|---|---|---:|---:|---:|
| **Train (8 months)** | `2018-06-01 01:00:00` → `2019-01-31 23:55:00` | `70,548` | 67.12% | `0` / `0` |
| **Validation (2 months)** | `2019-02-01 00:00:00` → `2019-03-31 23:55:00` | `16,992` | 16.17% | `0` / `0` |
| **Test (2 months)** | `2019-04-01 00:00:00` → `2019-05-31 23:55:00` | `17,568` | 16.71% | `0` / `0` |

*Seasonal Note (see `03_split_target_distributions.png`):* Train spans summer + autumn + peak winter; Validation covers mild spring (`Feb–Mar`); Test covers spring-to-summer transition (`Apr–May`, including high May cooling demand). This makes our chronological evaluation realistic and non-trivial.

---

## 6. Physical Consistency & Post-Processing Policy (For Phase 4+)

1. **Non-Negativity:** Predicted appliance power cannot be negative: $\tilde{y}_{t,i} = \max(\hat{y}_{t,i}, 0)$.
2. **Why Individual Clipping Alone Is Insufficient:** Clipping each appliance independently to $\min(\tilde{y}_{t,i}, P_t)$ still allows $\sum_{i=1}^5 \tilde{y}_{t,i} > P_t$ when multiple appliances are predicted active simultaneously.
3. **Recommended Post-Processing Rule:**
   - First clip $\tilde{y}_{t,i} = \max(\hat{y}_{t,i}, 0)$.
   - Whenever $\sum_{i=1}^5 \tilde{y}_{t,i} > P_t$, proportionally scale down:
     $$\hat{y}^{\text{final}}_{t,i} = \tilde{y}_{t,i} \times \frac{P_t}{\sum_{j=1}^5 \tilde{y}_{t,j}}$$
   - Whenever $\sum_{i=1}^5 \tilde{y}_{t,i} \le P_t$, **do not scale up**—the remaining $P_t - \sum \tilde{y}_{t,i}$ legitimately represents **unmonitored household loads** (~49% in `House31`).

---

## 7. Generated Artifacts

- **Processed Splits (`dataset/processed/`):** `X_train.csv.gz`, `Y_train.csv.gz`, `X_val.csv.gz`, `Y_val.csv.gz`, `X_test.csv.gz`, `Y_test.csv.gz`.
- **Configs & Scalers (`models/preprocessing/`):** `feature_config.json`, `target_config.json`, `split_config.json`, `standard_scaler.joblib`, `minmax_scaler.joblib`.
- **Figures (`reports/preprocessing/figures/`):**
  - [01_chronological_split.png](file:///c:/Users/daudx/Downloads/PRECON/reports/preprocessing/figures/01_chronological_split.png)
  - [02_energy_preservation.png](file:///c:/Users/daudx/Downloads/PRECON/reports/preprocessing/figures/02_energy_preservation.png)
  - [03_split_target_distributions.png](file:///c:/Users/daudx/Downloads/PRECON/reports/preprocessing/figures/03_split_target_distributions.png)
