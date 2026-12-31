# Phase validation

| Notebook | Required check |
|---|---|
| 00 acquisition | 42 nonempty CSVs, unique source sheet per house; manifest complete for downloaded sheets |
| 01 understanding | All inventory rows present; inspect target types, units, missing/invalid data; approve mappings |
| 02 EDA | Each household has summaries and plots; inspect gaps, seasonal coverage and channel overlap |
| 03 preprocessing | Review energy differences at every interval; chronological split boundaries; no target features |
| 04 baselines | Mean, zero and proportional results present per eligible target |
| 05 training | All eight candidates evaluated; identical splits; runtime and size recorded |
| 06 LOHO | Held household absent from training and model selection; exclusions documented |
| 07 selection and evaluation | Validation-only selection saved before test; raw/projected errors and diagnostic plots |
| 08 explainability | Permutation importance saved; descriptive limitations included |
| 09 export | Reviewed disjoint target set; bundle load and aggregate-only prediction succeed |
| 10 report | Tables match saved experiments; fill interpretation after reviewing actual results |
| 11 Streamlit | Install trusted bundle; test invalid uploads, predictions, exports and observed-hours labeling |

No local Colab authentication, training run, Streamlit deployment or final empirical result is implied by source delivery.
