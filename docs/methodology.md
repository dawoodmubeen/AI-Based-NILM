# Experimental methodology

This workflow is independent of the historical src/eda, src/preprocessing and src/expansion experiments. Do not mix their artifacts. New outputs default to a separate Drive directory.

## Data and semantics

The 42 House CSVs are private inputs, never GitHub source. Inspect inventory columns and source documentation before approving target_review.json. Confirm power is kW. Ref_WM and AC_UPS remain combined measurements; UPS, rooms and kitchen are circuits. Unknown labels are excluded. Individual AC channels are not silently added into Total AC. Approve only semantically consistent mappings across households. For multiple deployed targets, assign the same nonempty disjoint_group only after verifying that all selected target channels are pairwise nonoverlapping. Otherwise export one target.

## Time and preprocessing

ISO and Sheets serial dates are accepted. Timestamps represent the household local clock; no timezone conversion is inferred. Invalid times are excluded, negative/nonfinite readings become missing and duplicate times are averaged. Raw files are never changed. Right-edge bins include samples in [t-interval,t), so the current aggregate and all lag/rolling features are available at the prediction time. Each bin needs 80% of expected samples. No gaps are imputed. Causal warmup requires 12 previous bins. Outliers are retained, not silently clipped in the dataset.

Compare 1, 5 and 15 minute resampling_audit.csv before choosing the frequency in notebook 03. Default 5 minutes is a configuration, not a research finding. Energy differences reflect bin coverage thresholds and partial bins. Inspect them before training. Changing settings or target approval requires a new output run folder and rerunning all downstream phases.

## Evaluation protocol

Per household, the first 60% of time bins train, next 20% validate and final 20% test. No target reading becomes a feature. Scalers fit only training rows inside pipelines. Previous aggregate observations may cross chronological split boundaries because they are available at inference time. No future or target observations cross those boundaries. A deterministic uniform chronological training subsample caps each household at 20,000 rows; validation/test are not sampled. This bound and exclusion threshold are recorded in settings. Set an adequate cap before the final research run.

Candidate families use identical eligible rows. Selection ranks macro household validation MAE and size; an additional ridge alpha search uses chronological training folds with a 12-bin gap. Test evaluation happens after selection and must not be used to tune it again. Separate targets can have different eligible households; never compare them as identical datasets. Persistence with past appliance ground truth is intentionally excluded because aggregate-only inference cannot access it. It may be reported only as a separately labeled oracle experiment.

Strict LOHO excludes every reading and label of the held household from training and family selection. Each fold selects among all baseline and ML families using only the other households' chronological validation data. It evaluates the final 20% of the held household, explicitly identified in each row. Fold results are checkpointed. Nested family selection can take hours: fold checkpoints are saved to Drive. At least two remaining eligible training households are required. No calibration is included. The LOHO score describes this model-selection procedure, not a guarantee for the exact final model artifact trained on all eligible households.

MAE = mean(abs(y-p)); RMSE = sqrt(mean((y-p)^2)); R² = 1-SSE/SST where variance exists. NDE = sum((y-p)^2)/sum(y^2). MAPE is calculated only for abs(y)>0.01 kW and reports included-row coverage. Energy is sum(power)*interval_hours over evaluated bins; signed energy error is predicted minus actual kWh, and relative error is abs(error)/actual where actual>0. Daily energy always reports observed hours. Gaps and warmup reduce covered duration. Confidence intervals bootstrap household MAEs, not autocorrelated rows, and are withheld below three folds.

Projection clips negative estimates to zero then scales each row proportionally if its sum exceeds aggregate. It returns residual as a separate unassigned channel. Raw and individual projected errors are reported separately; joint deployment projection may change them and must be assessed for the selected disjoint set. An unassigned residual is not an independently identified appliance.

Permutation importance uses held validation rows and reports increase in MAE. Temporal correlation makes importance descriptive; it is not causal. SHAP and TCN/LSTM/XGBoost/LightGBM/CatBoost are optional future experiments after the classical benchmark justifies their compute. No unexecuted model or metric is claimed.

## Reproducibility and completion

Record environment.json, settings.json, reviewed mapping, split boundaries, training house list, run folder and Git commit for each study. A notebook is complete only when its output files exist and its validation cells pass. Checkpoints resume only within the same immutable run. Never edit raw files during a run. To change inputs, mappings or settings, create a new NILM_OUTPUT_DIR. Generated final_report.md contains measured outputs and pending interpretation, not a fabricated thesis.
