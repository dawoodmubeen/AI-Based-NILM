# AI-Based NILM — LUMS PRECON

Reproducible electricity disaggregation with Google Sheets, Drive, Colab and Streamlit. Every phase has source code. **The new training experiments are not yet executed, accuracy is not yet known, and Streamlit is not deployed.** Historical experiments remain separate.

## Start in Colab

Open the [master launcher](https://colab.research.google.com/github/dawoodmubeen/AI-Based-NILM/blob/feature/complete-colab-pipeline/notebooks/00_colab_launcher.ipynb). Select `feature/complete-colab-pipeline` in Colab's GitHub tab. Each notebook mounts Drive, clones this branch, installs dependencies and works in a fresh runtime. Run cells in order.

| Order | Notebook | Purpose |
|---|---|---|
| 00 | 00_data_acquisition.ipynb | Chunked read-only Sheets download, or verify existing Drive CSVs |
| 01 | 01_dataset_understanding.ipynb | Inventory all 42 households; review targets and units |
| 02 | 02_exploratory_data_analysis.ipynb | All-household EDA, quality, energy and profiles |
| 03 | 03_preprocessing_feature_engineering.ipynb | Interval audit, chronological splits, causal features |
| 04 | 04_baseline_models.ipynb | Zero, mean and proportional baselines |
| 05 | 05_model_training.ipynb | Linear, ridge, RF, Extra Trees, KNN, GB, HistGB and MLP |
| 06 | 06_cross_household_evaluation.ipynb | Strict LOHO, nested family selection, checkpoints |
| 07 | 07_final_model_selection.ipynb | Validation selection, ridge tuning, frozen-test evaluation |
| 08 | 08_model_explainability.ipynb | Validation permutation importance |
| 09 | 09_deployment_preparation.ipynb | Freeze and verify a deployment bundle |
| 10 | 10_research_report.ipynb | Assemble measured results into a report |
| 11 | 11_streamlit_deployment.ipynb | Streamlit handoff after training |

All notebooks are under `notebooks/`. Source logic is under `src/workflow/`; no core logic is duplicated in notebooks.

Drive layout:

```text
MyDrive/NILM-Project/
  raw_data_csv/House1.csv ... House42.csv
  outputs/workflow_v1/
    inventory/target_review.json
    eda/
    processed/
    baselines/
    experiments/
    loho/
    selected/
    evaluation/
    explainability/
    deployment/
    deployment_bundle.zip
    final_report.md
```

The local PRECON folder has 42 CSVs. Copy them to the Drive path above or enable `DOWNLOAD_FROM_SHEETS` in notebook 00. Authenticate with the account that can read the configured Sheets folder. Multiple tabs need explicit choices. Completed acquisition chunks and experiment/fold results resume from Drive.

Notebook 01 requires explicit target review: confirm kW units and approve `(house,column)` pairs. `Ref_WM`, `AC_UPS`, rooms and circuits retain their own meanings. Unknown labels remain excluded. At least three compatible eligible households are required for configured LOHO. Models never consume appliance ground truth as inference features.

Keep `RUN_NAME` identical within one experiment. Use a new name if input data, mappings or settings change. Do not edit raw files mid-run. Preprocessing checks input file metadata to prevent stale output reuse. The default 5-minute interval must be assessed against the 1/5/15-minute energy audit, not assumed optimal.

## Local verification

Use Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python scripts/validate_notebooks.py
python scripts/smoke_checks.py
python -m pytest -q
```

Set `NILM_DATA_DIR` to your CSV directory and `NILM_OUTPUT_DIR` to a fresh output directory for local research. Stages also run via `python -m src.workflow.pipeline setup` and subsequent phase names. Tests use synthetic fixtures only for functional verification, never research accuracy.

Read `docs/methodology.md`, `docs/validation-checklists.md` and `docs/validation-results.md` for protocol and execution status.

## Streamlit after training

1. Download `deployment_bundle.zip` from notebook 09.
2. Install its trusted `bundle.joblib` and `manifest.json` in `models/deployment/`.
3. Run `python -m streamlit run app/streamlit_app.py` and test an actual aggregate-only CSV plus invalid uploads.
4. Commit these lightweight model files to your chosen branch. Raw CSVs and Drive outputs stay private. If the bundle is too large, reduce model complexity and re-evaluate before export; no external artifact downloader is included.
5. In Streamlit Community Cloud choose this repository, the branch containing the bundle, entry point `app/streamlit_app.py` and Python 3.12. Root `requirements.txt` installs pinned workflow dependencies. Private Drive is not automatically accessible there.

The app supports CSV validation, aggregate/estimated/residual energy, line/stacked/daily/contribution charts, model details and CSV exports. Only supported targets appear. Its interval is fixed by the trained bundle. Warmup and missing bins are excluded, and daily summaries disclose observed hours.

## Research limits

Nonnegative projection and residual accounting enforce bounds but do not establish predictive quality. Both raw and projected errors are reported. Partial submeter coverage, missing intervals and household shifts limit findings. LOHO evaluates a nested family-selection procedure rather than the exact final fitted deployment model.

Optional TCN/LSTM and XGBoost/LightGBM/CatBoost are deferred until measured benchmark evidence justifies their compute. Appliance-ground-truth persistence is excluded from aggregate-only inference. The final report includes measured outputs and marks unrun sections. Thesis interpretation, verified literature citations and presentation follow completed experiments; no final empirical thesis is fabricated.

Historical documentation is retained in `docs/historical-readme.md` and dependencies in `docs/requirements-legacy.txt`. Old model joblibs are not used by the new app and can require another scikit-learn version.

`scripts/push_to_github.ps1` validates and stages explicit source paths, excludes raw House CSVs/Drive outputs and never force-pushes. It does not automatically publish model artifacts from later experiments.
