# Source validation results

Validated on 31 December 2026, before GitHub delivery.

| Check | Result |
|---|---|
| New Colab notebooks | 13 JSON structures and all code cells parsed successfully; nbformat schema validation also passed |
| Python source compilation | Passed for src/workflow, app, tests and scripts |
| Functional smoke checks | 12 passed: mixed timestamps, resampling energy, causality, aggregate-only features, gaps, semantics, projection/residual, zero-safe metrics, serialization, inference, energy exports, invalid input rejection |
| Fixture pipeline | Passed: inventory, EDA, preprocessing, three baselines, eight candidate families, three LOHO folds, validation selection, test evaluation, explainability, joint export, reload and aggregate-only inference |
| Local data preflight | 42 expected CSVs, 1,084,207,049 bytes; all headers inspected; full real-data content audit not executed |
| pytest suite | Provided with GitHub Actions; not locally executed because pytest was unavailable and dependency download failed DNS resolution |
| Google Sheets authentication/acquisition | Source implemented; actual Google authorization/API access awaits notebook 00 in the user's Colab account |
| Real PRECON training and empirical performance | Not run; no new research accuracy claimed |
| Streamlit Cloud deployment | Not deployed; source and deployment handoff supplied |

The pinned environment could not be installed locally because pypi.org DNS access failed. Functional checks instead used available cached Python 3.12.14, NumPy 2.6.0, pandas 3.1.2, scikit-learn 1.10.0 and joblib 1.6.0. This establishes behavior under that cached environment, not a completed validation of the pinned requirements-workflow.txt environment. GitHub Actions and notebook 00 run the supplied pytest suite with pinned dependencies. Local smoke-test artifacts were temporary fixture outputs and were not published as research results.

The fixture EDA emitted expected plotting warnings for its one-day date span. All fixture checks completed successfully. No household CSVs, credentials, fixture-trained models or temporary reports are included in the source push.
